"""Software-only counterfactual trajectories. No ROS, SDK or hardware handles."""
import numpy as np

from .protocol import as_finite_action_chunk

TOPIC = '/recording/policy_candidate'
SCHEMA = 'sharpa.policy_candidate.v1'
HUMAN = ('HOLDING', 'HOLD', 'HUMAN_LEFT', 'HUMAN_RIGHT', 'HUMAN_BOTH')


def contract():
    from .protocol import SHARPA_JOINT_NAMES
    names = ([f'left_fr3_joint{i}' for i in range(1,8)] + [f'left_{n}' for n in SHARPA_JOINT_NAMES]
             + [f'right_fr3_joint{i}' for i in range(1,8)] + [f'right_{n}' for n in SHARPA_JOINT_NAMES])
    return dict(enabled=True, topic=TOPIC, schema=SCHEMA, type='std_msgs/msg/String',
                joint_names=names, unit='rad', basis='absolute', sample_rate_hz=30,
                executed=False, semantics='software_target_before_hardware_output')


def recording_channel():
    return dict(source_topic=TOPIC, topic=TOPIC, type='std_msgs/msg/String',
                recording='event_driven', presence_policy='conditional',
                adapter='policy_candidate',
                semantics='unexecuted_absolute_policy_candidate', sample_rate_hz=30)


def export_curve(curve):
    """Copy the accepted curve only; never carry actual dispatch acknowledgements."""
    from .stage_handoff import BlendCurve
    if isinstance(curve, BlendCurve):
        return dict(kind='blend', source=export_curve(curve.source),
                    candidate=export_curve(curve.candidate), start=curve.start, end=curve.end)
    if getattr(curve, 'bridge', None):
        return export_curve(curve.bridge['curve'])
    if getattr(curve, 'source', None) is not None:
        return export_curve(curve.source)
    return dict(kind='rtc', actions=curve.actions.tolist(), installed_at=curve.installed_at,
                node_hz=curve.node_hz, skipped=curve.skipped, task_epoch=curve.task_epoch)


def import_curve(value):
    from .rtc_stream import RTCTimeline
    from .stage_handoff import BlendCurve
    if value['kind'] == 'blend':
        return BlendCurve(import_curve(value['source']), import_curve(value['candidate']),
                          value['start'], steps=round((value['end']-value['start'])*30))
    curve = RTCTimeline(value['actions'], value['installed_at'], value['node_hz']/30,
                        task_epoch=value.get('task_epoch'))
    curve.skipped = value['skipped']
    return curve


class CandidatePlan:
    def __init__(self, config, *, prepare, command, frames, install_rtc=None):
        self.config = dict(config)
        self.prepare, self.command, self.make_frames = prepare, command, frames
        self.install_rtc = install_rtc
        self.epoch = 0
        self.active = False
        self.curve = self.frames = None
        self.rtc = None
        self.last = None
        self.error = None
        self.inference_error = None
        self.pending = False
        self.retry_at = 0.
        self.query = {}
        self.count = 0
        self.last_sample_query = None
        self.bridge_steps = 0
        self.frame_index = 0
        self.started = 0.
        self.authority = {}
        self.native_actions = None
        self.observation_state = None

    def enter(self, authority, seed, now):
        from .rtc_stream import RTCTimeline
        self.epoch += 1
        self.active = True
        self.authority = dict(authority)
        self.curve = self.frames = self.rtc = None
        self.native_actions = None
        self.observation_state = None
        self.query = dict(seed.get('query') or {})
        self.pending, self.error, self.retry_at = False, None, 0.
        self.inference_error = None
        self.last = np.asarray(seed['last'], dtype=np.float32)
        if self.last.shape != (58,) or not np.isfinite(self.last).all():
            raise ValueError('Invalid candidate seed')
        if seed.get('curve'):
            self.curve = import_curve(seed['curve'])
            if isinstance(self.curve, RTCTimeline):
                self.rtc = self.curve
                self.native_actions = self.rtc.actions.copy()
        elif seed.get('serial'):
            serial = seed['serial']
            self.frames, self.bridge_steps = self.make_frames(serial['actions'], serial['start'],
                execute_steps=self.config['execute_steps'], speed_scale=self.config['speed_scale'],
                approach_speed_rad_s=self.config['approach_speed_rad_s'])
            self.started, self.frame_index = seed['sampled_at'], serial['frame_index']
            self.rtc_actions = as_finite_action_chunk(serial['actions']) if self.config['mode']=='rtc' else None
            self.native_actions = as_finite_action_chunk(serial['actions'])
        self.count = 0

    def leave(self):
        self.active = False
        self.epoch += 1
        self.pending = False
        self.observation_state = None

    def sample(self, now):
        if self.error:
            return None, 'unavailable', self.error
        try:
            if self.frames is not None:
                index = self.frame_index + max(0, int((now-self.started)*30+1e-6))
                if index >= len(self.frames):
                    return self.last, 'waiting_prediction', None
                target = self.frames[index]
                phase = 'approach' if index < self.bridge_steps else 'policy'
            elif self.curve is not None:
                target, phase = self.curve.sample(now), 'policy'
            else:
                return None, 'not_ready', 'waiting for a valid prediction'
            self.last = self.command(self.last, target)
            return self.last, phase, None
        except (ValueError, TimeoutError) as error:
            self.curve = self.frames = self.rtc = None
            return None, 'unavailable', str(error)

    def request(self, now, settings, *, priority=False):
        if not self.active or self.pending or now < self.retry_at:
            return None
        if priority:
            from .dagger import FRESH_PREDICTION_MAX_AGE_NS
            captured = self.query.get('captured_monotonic_ns')
            available = self.curve is not None or (self.frames is not None and
                self.frame_index+int(max(0,now-self.started)*30) < len(self.frames))
            if (available and not self.error and self.query.get('query_id') and type(captured) is int
                    and 0 <= now-captured/1e9 < FRESH_PREDICTION_MAX_AGE_NS/1e9-2/30):
                return None
        context = None
        if not priority and self.config['mode'] == 'serial' and self.frames is not None:
            if self.frame_index + int(max(0, now-self.started)*30) < len(self.frames):
                return None
        if self.config['mode'] == 'rtc':
            if self.rtc is not None:
                try:
                    if not priority and self.rtc.phase(now)-self.rtc.skipped < self.config['execute_steps']:
                        return None
                    if self.config.get('shadow_use_rtc_prefix', False):
                        context = self.rtc.snapshot(now, **settings)
                        context['previous_actions'] = context['previous_actions'].tolist()
                except (ValueError, TimeoutError):
                    self.curve = self.rtc = None
            elif not priority and self.frames is not None:
                # Pace fresh observation-grounded shadow queries while bridging.
                if (now - self.started) * 30 < self.config['execute_steps']:
                    return None
        self.pending = True
        return dict(epoch=self.epoch, context=context, anchor_monotonic_s=now if context else None)

    def resume_snapshot(self, now):
        """Copy source data atomically without advancing virtual dispatch state."""
        from .dagger import fresh_prediction_budget_s
        from .resume_handoff import prediction_snapshot
        if not self.active or self.error or self.native_actions is None:
            raise ValueError('candidate is not ready')
        captured = self.query.get('captured_monotonic_ns')
        if type(captured) is not int:
            raise ValueError('candidate observation timestamp missing')
        fresh_prediction_budget_s(captured,int(now*1e9))
        snapshot = prediction_snapshot(self.native_actions,self.query,self.authority,self.config,
            anchor=now,epoch=self.epoch)
        if self.frames is not None:
            index = self.frame_index+max(0,int((now-self.started)*30+1e-6))
            if index >= len(self.frames):
                raise ValueError('candidate is waiting for a new prediction')
            if index < self.bridge_steps:
                snapshot['reanchored'] = True  # Unstarted policy; do not copy the old slow prepare.
            elif self.config['mode']=='serial':
                snapshot['source'] = dict(kind='serial',actions=self.native_actions.tolist(),
                    anchor=self.started+(self.bridge_steps-self.frame_index)/30)
            else:
                actions = self.rtc_actions
                from .rtc_stream import RTCTimeline
                source = RTCTimeline(actions,self.started+max(0,self.bridge_steps-self.frame_index)/30,
                                     self.config['speed_scale'],task_epoch=self.epoch)
                snapshot['source'] = export_curve(source)
        elif self.curve is not None:
            source = export_curve(self.curve)
            if source['kind']!='rtc':
                raise ValueError('candidate transition requires a fresh prediction')
            # Sampling verifies expiry, but never calls the command limiter.
            import_curve(source).sample(now)
            snapshot['source'] = source
        else:
            raise ValueError('candidate trajectory unavailable')
        return snapshot

    def fail(self, reason, now):
        self.inference_error = str(reason)
        self.pending = False
        self.retry_at = now + 1.
        # Existing RTC points remain valid until their original expiry. A
        # failed serial update cannot masquerade as an endless fresh proposal.
        if self.frames is not None or self.curve is None:
            self.error = str(reason)
        if self.rtc is not None:
            self.rtc.pending = None

    def install(self, actions, receipt, state, query, epoch, now):
        if not self.active or epoch != self.epoch:
            return False
        actions = self.prepare(as_finite_action_chunk(actions))
        if self.config['mode'] == 'rtc' and receipt is not None:
            if self.rtc is None:
                raise ValueError('Candidate receipt has no matching virtual timeline')
            result = (self.install_rtc(self.rtc, actions, receipt, now, self.last)
                      if self.install_rtc else self.rtc.install(actions, receipt, now, task_epoch=self.rtc.task_epoch))
            if result.get('rejected'):
                raise ValueError(result.get('reason', 'candidate RTC entry rejected'))
            self.curve = self.rtc
        else:
            self.frames, self.bridge_steps = self.make_frames(actions, state,
                execute_steps=self.config['execute_steps'] if self.config['mode']=='serial' else 50,
                speed_scale=self.config['speed_scale'], approach_speed_rad_s=self.config['approach_speed_rad_s'])
            self.started, self.frame_index = now, 0
            # A fresh serial/RTC entry is defined against the newly observed
            # real state, not the old counterfactual path the human diverged from.
            self.last = np.asarray(state, dtype=np.float32).copy()
            self.rtc = None
            self.rtc_actions = actions if self.config['mode']=='rtc' else None
        self.query = dict(query)
        self.native_actions = actions.copy()
        self.observation_state = np.asarray(state, dtype=np.float32).copy()
        self.pending, self.error = False, None
        self.inference_error = None
        self.retry_at = 0.
        return True

    def tick(self, now, stamp_ns):
        from .rtc_stream import RTCTimeline
        if not self.active:
            return None
        # An RTC fresh entry uses the existing measured-state bridge once,
        # then starts its own 30 Hz model clock, just like the actual owner.
        if self.config['mode']=='rtc' and self.frames is not None:
            index = self.frame_index + max(0, int((now-self.started)*30+1e-6))
            if index >= self.bridge_steps and getattr(self, 'rtc_actions', None) is not None:
                installed = self.started+max(0, self.bridge_steps-self.frame_index)/30
                self.rtc = RTCTimeline(self.rtc_actions, installed, self.config['speed_scale'], task_epoch=self.epoch)
                self.curve, self.frames, self.rtc_actions = self.rtc, None, None
        target, phase, error = self.sample(now)
        self.count += 1
        query_id = self.query.get('query_id')
        new_prediction = query_id is not None and query_id != self.last_sample_query and phase != 'waiting_prediction'
        self.last_sample_query = query_id
        include_chunk = new_prediction and self.native_actions is not None
        return dict(schema=SCHEMA, event_type='policy_candidate', phase='instant',
            stamp_ns=stamp_ns, sampled_monotonic_ns=int(now*1e9),
            run_id=self.authority['run_id'], control_intervention_id=self.authority.get('intervention_id'),
            mode=self.config['mode'], trajectory_phase=phase, valid=target is not None,
            executed=False, candidate=None if target is None else target.tolist(),
            actions_chunk=self.native_actions.tolist() if include_chunk else None,
            observation_state=self.observation_state.tolist() if include_chunk and self.observation_state is not None else None,
            stage=self.authority.get('stage'), prompt=self.authority.get('prompt'),
            model_version=self.config['model_version'], query=self.query, error=error,
            inference_error=self.inference_error, candidate_epoch=self.epoch,
            is_new_prediction=new_prediction, sample_index=self.count)


class CandidateCoverage:
    """Coverage is independent of base recording completeness."""
    def __init__(self):
        self.count = self.valid = self.waiting = 0
        self.first = self.last = None
        self.gaps = []
        self.missing_start = None
        self.expected = []
        self.segments = {}
        self.last_segment = None

    def event(self, event, receipt_ns=None):
        kind = event.get('event_type', event.get('event'))
        stamp = event.get('source_timestamp_ns', event.get('stamp_ns')) or receipt_ns
        if kind == 'human_start' and type(stamp) is int:
            self.expected.append([event.get('intervention_id'), stamp, None])
        elif kind == 'human_end' and self.expected:
            self.expected[-1][2] = stamp

    def add(self, value):
        if value.get('schema') != SCHEMA or value.get('executed') is not False:
            raise ValueError('Invalid candidate recording contract')
        stamp = value['stamp_ns']
        positions = value['candidate']
        if value['valid']:
            if np.asarray(positions).shape != (58,) or not np.isfinite(positions).all():
                raise ValueError('Candidate must contain 58 finite absolute positions')
        elif positions is not None:
            raise ValueError('Unavailable candidate must be null')
        if self.last is not None and stamp <= self.last:
            raise ValueError('Candidate sampling clock is not increasing')
        segment = value.get('control_intervention_id')
        same_segment = segment == self.last_segment
        if not same_segment and self.missing_start is not None:
            self.gaps.append(dict(start_ns=self.missing_start, end_ns=self.last, reason='unavailable'))
            self.missing_start = None
        if same_segment and self.last is not None and stamp-self.last > 100_000_000:
            self.gaps.append(dict(start_ns=self.last, end_ns=stamp, reason='sampling_gap'))
        if not value['valid'] and self.missing_start is None:
            self.missing_start = stamp
        if value['valid'] and self.missing_start is not None:
            self.gaps.append(dict(start_ns=self.missing_start, end_ns=stamp, reason='unavailable'))
            self.missing_start = None
        self.count += 1; self.valid += int(value['valid'])
        self.waiting += int(value['trajectory_phase']=='waiting_prediction')
        self.first = self.first if self.first is not None else stamp
        self.last = stamp
        interval = self.segments.setdefault(segment, [stamp, stamp])
        interval[1] = stamp
        self.last_segment = segment

    def report(self, *, final=False):
        gaps = list(self.gaps)
        if self.missing_start is not None:
            gaps.append(dict(start_ns=self.missing_start, end_ns=self.last, reason='unavailable'))
        for identifier, start, end in self.expected:
            first, last = self.segments.get(identifier, [None, None])
            if first is None or first-start > 100_000_000:
                boundaries=[t for t in (end,first) if t is not None]
                gaps.append(dict(start_ns=start, end_ns=min(boundaries) if boundaries else None, reason='missing_start', intervention_id=identifier))
            if end is not None and (last is None or end-last > 100_000_000):
                gaps.append(dict(start_ns=max(start, last or start), end_ns=end, reason='missing_end', intervention_id=identifier))
            if final and end is None:
                gaps.append(dict(start_ns=last or start,end_ns=None,reason='unclosed_intervention',intervention_id=identifier))
        return dict(schema=SCHEMA, enabled=True, samples=self.count, valid_samples=self.valid,
                    waiting_samples=self.waiting, missing_intervals=gaps,
                    coverage='INCOMPLETE' if gaps else 'COMPLETE' if self.count else 'NOT_APPLICABLE',
                    first_sample_ns=self.first, last_sample_ns=self.last)
