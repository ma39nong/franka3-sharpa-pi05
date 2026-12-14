"""Bounded candidate-to-hardware admission; pure computation, no device I/O."""
import math
import numpy as np

from .dagger import fresh_prediction_budget_s, vector
from .protocol import as_finite_action_chunk
from .rtc_stream import RTCTimeline
from .stage_handoff import StageTimeline, BlendCurve, BRIDGE_STEPS
from .sdk_direct import scaled_action_frames

DT = 1 / 30
DIRECT_ENTRY_TOLERANCE_RAD = 0.005


class ResumeRejected(ValueError):
    pass


class HoldCurve:
    def __init__(self, target):
        self.target = vector(target)

    def sample(self, now):
        return self.target.copy()


class SerialCurve:
    def __init__(self, actions, anchor, speed, count):
        self.frames = np.asarray(list(scaled_action_frames(actions, speed, execute_steps=count)))
        self.anchor = anchor
        self.end = anchor + (len(self.frames)-1)*DT

    def sample(self, now):
        phase = (now-self.anchor)/DT
        if phase < -1e-6 or now > self.end+1e-7:
            raise ResumeRejected('serial candidate has no remaining target at this time')
        phase = max(0., min(float(len(self.frames)-1), phase))
        index = int(math.floor(phase))
        return self.frames[index] + (self.frames[min(index+1,len(self.frames)-1)]-self.frames[index])*(phase-index)


class ResumeTimeline(StageTimeline):
    """Keep the candidate's original model clock, blend only the entry."""
    def __init__(self, source, previous, start, steps, task_epoch):
        super().__init__(source.actions, source.installed_at, source.node_hz/30, task_epoch=task_epoch)
        self.skipped = source.skipped
        self.resume_curve = BlendCurve(HoldCurve(previous), source, start, steps) if steps else None
        self.resume_end = start+steps*DT

    def sample(self, now):
        if self.resume_curve is not None:
            if now < self.resume_end:
                return self.resume_curve.sample(now)
            self.resume_curve = None
        return super().sample(now)

    def entry_pending(self, now):
        return self.resume_curve is not None and now < self.resume_end

    def status(self, now):
        value = super().status(now)
        if self.entry_pending(now):
            value['consumed_since_install'] = 0
        return value

    def install(self, *args, **kwargs):
        value = super().install(*args, **kwargs)
        if not value.get('rejected'):
            self.resume_curve = None
        return value


def prediction_snapshot(actions, query, authority, config, *, anchor=None, context=None, epoch=None):
    """A newly completed prediction can be promoted without another inference."""
    captured = query.get('captured_monotonic_ns')
    if anchor is None:
        anchor = ((query.get('inference_completed_monotonic_ns') if config['mode']=='serial' else captured) or 0)/1e9
    return dict(run_id=authority['run_id'], control_intervention_id=authority['intervention_id'],
        stage=authority.get('stage'), prompt=authority.get('prompt'), model_version=config['model_version'],
        mode=config['mode'], candidate_epoch=epoch, query=dict(query),
        source=dict(kind='prediction',actions=as_finite_action_chunk(actions).tolist(),anchor=anchor,
                    rounded_skip=context is not None,
                    max_skip=context.get('prefix_attention_horizon') if context else None),
        representation='prediction', reanchored=False)


def prepare_resume(snapshot, expected, previous, now, *, prepare, validate, step, task_epoch=0):
    """Return an immutable admitted entry; rejection never changes authority."""
    if not isinstance(snapshot, dict):
        raise ResumeRejected('no candidate snapshot')
    for key in ('run_id','control_intervention_id','stage','prompt','model_version','mode'):
        if snapshot.get(key) != expected[key]:
            raise ResumeRejected('candidate identity changed: '+key)
    query = snapshot.get('query') or {}
    if not isinstance(query.get('query_id'),str) or not query['query_id']:
        raise ResumeRejected('candidate has no inference identity')
    captured = query.get('captured_monotonic_ns')
    if type(captured) is not int:
        raise ResumeRejected('candidate has no observation timestamp')
    fresh_prediction_budget_s(captured, int(now*1e9))
    previous = vector(previous)
    data = snapshot['source']
    actions, clipping = prepare(as_finite_action_chunk(data['actions']))
    if expected['mode']=='rtc':
        source = RTCTimeline(actions, data['installed_at'] if data['kind']=='rtc' else now,
                             expected['speed_scale'],task_epoch=task_epoch)
        if data['kind']=='rtc':
            if not math.isclose(data['node_hz'],source.node_hz):
                raise ResumeRejected('candidate playback rate changed')
            source.skipped = data['skipped']
        elif data['kind']=='prediction':
            elapsed = max(0.,now-data['anchor'])*source.node_hz
            source.skipped = math.ceil(elapsed-1e-9) if data.get('rounded_skip') else elapsed
            if data.get('max_skip') is not None and source.skipped > data['max_skip']:
                raise ResumeRejected('candidate exceeded its RTC prefix horizon')
        else:
            raise ResumeRejected('unsupported candidate curve')
        end = source.installed_at+(50-source.skipped)/source.node_hz
    else:
        if data['kind'] not in ('serial','prediction'):
            raise ResumeRejected('unsupported serial candidate curve')
        source = SerialCurve(actions,data['anchor'],expected['speed_scale'],expected['execute_steps'])
        end = source.end
    try:
        entry_target = source.sample(now)
    except (ValueError, TimeoutError) as error:
        raise ResumeRejected(str(error)) from error
    entry_diff = np.abs(entry_target - previous)
    entry_max_diff = float(entry_diff.max())
    entry_arm_max_diff = float(np.r_[entry_diff[:7], entry_diff[29:36]].max())
    entry_hand_max_diff = float(np.r_[entry_diff[7:29], entry_diff[36:]].max())
    candidates = ((0, *range(BRIDGE_STEPS, 13)) if entry_max_diff <= DIRECT_ENTRY_TOLERANCE_RAD
                  else (*range(BRIDGE_STEPS, 13), 0))
    rejection = 'no bounded entry fits the remaining candidate'
    chosen = None
    for count in candidates:
        # At least the splice endpoint must exist; blends also validate the
        # first following command rather than hand over at an exhausted tail.
        following = bool(count) or expected['mode']=='rtc'
        if now+(count+int(following))*DT > end+1e-8:
            continue
        curve = BlendCurve(HoldCurve(previous),source,now,count) if count else source
        try:
            points = [previous,*[curve.sample(now+i*DT) for i in range(count+1)]]
            if following:points.append(source.sample(now+(count+1)*DT))
            validate(np.asarray(points))
            for before,after in zip(points,points[1:]):step(before,after)
        except (ValueError,TimeoutError) as error:
            rejection = str(error)
            continue
        chosen = count
        break
    if chosen is None:
        raise ResumeRejected(rejection)
    if expected['mode']=='rtc':
        timeline = ResumeTimeline(source,previous,now,chosen,task_epoch)
        frames = None
    else:
        # The serial policy clock is preserved; no old prepare frames or
        # unused suffix beyond the configured first N model targets is copied.
        curve = BlendCurve(HoldCurve(previous),source,now,chosen) if chosen else source
        count = max(1,int(math.floor((end-now)/DT+1e-6))+1)
        frames = np.asarray([curve.sample(now+i*DT) for i in range(count)],dtype=np.float32)
        validate(frames)
        for before,after in zip(frames,frames[1:]):step(before,after)
        timeline = None
    metrics = dict(query_id=query['query_id'],candidate_epoch=snapshot.get('candidate_epoch'),
        observation_age_ms=(now-captured/1e9)*1000,bridge_steps=chosen,bridge_duration_s=chosen*DT,
        remaining_s=end-now,reanchored=bool(snapshot.get('reanchored')),source_kind=data['kind'],
        entry_max_diff_rad=entry_max_diff,entry_arm_max_diff_rad=entry_arm_max_diff,
        entry_hand_max_diff_rad=entry_hand_max_diff)
    return dict(timeline=timeline,frames=frames,bridge_steps=chosen,metrics=metrics,
                clipping=clipping,captured=captured)
