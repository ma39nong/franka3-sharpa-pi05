"""Hardware-free DAgger authority and event contract; one owner calls step/commit.

Labels describe dispatched software targets. Gateway admission and measured
motion remain separate evidence, never fabricated hardware acknowledgements.
"""
from collections import OrderedDict
import hashlib
import json
import threading
import time

import numpy as np

from .joint_timing import JOINT_MAX_AGE_S

GROUPS = ('left_arm', 'left_hand', 'right_arm', 'right_hand')
SLICES = (slice(0, 7), slice(7, 29), slice(29, 36), slice(36, 58))
SIDES = ('left', 'right')
HUMAN_MODES = ('HUMAN_LEFT', 'HUMAN_RIGHT', 'HUMAN_BOTH')
SIDE_SLICES = dict(left=(slice(0, 7), slice(7, 29)), right=(slice(29, 36), slice(36, 58)))
ACTIVE = ('POLICY', 'HOLDING', 'HOLD', *HUMAN_MODES, 'RESUMING')
FRESH_PREDICTION_MAX_AGE_NS = 240_000_000


def fresh_prediction_budget_s(captured_monotonic_ns, now_monotonic_ns):
    age = now_monotonic_ns - captured_monotonic_ns
    if not 0 <= age <= FRESH_PREDICTION_MAX_AGE_NS:
        raise ValueError(
            f'DAgger fresh prediction age {age / 1e6:.3f}ms outside '
            f'0..{FRESH_PREDICTION_MAX_AGE_NS / 1e6:.0f}ms admission')
    return (FRESH_PREDICTION_MAX_AGE_NS - age) / 1e9


def vector(value, size=58):
    result = np.asarray(value, dtype=np.float32)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f'Expected {size} finite joint positions')
    return result.copy()


class DaggerAuthority:
    def __init__(self, initial, *, run_id, emit, clock=time.monotonic, validate_follow=None,
                 hand_control='absolute', hand_limits=None):
        if hand_control not in ('absolute', 'relative', 'left-relative', 'right-relative'):
            raise ValueError('Invalid DAgger hand control mode')
        self.hand_control = hand_control
        if hand_control != 'absolute':
            from .sdk_direct import _hand_bounds_float32
            limits = np.asarray(hand_limits, dtype=np.float64)
            if (limits.shape != (22, 2) or not np.isfinite(limits).all()
                    or np.any(limits[:, 0] > limits[:, 1])):
                raise ValueError('Relative hand following requires native 22-joint limits')
            self.hand_limits = limits.copy()
            self.hand_lower, self.hand_upper = _hand_bounds_float32(limits)
            storage = limits.astype(np.float32).astype(np.float64)
            self.input_lower = np.minimum(limits[:, 0], storage[:, 0])
            self.input_upper = np.maximum(limits[:, 1], storage[:, 1])
        self.lock = threading.RLock()
        self.run_id, self.emit, self.clock = run_id, emit, clock
        self.validate_follow = validate_follow
        self.last = vector(initial)
        self.hold = self.last.copy()
        self.mode = 'IDLE'
        self.generation = 0
        self.intervention_id = 0
        self.intervening = False
        self.sides = {side: dict(following=False, hold_since=None, hold_confirmed=False,
            previous_feedback=None, anchor=None, input_anchor=None, input_session=None,
            hand_anchor=None, hand_input_anchor=None,
            input_ready=False, input_error=f'waiting for {side} GELLO and MANUS') for side in SIDES}
        self.lost_sides = set()
        self.reason = ''
        self.stage = self.prompt = None
        self.last_contact = clock()
        self.seen = OrderedDict()
        self.events = []
        self.sequence = -1
        self.frame_index = -1
        self.pending_intervention_end = False
        self.pending_reviews = []
        self.intervention_reviews = []
        self.recorded_intervention = False
        self.last_frame = None
        self.input_ready = False
        self.input_error = 'waiting for left GELLO and MANUS'
        self.source_lost_at = None
        self.resume_preparing = False
        self.resume_token = None

    def snapshot(self):
        with self.lock:
            return dict(run_id=self.run_id, mode=self.mode, generation=self.generation,
                        hand_control=self.hand_control,
                        resume_preparing=self.resume_preparing, resume_token=self.resume_token,
                        pending_review=self.pending_reviews[-1] if self.pending_reviews else None,
                        pending_reviews=list(self.pending_reviews),
                        intervention_reviews=[dict(r) for r in self.intervention_reviews],
                        intervention_id=self.intervention_id if self.intervening else None,
                        hold_confirmed=self.mode == 'HOLD', sequence=self.sequence, frame_index=self.frame_index,
                        stage=self.stage, prompt=self.prompt, reason=self.reason,
                        input_ready=self.input_ready, input_error=self.input_error,
                        sides={side: {key: state[key] for key in
                            ('following', 'hold_confirmed', 'input_ready', 'input_error')}
                            for side, state in self.sides.items()})

    def event(self, name, **fields):
        # Buffered until both hand sends and ArmCommand.publish have succeeded.
        self.events.append(dict(event=name, **fields))

    def invalidate(self, reason):
        self.generation += 1
        self.resume_preparing, self.resume_token = False, None
        self.hold = self.last.copy()
        self.reason = reason
        for state in self.sides.values():
            state.update(following=False, hold_since=None, hold_confirmed=False, previous_feedback=None,
                         hand_anchor=None, hand_input_anchor=None)

    def hand_target(self, side, source, *, starting=False):
        """Map glove deltas from fixed per-follow anchors, never integrate feedback."""
        hand = vector(source['hand'], 22)
        if self.hand_control_for_side(side) == 'absolute':
            return hand
        if np.any(hand < self.input_lower) or np.any(hand > self.input_upper):
            from .sdk_direct import validate_hand_command
            validate_hand_command(hand, side, limits=self.hand_limits)
        state = self.sides[side]
        if starting:
            # Check admission against the held command, never the distant glove
            # pose or a contact-blocked measured pose.
            return self.last[SIDE_SLICES[side][1]].copy()
        if state['hand_anchor'] is None or state['hand_input_anchor'] is None:
            raise RuntimeError('Relative hand following has no active anchor')
        target = (state['hand_anchor'].astype(np.float64)
                  + hand.astype(np.float64) - state['hand_input_anchor'].astype(np.float64))
        return np.clip(target, self.hand_lower, self.hand_upper).astype(np.float32)

    def hand_control_for_side(self, side):
        if self.hand_control in ('left-relative', 'right-relative'):
            return 'relative' if self.hand_control == side + '-relative' else 'absolute'
        return self.hand_control

    def _human_mode(self):
        following = [side for side in SIDES if self.sides[side]['following']]
        self.mode = ('HUMAN_BOTH' if len(following) == 2 else 'HUMAN_' + following[0].upper()
                     if following else 'HOLD' if all(s['hold_confirmed'] for s in self.sides.values())
                     else 'HOLDING')

    def check_input(self, human, now, side='left'):
        # Old in-process integrations supply a flat, left-only input packet.
        if human is not None and ('left' in human or 'right' in human):
            human = human.get(side)
        elif side != 'left':
            human = None
        if human is None:
            raise ValueError(f'{side} GELLO/MANUS input missing')
        for key in ('arm_time', 'hand_time'):
            age = now - human[key]
            if not 0 <= age <= human.get('timeout_s', JOINT_MAX_AGE_S):
                raise ValueError(f'{side} input stale/future: ' + key)
        vector(human['arm'], 7)
        vector(human['hand'], 22)
        if not human.get('session'):
            raise ValueError('Missing input session')
        return human

    def command(self, command, request_id, expected_generation, *, measured, human, now=None, review=None, **unused):
        now = self.clock() if now is None else now
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 128:
            raise ValueError('request_id required')
        fingerprint = hashlib.sha256(json.dumps([command, expected_generation, review], sort_keys=True).encode()).hexdigest()
        if request_id in self.seen:
            if self.seen[request_id] != fingerprint:
                raise ValueError('request_id reused for different command')
            return
        if type(expected_generation) is not int or expected_generation != self.generation:
            raise ValueError('Control generation changed; refresh status')
        if command == 'takeover':
            if self.mode not in ('POLICY', 'RESUMING'):
                raise ValueError('Takeover requires policy execution')
            if self.intervening:
                # A new takeover may preempt restoration before a policy frame.
                # Close the old interval before allocating the next independent ID.
                if not self.pending_intervention_end:
                    self.event('human_end', intervention_id=self.intervention_id,
                               reason='policy restoration preempted', sides=list(SIDES))
                self.intervening = False
                self.pending_intervention_end = False
            self.invalidate('operator takeover')
            if not self.intervening:
                self.intervention_id += 1
                self.intervening = True
                self.event('human_start', intervention_id=self.intervention_id, sides=list(SIDES))
            self.mode = 'HOLDING'
            self.event('takeover_applied', sides=list(SIDES))
        elif command in ('hold', 'hold_left', 'hold_right'):
            selected = list(SIDES) if command == 'hold' else [command.removeprefix('hold_')]
            if not any(self.sides[side]['following'] for side in selected):
                raise ValueError('Hold requires human following')
            self.generation += 1
            self.resume_preparing, self.resume_token = False, None
            self.reason = 'operator hold'
            # Freeze only the requested side; the other side retains its anchor.
            for side in selected:
                arm, hand = SIDE_SLICES[side]
                self.hold[arm], self.hold[hand] = self.last[arm], self.last[hand]
                self.sides[side].update(following=False, hold_since=None,
                                       hold_confirmed=False, previous_feedback=None,
                                       hand_anchor=None, hand_input_anchor=None)
            self._human_mode()
            self.event('human_hold', sides=selected)
        elif command in ('follow', 'follow_left', 'follow_right'):
            side = 'right' if command == 'follow_right' else 'left'
            state = self.sides[side]
            if (self.mode not in ('HOLD', 'HOLDING', *HUMAN_MODES) or not self.intervening
                    or not state['hold_confirmed'] or state['following']):
                raise ValueError('Wait for measured hold and gateway admission')
            arm, hand = SIDE_SLICES[side]
            part = slice(arm.start, hand.stop)
            if state['previous_feedback'] is None or np.max(np.abs(vector(measured)[part]-state['previous_feedback'])) > .005:
                raise ValueError('Measured hold changed; wait for stability again')
            source = self.check_input(human, now, side)
            # Admission must finish before granting authority. A rejected start
            # leaves both the existing hold target and the other side unchanged.
            if self.validate_follow is not None:
                self.validate_follow(side, source, vector(measured))
            self.resume_preparing, self.resume_token = False, None
            state.update(anchor=vector(measured)[arm], input_anchor=vector(source['arm'], 7),
                         input_session=source['session'], following=True, hold_confirmed=False)
            hand_control = self.hand_control_for_side(side)
            if hand_control == 'relative':
                state.update(hand_anchor=self.last[hand].copy(),
                             hand_input_anchor=vector(source['hand'], 22))
            self._human_mode()
            self.source_lost_at = None
            self.lost_sides.clear()
            details = dict(hand_control=hand_control)
            if hand_control == 'relative':
                details.update(hand_robot_anchor=state['hand_anchor'].tolist(),
                               hand_input_anchor=state['hand_input_anchor'].tolist(),
                               hand_anchor_basis='software_dispatched_target')
            self.event('human_follow', sides=[side], **details)
        elif command == 'prepare_resume':
            if not self.intervening or self.mode not in ('HOLD', 'HOLDING'):
                raise ValueError('Stop human following before preparing policy restoration')
            self.resume_preparing, self.resume_token = True, request_id
            self.event('resume_preparing', token=request_id)
        elif command == 'cancel_resume':
            # A lost GUI acknowledgement must never revoke an applied restoration.
            if self.mode in ('HOLD', 'HOLDING', *HUMAN_MODES):
                self.resume_preparing, self.resume_token = False, None
        elif command == 'resume':
            if self.mode != 'HOLD':
                raise ValueError('Hold and confirm stability before resuming policy')
            if self.intervention_id not in self.pending_reviews and not any(
                    row['intervention_id'] == self.intervention_id for row in self.intervention_reviews):
                self.pending_reviews.append(self.intervention_id)
            token = self.resume_token or request_id
            self.invalidate('explicit resume; candidate admission or fresh prediction required')
            self.resume_token = token
            self.mode = 'RESUMING'
            self.source_lost_at = None
            self.event('resume_requested', token=token)
        elif command == 'review_intervention':
            from .intervention_review import validate_review
            row = validate_review(review)
            if row['intervention_id'] not in self.pending_reviews:
                raise ValueError('待评价的接管编号已变化，请刷新后重试')
            self.intervention_reviews.append(row)
            self.pending_reviews.remove(row['intervention_id'])
            self.event('intervention_review', review=row)
        else:
            raise ValueError('Unknown DAgger command')
        self.seen[request_id] = fingerprint
        if len(self.seen) > 256:
            self.seen.popitem(last=False)

    def begin_policy(self):
        # A newer stage may supersede a fresh prediction still awaiting admission.
        if self.mode not in ('IDLE', 'HOLD', 'POLICY', 'RESUMING') or self.intervening:
            raise ValueError('Policy start not authorized')
        self.invalidate('fresh policy requested')
        self.mode = 'RESUMING'
        self.event('policy_requested')

    def accept_policy(self, generation, *, stage, prompt):
        if generation != self.generation or self.mode not in ('POLICY', 'RESUMING'):
            return False
        if self.intervening:
            self.event('human_end', intervention_id=self.intervention_id, reason='policy restored', sides=list(SIDES))
            self.pending_intervention_end = True
        self.mode, self.stage, self.prompt = 'POLICY', stage, prompt
        self.resume_preparing = False
        self.event('policy_applied')
        return True

    def step(self, measured, human, *, gateway_ok, now=None):
        now = self.clock() if now is None else now
        measured = vector(measured)
        for side, state in self.sides.items():
            try:
                self.check_input(human, now, side)
                state.update(input_ready=True, input_error='')
            except (ValueError, KeyError, TypeError) as error:
                state.update(input_ready=False, input_error=str(error))
        self.input_ready = self.sides['left']['input_ready']  # Legacy left-only status.
        self.input_error = self.sides['left']['input_error']
        lost = [side for side, state in self.sides.items() if state['following'] and
                (not state['input_ready'] or self.check_input(human, now, side)['session'] != state['input_session'])]
        if lost:
            self.invalidate('human source lost/restarted; explicit follow required')
            self.mode = 'HOLDING'
            self.source_lost_at = now
            self.lost_sides = set(lost)
            self.event('input_lost', sides=lost, reason='; '.join(
                self.sides[side]['input_error'] or f'{side} input session restarted' for side in lost))
        if self.source_lost_at is not None:
            if all(self.sides[side]['input_ready'] for side in self.lost_sides or {'left'}):
                # Recovery grants no following authority. Operator must follow again.
                self.source_lost_at = None
                self.lost_sides.clear()
            elif now - self.source_lost_at > 1.5:
                raise RuntimeError('Human input unavailable for 1.5s; stopped')
        target = self.hold.copy()
        if self.mode in ('HOLDING', 'HOLD', *HUMAN_MODES):
            before = self.mode
            for side, state in self.sides.items():
                arm, hand = SIDE_SLICES[side]
                part = slice(arm.start, hand.stop)
                if state['following']:
                    source = self.check_input(human, now, side)
                    sensitivity, caps = vector(source['sensitivity'], 7), vector(source['max_delta'], 7)
                    if np.any(sensitivity <= 0) or np.any(sensitivity > 2.2) or np.any(caps <= 0):
                        raise ValueError('Invalid GELLO mapping')
                    target[arm] = state['anchor'] + np.clip(
                        (vector(source['arm'], 7)-state['input_anchor'])*sensitivity, -caps, caps)
                    target[hand] = self.hand_target(side, source)
                    continue
                stable = (gateway_ok and np.max(np.abs(measured[arm]-self.hold[arm])) <= .05
                          and state['previous_feedback'] is not None
                          and np.max(np.abs(measured[part]-state['previous_feedback'])) <= .005)
                state['previous_feedback'] = measured[part].copy()
                if stable:
                    if state['hold_since'] is None:
                        state['hold_since'] = now
                    state['hold_confirmed'] = now-state['hold_since'] >= .5
                else:
                    state.update(hold_since=None, hold_confirmed=False)
            self._human_mode()
            if self.mode == 'HOLD' and before != 'HOLD':
                self.event('hold_confirmed', basis='gateway_admitted_and_measured_stable', sides=list(SIDES))
        return target

    def commit(self, command, measured, *, sequence, stamp_ns, phase, gateway_sequence, dispatch_timing=None):
        self.last = vector(command)
        self.sequence = sequence
        self.frame_index += 1
        if self.pending_intervention_end:
            self.intervening = False
            self.pending_intervention_end = False
        if any(e['event'] == 'human_start' for e in self.events):
            self.recorded_intervention = True
        if not self.intervening:
            self.recorded_intervention = False
        owners = (['policy']*4 if self.mode == 'POLICY' and phase != 'waiting_prediction' else
                  [owner for side in SIDES for owner in
                   (['human']*2 if self.sides[side]['following'] else ['hold']*2)])
        frame = dict(schema='sharpa.dagger.frame.v1', run_id=self.run_id, sequence=sequence, frame_index=self.frame_index,
                     source_timestamp_ns=stamp_ns, monotonic_ns=time.monotonic_ns(),
                     generation=self.generation, mode=self.mode, phase=phase,
                     intervention_id=self.intervention_id if self.intervening else None,
                     action_owner=owners, stage=self.stage, prompt=self.prompt,
                     model_version=getattr(self, 'model_version', None),
                     action=self.last.tolist(), state=vector(measured).tolist(),
                     action_basis='software_dispatched_target', gateway_sequence=gateway_sequence)
        if dispatch_timing is not None:
            frame['dispatch_timing'] = dispatch_timing
        self.last_frame = frame
        for event in self.events:
            self.emit({**frame, **event, 'schema': 'sharpa.dagger.event.v1'})
        self.events.clear()
        self.emit(frame)
        return frame

    def end(self, reason):
        try:
            if self.intervening and self.recorded_intervention:
                self.emit(dict(schema='sharpa.dagger.event.v1', event='human_end',
                               run_id=self.run_id, intervention_id=self.intervention_id,
                               generation=self.generation, sequence=self.sequence,
                               monotonic_ns=time.monotonic_ns(), reason=reason, sides=list(SIDES), incomplete=True))
            self.emit(dict(schema='sharpa.dagger.event.v1',event='run_end',run_id=self.run_id,
                           sequence=self.sequence,frame_index=self.frame_index,monotonic_ns=time.monotonic_ns(),reason=reason))
        finally:
            for state in self.sides.values():
                state.update(following=False, hand_anchor=None, hand_input_anchor=None)
            self.mode = 'STOPPED'
