"""DAgger dispatch loop inside the existing SDK/ROS owner; no service restarts."""
import json
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np

from .joint_timing import JOINT_MAX_AGE_S
from .dagger import DaggerAuthority, vector, fresh_prediction_budget_s, HUMAN_MODES, SIDE_SLICES
from .dagger_inputs import InputCache, InputPublishers, INPUT_TOPICS, configuration
from .dagger_io import AuditWriter, ControlChannel, OwnerCommands, FRAME_TOPIC, EVENT_TOPIC
from .policy_prepare import target_chunk
from .policy_execution import install_policy_rtc, policy_command, prepare_policy_actions
from .protocol import DT_NS, LEFT_SHARPA_SLICE, RIGHT_SHARPA_SLICE
from .ros_transport import RTCCommandLimiter, validate_action_ranges
from .stage_handoff import StageTimeline as RTCTimeline, HandoffTrajectoryRejected, validate_command_step
from .resume_handoff import prepare_resume
from .sdk_direct import chunk_command_frames, hand_joint_limits, _hand_bounds_float32, validate_hand_command


HUMAN_HAND_SPEED_RAD_S = 0.8
HUMAN_CONTROL_HZ = 100
DISPATCH_MAX_GAP_S = 0.150


def dispatch_period(mode):
    return 1 / HUMAN_CONTROL_HZ if mode in HUMAN_MODES else DT_NS / 1e9


def human_tick_elapsed(now, last_tick):
    period = 1 / HUMAN_CONTROL_HZ
    return period if last_tick is None else max(period, now-last_tick)


def dispatch_due(now, due, period, *, last_dispatch=None):
    """Enforce the dispatch gap budget and rebase late ticks without catch-up bursts."""
    gap_limit = DISPATCH_MAX_GAP_S
    late_limit = gap_limit - period
    if last_dispatch is not None and now > last_dispatch + gap_limit:
        raise RuntimeError(f'DAgger 30Hz dispatch deadline missed: dispatch gap {(now-last_dispatch)*1000:.3f}ms '
                           f'> {gap_limit*1000:.3f}ms')
    if now > due + late_limit:
        raise RuntimeError(f'DAgger 30Hz dispatch deadline missed: lateness {(now-due)*1000:.3f}ms '
                           f'> {late_limit*1000:.3f}ms')
    return now if now-due > period else due


def smooth_follow_target(target, previous, measured, dt, *, size, speed_rad_s, group):
    """Slew from the last dispatched target without clamping to loaded feedback.

    The normal MANUS/Sharpa path uses joint limits and SDK position control, not
    a target/measurement lead bound. Contact may hold the measured joint away
    from an enabled grip target; that must not prevent human following.
    """
    target = vector(target, size)
    previous = vector(previous, size)
    vector(measured, size)  # Retain finite feedback validation, never reset the target to it.
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('Human smoothing requires a positive finite tick duration')
    if not np.isfinite(speed_rad_s) or speed_rad_s <= 0:
        raise ValueError('Human smoothing requires a positive finite joint speed')
    step = speed_rad_s * dt
    return previous + np.clip(target-previous, -step, step)


def smooth_hand_target(target, previous, measured, dt, *, side, limits=None):
    """Use inward float32 bounds without repairing genuinely invalid inputs.

    The retargeter projects in float64, then InputCache stores float32. A native
    boundary can round outward during that conversion. Only that representable
    endpoint is accepted here; larger excursions retain the native rejection.
    """
    limits = hand_joint_limits() if limits is None else limits
    target = vector(target, 22)
    previous = vector(previous, 22)
    storage_limits = limits.astype(np.float32).astype(np.float64)
    if (np.any(target < np.minimum(limits[:, 0], storage_limits[:, 0]))
            or np.any(target > np.maximum(limits[:, 1], storage_limits[:, 1]))):
        validate_hand_command(target, side, limits=limits)
    validate_hand_command(previous, side, limits=limits)
    lower, upper = _hand_bounds_float32(limits)
    target = np.clip(target, lower, upper)
    command = smooth_follow_target(target, previous, measured, dt,
        size=22, speed_rad_s=HUMAN_HAND_SPEED_RAD_S, group=f'{side}_sharpa')
    # The final arithmetic must not reintroduce an outward-rounded endpoint.
    # Previous and target are legal, so this only removes numeric roundoff.
    command = np.clip(command, lower, upper)
    validate_hand_command(command, side, limits=limits)
    return command


def smooth_left_hand_target(target, previous, measured, dt):
    return smooth_hand_target(target, previous, measured, dt, side='left')


def smooth_arm_target(target, previous, dt, speed_rad_s):
    """Match GELLO's per-joint target velocity clipping during following."""
    target = vector(target, 7)
    previous = vector(previous, 7)
    step = speed_rad_s * dt
    return previous + np.clip(target - previous, -step, step)


# Compatibility for existing offline callers.
smooth_left_arm_target = smooth_arm_target


def run_owner(node, executor, feedback, recording, publish, protocol, *, gateway_speed, initial_request, session_id):
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from teleop_interfaces.msg import ArmCommandStatus
    policy_period = DT_NS/1e9
    directory = Path(os.environ['SHARPA_DAGGER_DIRECTORY'])
    frame_pub = node.create_publisher(String, FRAME_TOPIC, 30)
    event_pub = node.create_publisher(String, EVENT_TOPIC, 30)
    def publish_audit(value, encoded):
        message = String()
        message.data = encoded
        (event_pub if 'event' in value else frame_pub).publish(message)
    audit = AuditWriter(directory/'dagger', publish=publish_audit)
    def emit(value):
        audit.put(value)
    def fresh():
        value = feedback.snapshot()
        value.validate_freshness(now_ros_ns=node.get_clock().now().nanoseconds,
                                 now_monotonic_ns=time.monotonic_ns())
        return value
    current = fresh()
    validate_action_ranges(target_chunk(current.state), check_slew=False)
    hand_limits = hand_joint_limits()  # Reuse the session schema, never read it at 100 Hz.
    def validate_follow(side, source, measured):
        hand = SIDE_SLICES[side][1]
        elapsed = human_tick_elapsed(time.monotonic(), last_human_tick)
        try:
            candidate = core.last.copy()
            candidate[hand] = smooth_hand_target(
                core.hand_target(side, source, starting=True), core.last[hand], measured[hand], elapsed,
                side=side, limits=hand_limits)
            policy_command(core.last, candidate)  # Same range/slew validation as actual dispatch.
        except ValueError as error:
            label = '左侧' if side == 'left' else '右侧'
            raise ValueError(f'{label}开始跟随被拒绝，未改变控制权，继续主动保持。'
                             f'请检查手套输入及关节目标后重试。原因：{error}') from error
    core = DaggerAuthority(current.state, run_id=os.environ['SHARPA_DAGGER_RUN_ID'], emit=emit,
                           validate_follow=validate_follow,
                           hand_control=os.environ.get('SHARPA_DAGGER_HAND_CONTROL', 'absolute'),
                           hand_limits=hand_limits)
    core.model_version = json.loads((directory/'dagger_manifest.json').read_text())['model_version']
    mapping = configuration(os.environ['SHARPA_GELLO_REPO'])
    inputs = InputCache(mapping)
    ack = {}
    ack_lock = threading.Lock()
    def acknowledge(message):
        if message.session_id != session_id or message.source != 'openpi':
            return
        emit(dict(schema='sharpa.dagger.gateway.v1', event='gateway_status',
                  sequence=int(message.sequence), source=message.source, session_id=message.session_id,
                  accepted_sides=list(message.accepted_sides), faults=list(message.faults),
                  monotonic_ns=time.monotonic_ns()))
        with ack_lock:
            ack.update(sequence=int(message.sequence), received=time.monotonic(),
                       accepted=list(message.accepted_sides), faults=list(message.faults))
    subscriptions = [node.create_subscription(JointState, topic,
        lambda m, side=side, kind=kind: inputs.receive(kind, m,
            node.get_clock().now().nanoseconds, side=side), 1)
        for side, topics in INPUT_TOPICS.items() for kind, topic in topics.items()]
    subscriptions.append(node.create_subscription(ArmCommandStatus, '/teleop/arm_command_status', acknowledge, 30))
    limiter = RTCCommandLimiter(gateway_speed)
    control = ControlChannel(os.environ['SHARPA_DAGGER_SOCKET'], core)
    frames = None
    frame_index = bridge_steps = 0
    timeline = None
    pending_rtc_actions = None
    plan_done = True
    mode = initial_request['broker_mode']
    policy_limiter = limiter if mode == 'rtc' and initial_request.get('online_task_handoff') else None
    entry_bridge_until = None
    stage_handoff = None
    candidate_seed = None
    serial_plan = None
    installed_query = {}
    resume_admission = None
    first_tick = next_tick = time.monotonic()
    latest_report = dict(policy_done=True, consumed_since_install=0, phase=0)
    def reply(value):
        print(json.dumps(value, allow_nan=False), file=protocol, flush=True)
    recording_started = False  # Shared RecordingGate opens only before the first task frame.
    executor.resume_stream()
    first_tick = next_tick = time.monotonic()
    core.last_contact = first_tick
    reply(dict(status='PASS', operation='dagger_start', dagger=core.snapshot(),
               candidate_config=dict(gateway_speed=gateway_speed, limited=policy_limiter is not None)))
    reason = 'owner closed'
    commands = OwnerCommands(sys.stdin)
    publishers = InputPublishers(node)
    previous_tick = {}
    last_dispatch = None
    last_dispatch_period = policy_period
    last_human_tick = None
    timing = {}
    segment_start = time.monotonic()
    current_operation = 'idle'
    def check_dispatch(now, due):
        lateness_ms = (now-due)*1000
        fields = dict(schema='sharpa.dagger.event.v1', run_id=core.run_id,
                      monotonic_ns=time.monotonic_ns(), lateness_ms=lateness_ms,
                      limit_ms=(DISPATCH_MAX_GAP_S-policy_period)*1000,
                      dispatch_gap_limit_ms=DISPATCH_MAX_GAP_S*1000,
                      since_dispatch_ms=None if last_dispatch is None else (now-last_dispatch)*1000,
                      previous_tick=previous_tick)
        try:
            # Keep the existing dispatch timeout budget across control rates.
            rebased = dispatch_due(now, due, policy_period, last_dispatch=last_dispatch)
        except RuntimeError:
            emit(dict(event='dispatch_deadline_missed', **fields))
            raise
        if rebased != due:
            emit(dict(event='dispatch_late', **fields))
        return rebased
    try:
        while True:
            now = time.monotonic()
            if now < next_tick:
                time.sleep(min(.003, next_tick-now))
                continue
            scheduling_lateness_ms=max(0., (now-next_tick)*1000)
            next_tick = check_dispatch(now, next_tick)
            tick_start = segment_start = time.monotonic()
            cpu_start = time.thread_time()
            timing = dict(scheduling_lateness_ms=scheduling_lateness_ms)
            def mark(name):
                nonlocal segment_start
                ended = time.monotonic()
                timing[name] = (ended-segment_start)*1000
                segment_start = ended
            current_operation = 'feedback'
            audit.check()
            current = fresh()
            mark('feedback_ms')
            current_operation = 'input_cache'
            human = inputs.snapshot()
            graph = publishers.snapshot()
            if human is not None and 'sides' in graph and ('left' in human or 'right' in human):
                human = {side: value if graph['sides'].get(side) else None for side, value in human.items()}
            elif not graph['valid']:
                human = None
            mark('input_cache_ms')
            timing['graph_query_ms'] = graph['query_ms']
            current_operation = 'authority_lock'
            with core.lock:
                mark('authority_lock_ms')
                current_operation = 'authority'
                if now-core.last_contact > 5:
                    raise RuntimeError('Local DAgger controller lease expired')
                previous_generation = core.generation
                previous_intervention = core.intervention_id if core.intervening else None
                pending = control.apply(current.state, human)
                if (initial_request.get('policy_candidate') and core.intervening
                        and core.intervention_id != previous_intervention):
                    from .policy_candidate import export_curve
                    candidate_seed = dict(last=core.last.tolist(), sampled_at=time.monotonic(),
                        query=installed_query, curve=None, serial=None)
                    if (timeline is not None and stage_handoff is None and timeline.switch is None
                            and not getattr(timeline, 'entry_pending', lambda t:False)(now)):
                        candidate_seed['curve'] = export_curve(timeline)
                    elif timeline is None and serial_plan is not None and frames is not None:
                        candidate_seed['serial'] = dict(actions=serial_plan['actions'].tolist(),
                            start=serial_plan['start'].tolist(), frame_index=frame_index)
                acknowledgements = []
                with ack_lock:
                    gateway = dict(ack)
                now = time.monotonic()
                ack_window = int(np.ceil(4 * policy_period / last_dispatch_period))
                gateway_ok = (bool(gateway) and 0 <= now-gateway['received'] <= JOINT_MAX_AGE_S
                    and set(gateway['accepted']) == {'left','right'} and not gateway['faults']
                    and gateway['sequence'] >= max(0, core.sequence-ack_window))
                if now-first_tick > JOINT_MAX_AGE_S and not gateway_ok:
                    raise RuntimeError('Missing/stale/rejected FR3 gateway acknowledgement: '+str(gateway))
                target = core.step(current.state, human, gateway_ok=gateway_ok, now=now)
                if core.generation != previous_generation:
                    if timeline is not None:
                        timeline.invalidate()
                    timeline = frames = None
                    pending_rtc_actions = None
                    entry_bridge_until = None
                    plan_done = True
                    stage_handoff = None
                    resume_admission = None
                if core.mode != 'POLICY':
                    stage_handoff = None
                    timeline = frames = None
                    pending_rtc_actions = None
                    entry_bridge_until = None
                mark('authority_ms')
                current_operation = 'commands'
                for _ in range(4):
                    request = commands.next()
                    if request is None:
                        break
                    request_received_ns = time.monotonic_ns()
                    operation = request.get('operation')
                    if operation == 'close':
                        return
                    if operation == 'dagger_status':
                        acknowledgements.append(dict(status='PASS', dagger=core.snapshot(), **latest_report))
                    elif operation == 'dagger_candidate_seed':
                        acknowledgements.append(dict(status='PASS', seed=candidate_seed or dict(
                            last=core.last.tolist(), sampled_at=now, query={}, curve=None, serial=None),
                            dagger=core.snapshot()))
                    elif operation == 'dagger_stage_switch':
                        if request['generation'] != core.generation or core.mode != 'POLICY' or core.intervening:
                            acknowledgements.append(dict(status='PASS', rejected=True))
                            continue
                        if (timeline is None or frame_index < bridge_steps or mode != 'rtc'
                                or getattr(timeline, 'entry_pending', lambda t:False)(now)):
                            acknowledgements.append(dict(status='PASS', entry_pending=True))
                            continue
                        boundary = timeline.begin_switch(request['task_epoch'], request['request_id'], now,
                            finish_chunk=request.get('finish_chunk') is True)
                        # Revoke old inference tickets while retaining the moving source curve.
                        core.generation += 1
                        stage_handoff = None
                        core.event('stage_switch_requested', boundary=boundary)
                        acknowledgements.append(dict(status='PASS', dagger=core.snapshot(), boundary=boundary))
                    elif operation == 'dagger_stage_handoff':
                        if (request['generation'] != core.generation or core.mode != 'POLICY'
                                or core.intervening or timeline is None):
                            acknowledgements.append(dict(status='PASS', rejected=True))
                            continue
                        actions, clipping = prepare_policy_actions(request['actions'],
                            limiter=policy_limiter, max_correction_rad=request['prediction_clip_rad'])
                        try:
                            result = timeline.prepare_handoff(actions, request['ticket'], now, next_tick,
                                core.last, gateway_speed, validate_action_ranges, validate_continuation=False,
                                limit_step=policy_limiter.step_toward)
                        except HandoffTrajectoryRejected as error:
                            acknowledgements.append(dict(status='PASS', rejected=True, reason=str(error)))
                            continue
                        stage_handoff = dict(token=result['token'], stage=request['stage'], prompt=request['prompt'],
                                             query=request.get('query', {}))
                        core.event('stage_handoff_armed', **result)
                        acknowledgements.append(dict(status='PASS', **result, prediction_clipping=clipping))
                    elif operation == 'dagger_request_policy':
                        if request.get('generation') != core.generation:
                            acknowledgements.append(dict(status='PASS',rejected=True))
                            continue
                        if core.mode not in ('IDLE', 'HOLD', 'POLICY', 'RESUMING') or core.intervening:
                            # A takeover can arrive after the coordinator reads status.
                            acknowledgements.append(dict(status='PASS',rejected=True,
                                                         reason='policy authority changed'))
                            continue
                        core.begin_policy()
                        timeline = frames = None
                        pending_rtc_actions = None
                        entry_bridge_until = None
                        plan_done = True
                        stage_handoff = None
                        target = core.hold.copy()
                        acknowledgements.append(dict(status='PASS', dagger=core.snapshot()))
                    elif operation == 'dagger_snapshot':
                        if (request['generation'] != core.generation or core.mode != 'POLICY'
                                or timeline is None or frame_index < bridge_steps or timeline.switch is not None
                                or getattr(timeline, 'entry_pending', lambda t:False)(now)):
                            acknowledgements.append(dict(status='PASS', rejected=True))
                        else:
                            context = timeline.snapshot(now, delay_steps=request['delay_steps'],
                                schedule=request['schedule'], weight=request['weight'],
                                hard_prefix=request.get('hard_prefix', False))
                            context['previous_actions'] = context['previous_actions'].tolist()
                            acknowledgements.append(dict(status='PASS', context=context))
                    elif operation == 'dagger_resume_candidate':
                        if (request['generation'] != core.generation or core.mode != 'RESUMING'
                                or not core.intervening or not core.resume_token
                                or request.get('resume_token') != core.resume_token):
                            acknowledgements.append(dict(status='PASS', rejected=True, reason='obsolete restoration authority'))
                            continue
                        def validate_window(window):
                            # Existing validator expects (50,58); overlap windows
                            # to keep all transitions when serial playback is slow.
                            for start in range(0, len(window), 49):
                                section = window[start:start+50]
                                padded = target_chunk(section[-1])
                                padded[:len(section)] = section
                                validate_action_ranges(padded)
                        try:
                            now = time.monotonic()
                            entry = prepare_resume(request.get('snapshot'), dict(
                                run_id=core.run_id, control_intervention_id=core.intervention_id,
                                stage=request.get('stage'), prompt=request['prompt'], model_version=core.model_version,
                                mode=mode, speed_scale=initial_request['speed_scale'],
                                execute_steps=initial_request['execute_steps']), core.last, now,
                                prepare=lambda actions:prepare_policy_actions(actions,limiter=policy_limiter,
                                    max_correction_rad=request['prediction_clip_rad']), validate=validate_window,
                                step=lambda before,after:validate_command_step(before,after,gateway_speed),
                                task_epoch=request.get('task_epoch',0))
                            # Admission includes IPC, projection and bridge validation time.
                            fresh_prediction_budget_s(entry['captured'],time.monotonic_ns())
                        except (ValueError, KeyError, TypeError, TimeoutError) as error:
                            core.event('resume_candidate_rejected', token=core.resume_token, reason=str(error))
                            acknowledgements.append(dict(status='PASS',rejected=True,reason=str(error)))
                            continue
                        timeline, frames = entry['timeline'], entry['frames']
                        frame_index = 0
                        bridge_steps = entry['bridge_steps'] if mode=='serial' else 0
                        pending_rtc_actions = entry_bridge_until = stage_handoff = serial_plan = None
                        if not core.accept_policy(request['generation'], stage=request.get('stage'), prompt=request['prompt']):
                            raise RuntimeError('DAgger restoration authority changed during admission')
                        installed_query = request['snapshot']['query']
                        resume_admission = dict(token=core.resume_token,**entry['metrics'])
                        core.event('resume_candidate_armed', **resume_admission)
                        plan_done = False
                        acknowledgements.append(dict(status='PASS',skipped=timeline.skipped if timeline else 0,
                            resume_candidate=entry['metrics'],prediction_clipping=entry['clipping']))
                    elif operation == 'dagger_install':
                        if request['generation'] != core.generation or core.mode not in ('POLICY','RESUMING'):
                            acknowledgements.append(dict(status='PASS', rejected=True, reason='obsolete authority'))
                            continue
                        actions, clipping = prepare_policy_actions(request['actions'],
                            limiter=policy_limiter, max_correction_rad=request['prediction_clip_rad'])
                        receipt = request.get('receipt')
                        if receipt is not None:
                            if timeline is None or core.mode != 'POLICY':
                                acknowledgements.append(dict(status='PASS', rejected=True, reason='obsolete prefix'))
                                continue
                            result = install_policy_rtc(timeline, actions, receipt, now, core.last,
                                arm_speed=gateway_speed if policy_limiter is not None else None,
                                task_epoch=timeline.task_epoch)
                            if result.get('rejected'):
                                acknowledgements.append(dict(status='PASS', **result))
                                continue
                            steps = result.get('entry_bridge_steps', 0)
                            entry_bridge_until = timeline.installed_at + steps / timeline.node_hz if steps else None
                            frame_index = bridge_steps
                        else:
                            admission_ns = time.monotonic_ns()
                            admission_timing = dict(
                                request_received_monotonic_ns=request_received_ns,
                                admission_monotonic_ns=admission_ns,
                                dispatch_wait_ms=(request_received_ns-request.get(
                                    'install_request_monotonic_ns', request_received_ns))/1e6,
                                action_validation_ms=(admission_ns-request_received_ns)/1e6,
                                observation_age_ms=(admission_ns-request['captured_monotonic_ns'])/1e6)
                            core.event('fresh_prediction_admission', **admission_timing)
                            try:
                                fresh_prediction_budget_s(request['captured_monotonic_ns'], time.monotonic_ns())
                            except ValueError as error:
                                if request.get('resume_fallback') and core.mode=='RESUMING' and core.intervening:
                                    acknowledgements.append(dict(status='PASS',rejected=True,
                                        refresh_prediction=True,reason=str(error)))
                                    continue
                                raise
                            count = initial_request['execute_steps'] if mode == 'serial' else 50
                            frames, bridge_steps = chunk_command_frames(actions, current.state,
                                execute_steps=count, speed_scale=initial_request['speed_scale'],
                                approach_speed_rad_s=initial_request['approach_speed_rad_s'])
                            serial_plan = dict(actions=actions, start=current.state.copy())
                            frame_index = 0
                            timeline = None
                            pending_rtc_actions = actions if mode == 'rtc' else None
                            entry_bridge_until = None
                            result = dict(skipped=0, admission_timing=admission_timing)
                        if not core.accept_policy(request['generation'], stage=request.get('stage'), prompt=request['prompt']):
                            raise RuntimeError('DAgger authority changed during install')
                        installed_query = request.get('query', {})
                        if request.get('resume_fallback'):
                            core.event('resume_candidate_fallback', token=core.resume_token,
                                       reason=request['resume_fallback'], query_id=installed_query.get('query_id'))
                        plan_done = False
                        acknowledgements.append(dict(status='PASS', **result, prediction_clipping=clipping))
                    else:
                        raise ValueError('Unknown DAgger owner operation: '+str(operation))
                mark('commands_ms')
                current_operation = 'target'
                # Match ordinary rosbag playback: Home/entry bridge and READY/IDLE
                # hold are unrecorded; open the shared gate before the first task frame.
                playing_entry_frames = (frames is not None and not plan_done
                    and (mode == 'serial' or frame_index < bridge_steps))
                first_task_frame = (core.mode == 'POLICY' and (
                    frame_index >= bridge_steps if playing_entry_frames
                    else timeline is not None or pending_rtc_actions is not None))
                if first_task_frame and not recording_started:
                    current_operation = 'recording_start'
                    recording.start()
                    recording_started = True
                    executor.resume_stream()
                    current = fresh()
                    # Gate activation is an inter-phase operation, not a missed control tick.
                    now = next_tick = time.monotonic()
                    last_dispatch = None
                    current_operation = 'target'
                phase = 'hold'
                if core.mode == 'POLICY':
                    if frames is not None and not plan_done and (mode == 'serial' or frame_index < bridge_steps):
                        target = frames[min(frame_index, len(frames)-1)]
                        phase = 'approach' if frame_index < bridge_steps else 'policy'
                        frame_index += 1
                        plan_done = timeline is None and frame_index >= len(frames)
                        latest_report = dict(policy_done=plan_done, consumed_since_install=max(0, frame_index-bridge_steps), phase=0)
                    elif timeline is not None or pending_rtc_actions is not None:
                        if pending_rtc_actions is not None:
                            # Anchor to the actual bridge completion tick. Dispatch
                            # counts and monotonic time can differ by scheduler jitter.
                            timeline = RTCTimeline(pending_rtc_actions, now,
                                initial_request['speed_scale'], task_epoch=0)
                            pending_rtc_actions = None
                        sample_time = (max(timeline.installed_at, next_tick)
                            if entry_bridge_until is not None and next_tick <= entry_bridge_until else now)
                        target = timeline.sample(sample_time)
                        phase = 'stage_bridge' if stage_handoff is not None else 'policy'
                        status = timeline.status(now)
                        latest_report = dict(policy_done=False, **status)
                    elif plan_done:
                        target = core.last.copy()
                        phase = 'waiting_prediction'
                elif core.mode in HUMAN_MODES:
                    phase = 'human_follow'
                    elapsed = human_tick_elapsed(now, last_human_tick)
                    for side, state in core.sides.items():
                        if not state['following']:
                            continue
                        arm, hand = SIDE_SLICES[side]
                        selected = mapping[side] if side in mapping else mapping
                        # Match each side's established GELLO soft range and independent velocity limit.
                        lower = np.minimum(limiter.lower[arm]+selected['margin'], current.state[arm])
                        upper = np.maximum(limiter.upper[arm]-selected['margin'], current.state[arm])
                        target[arm] = np.clip(target[arm], lower, upper)
                        target[arm] = smooth_arm_target(target[arm], core.last[arm], elapsed,
                            min(selected['arm_speed'], gateway_speed))
                        target[hand] = smooth_hand_target(target[hand], core.last[hand],
                            current.state[hand], elapsed, side=side, limits=hand_limits)
                if core.mode in HUMAN_MODES:
                    last_human_tick = now
                else:
                    last_human_tick = None
                if core.mode == 'POLICY':
                    command = policy_command(core.last, target,
                        limiter=policy_limiter, arm_speed=gateway_speed)
                elif core.mode in HUMAN_MODES:
                    # Human targets already use independent joint velocity limits.
                    # Validate the transition without RTC's shared interpolation fraction.
                    command = policy_command(core.last, target)
                else:
                    command = policy_command(core.last, target,
                        limiter=limiter, arm_speed=gateway_speed)
                mark('target_ms')
                next_tick = check_dispatch(time.monotonic(), next_tick)
                current_operation = 'sdk_send'
                current.validate_freshness(now_ros_ns=node.get_clock().now().nanoseconds,
                                          now_monotonic_ns=time.monotonic_ns())
                executor.send(command[LEFT_SHARPA_SLICE], command[RIGHT_SHARPA_SLICE])
                mark('sdk_send_ms')
                current_operation = 'arm_publish'
                sequence, stamp = publish(command)
                if resume_admission is not None:
                    core.event('resume_candidate_applied', **resume_admission)
                    resume_admission = None
                if timeline is not None:
                    timeline.mark_dispatched(now, command)
                    if stage_handoff and timeline.applied_token == stage_handoff['token']:
                        installed_query = stage_handoff['query']
                        core.accept_policy(core.generation, stage=stage_handoff['stage'], prompt=stage_handoff['prompt'])
                        core.event('stage_handoff_applied', token=stage_handoff['token'])
                        stage_handoff = None
                    latest_report = dict(policy_done=False, **timeline.status(now))
                last_dispatch = time.monotonic()
                last_dispatch_period = dispatch_period(core.mode)
                mark('arm_publish_ms')
                current_operation = 'audit_enqueue'
                core.commit(command, current.state, sequence=sequence, stamp_ns=stamp, phase=phase,
                            gateway_sequence=gateway.get('sequence'), dispatch_timing=dict(timing))
                mark('audit_enqueue_ms')
                current_operation = 'replies'
                control.confirm(pending)
                for report in acknowledgements:
                    if 'dagger' in report:
                        report['dagger'] = core.snapshot()
                    reply(report)
                mark('replies_ms')
            previous_tick = dict(timing, total_ms=(time.monotonic()-tick_start)*1000,
                                 thread_cpu_ms=(time.thread_time()-cpu_start)*1000)
            period = dispatch_period(core.mode)
            if previous_tick['total_ms'] > period*1000:
                emit(dict(schema='sharpa.dagger.event.v1', event='dispatch_slow_tick',
                          run_id=core.run_id, monotonic_ns=time.monotonic_ns(), **previous_tick))
            next_tick += period
            current_operation = 'idle'
    except BaseException as error:
        reason = str(error) or type(error).__name__
        # Wake requests before slow audit / hardware shutdown can hide this cause
        # behind the RPC confirmation timeout. No failed frame is acknowledged.
        control.fail(reason)
        try:
            emit(dict(schema='sharpa.dagger.event.v1', event='dispatch_failure',
                      run_id=core.run_id, monotonic_ns=time.monotonic_ns(), reason=reason,
                      operation=current_operation, partial_tick=dict(timing),
                      unfinished_segment_ms=(time.monotonic()-segment_start)*1000,
                      previous_tick=previous_tick))
        except Exception:
            pass  # Diagnostic publication failure must not replace the original fault.
        raise
    finally:
        # Reporting failures must never skip the caller's existing disable path.
        commands.close()
        publishers.close()
        try:
            core.end(reason)
        finally:
            try:
                control.close()
            finally:
                for subscription in subscriptions:
                    node.destroy_subscription(subscription)
                audit.close()
