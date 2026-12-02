"""Follow admission / failed-dispatch RPC regressions. Never opens real devices."""
import json
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from deploy.fr3_sharpa_runtime import dagger_owner as owner, policy_execution
from deploy.fr3_sharpa_runtime.dagger import DaggerAuthority
from deploy.fr3_sharpa_runtime.dagger_io import ControlChannel, rpc
from deploy.fr3_sharpa_runtime.protocol import SHARPA_JOINT_NAMES


def inputs():
    now = time.monotonic()
    return {side: dict(arm=np.zeros(7), hand=np.zeros(22), arm_time=now, hand_time=now,
        session=side, timeout_s=.2, sensitivity=[1]*7, max_delta=[1.5]*7,
        margin=[0]*7, arm_speed=.8) for side in ('left', 'right')}


def wait_for(predicate, timeout=2.):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(.01)
    raise AssertionError('Condition did not complete')


def start_call(channel, command='takeover'):
    result = {}
    def call():
        try:
            result['value'] = channel.command(command, request_id='test',
                expected_generation=channel.authority.generation)
        except Exception as error:
            result['error'] = error
    thread = threading.Thread(target=call)
    thread.start()
    wait_for(lambda: not channel.requests.empty())
    return thread, result


@pytest.mark.parametrize('applied', [False, True])
def test_owner_failure_releases_queued_and_applied_requests_without_false_success(tmp_path, applied):
    tmp_path.chmod(0o700)
    core = DaggerAuthority(np.zeros(58), run_id='test', emit=lambda _: None)
    core.begin_policy()
    core.accept_policy(core.generation, stage='pickup', prompt='test')
    channel = ControlChannel(tmp_path/'control.sock', core)
    try:
        thread, result = start_call(channel)
        pending = channel.apply(core.last, inputs()) if applied else []
        assert thread.is_alive()  # Applied does not mean dispatched/committed.
        channel.fail('synthetic SDK failure before commit')
        channel.confirm(pending)  # Late confirmation must never overwrite failure.
        thread.join(timeout=.2)
        assert not thread.is_alive()
        assert 'synthetic SDK failure' in str(result['error'])
        assert 'value' not in result and core.frame_index == -1
        with pytest.raises(ValueError, match='synthetic SDK failure'):
            channel.command('hold', request_id='new', expected_generation=core.generation)
    finally:
        channel.close()


def test_success_is_confirmed_only_after_committed_frame(tmp_path):
    tmp_path.chmod(0o700)
    core = DaggerAuthority(np.zeros(58), run_id='test', emit=lambda _: None)
    core.begin_policy(); core.accept_policy(core.generation, stage='pickup', prompt='test')
    channel = ControlChannel(tmp_path/'control.sock', core)
    try:
        thread, result = start_call(channel)
        pending = channel.apply(core.last, inputs())
        assert thread.is_alive()
        core.commit(core.last, core.last, sequence=0, stamp_ns=1,
                    phase='hold', gateway_sequence=0)
        channel.confirm(pending)
        thread.join(timeout=.2)
        assert result['value']['frame_index'] == 0 and not channel.inflight
    finally:
        channel.close()


def test_close_rejects_outstanding_request_instead_of_leaving_confirmation_timeout(tmp_path):
    tmp_path.chmod(0o700)
    core = DaggerAuthority(np.zeros(58), run_id='test', emit=lambda _: None)
    channel = ControlChannel(tmp_path/'control.sock', core)
    thread, result = start_call(channel)
    channel.close()
    thread.join(timeout=.2)
    assert '执行器已结束' in str(result['error']) and not isinstance(result['error'], TimeoutError)


@pytest.fixture
def running_owner(tmp_path, monkeypatch, request):
    tmp_path.chmod(0o700)
    sock = tmp_path/'dagger.sock'
    for key, value in dict(SHARPA_DAGGER_DIRECTORY=str(tmp_path), SHARPA_DAGGER_RUN_ID='live-test',
                           SHARPA_DAGGER_SOCKET=str(sock), SHARPA_GELLO_REPO=str(tmp_path),
                           SHARPA_COMPACT_RECORDS='1').items():
        monkeypatch.setenv(key, value)
    (tmp_path/'dagger_manifest.json').write_text('{"model_version":"test-only"}')
    class Message:
        pass
    for module, fields in [('sensor_msgs.msg', dict(JointState=Message)),
                           ('std_msgs.msg', dict(String=Message)),
                           ('teleop_interfaces.msg', dict(ArmCommandStatus=Message))]:
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**fields))
    mapping = {side: {key: value for key, value in source.items() if key in
                ('sensitivity', 'max_delta', 'margin', 'arm_speed', 'timeout_s')}
               for side, source in inputs().items()}
    monkeypatch.setattr(owner, 'configuration', lambda _: mapping)
    human_targets = {side: dict(arm=np.zeros(7), hand=np.zeros(22)) for side in ('left', 'right')}
    class Cache:
        def __init__(self, *args): pass
        def receive(self, *args, **kwargs): pass
        def snapshot(self):
            result = inputs()
            for side, values in human_targets.items():
                result[side].update(arm=values['arm'].copy(), hand=values['hand'].copy())
            return result
    monkeypatch.setattr(owner, 'InputCache', Cache)
    class Limiter:
        def __init__(self, *args):
            self.lower = np.full(58, -3.)
            self.upper = np.full(58, 3.)
        def step_toward(self, previous, target): return target.copy()
    monkeypatch.setattr(owner, 'RTCCommandLimiter', Limiter)
    monkeypatch.setattr(owner, 'hand_joint_limits', lambda: np.tile([-3., 3.], (22, 1)))
    monkeypatch.setattr(owner, 'validate_action_ranges', lambda *args, **kwargs: None)
    monkeypatch.setattr(policy_execution, 'validate_action_ranges', lambda *args, **kwargs: None)
    stop = threading.Event()
    class Commands:
        def __init__(self, *args): pass
        def next(self): return {'operation': 'close'} if stop.is_set() else None
        def close(self): pass
    monkeypatch.setattr(owner, 'OwnerCommands', Commands)
    saved = {}
    side, last_target, measured_angle = getattr(request, 'param', ('right', -.289715, -.074830))
    arm_slice, hand_slice = owner.SIDE_SLICES[side]
    ring = hand_slice.start + SHARPA_JOINT_NAMES.index('ring_MCP_AA')
    class Channel(ControlChannel):
        def __init__(self, path, core):
            # Reproduce episode145: active grip has 0.21492rad target/feedback error.
            core.last[ring] = last_target
            core.hold = core.last.copy()
            core.mode = 'HOLDING'; core.intervening = True; core.intervention_id = 4
            saved['core'] = core
            super().__init__(path, core)
    monkeypatch.setattr(owner, 'ControlChannel', Channel)
    callbacks, frames = {}, []
    class Node:
        def create_publisher(self, kind, topic, depth):
            return SimpleNamespace(publish=lambda msg: frames.append((topic, json.loads(msg.data))))
        def create_subscription(self, kind, topic, callback, depth):
            callbacks[topic] = callback
            return topic
        def destroy_subscription(self, *args): pass
        def get_publishers_info_by_topic(self, topic): return [object()]
        def get_clock(self): return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=time.time_ns()))
    class SDK:
        def __init__(self):
            self.measured = np.zeros(58, dtype=np.float32)
            self.measured[ring] = measured_angle
            self.sends = []
            self.send_times = []
            self.fault = False
        def resume_stream(self): pass
        def send(self, left, right):
            if self.fault and saved['core'].sides['right']['following']:
                raise RuntimeError('synthetic SDK send failure')
            self.sends.append((left.copy(), right.copy()))
            self.send_times.append(time.monotonic())
        def stop(self): pytest.fail('Starting/stopping following must not disable hands')
    sdk = SDK()
    def publish(command):
        seq = len(sdk.sends)
        sdk.measured[:7] = command[:7]
        sdk.measured[29:36] = command[29:36]
        callbacks['/teleop/arm_command_status'](SimpleNamespace(session_id='session', source='openpi',
            sequence=seq, accepted_sides=['left', 'right'], faults=[]))
        return seq, time.time_ns()
    feedback = SimpleNamespace(snapshot=lambda: SimpleNamespace(state=sdk.measured.copy(), validate_freshness=lambda **kw: None))
    protocol = SimpleNamespace(write=lambda value: None, flush=lambda: None)
    errors = []
    def work():
        try:
            owner.run_owner(Node(), sdk, feedback,
                SimpleNamespace(start=lambda: pytest.fail('No task frame means no recorder start')),
                publish, protocol, gateway_speed=.8, initial_request={'broker_mode': 'rtc'}, session_id='session')
        except BaseException as error:
            errors.append(error)
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    def status(): return rpc(sock, 'live-test', renew_contact=True)
    wait_for(lambda: sock.exists())
    wait_for(lambda: status()['mode'] == 'HOLD')
    def command(name):
        value = status()
        return rpc(sock, 'live-test', name, request_id=f'{name}-{value["sequence"]}', expected_generation=value['generation'])
    yield SimpleNamespace(sdk=sdk, core=saved['core'], thread=thread, errors=errors, frames=frames,
                          ring=ring, side=side, human_targets=human_targets,
                          status=status, command=command)
    stop.set()
    thread.join(timeout=2)
    assert not thread.is_alive()


@pytest.mark.parametrize('running_owner', [
    ('right', -.289715, -.074830),  # User's current screenshot.
    ('right', -.293022096, -.078102112),  # episode145.
    ('left', -.289715, -.074830),
], indirect=True)
def test_loaded_grip_can_start_following_without_resetting_to_measured_pose(running_owner):
    run = running_owner
    side = run.side
    hand_slice = owner.SIDE_SLICES[side][1]
    hand_index = 0 if side == 'left' else 1
    before = run.core.last[hand_slice].copy()
    # Keep the glove grip at its prior target: the loaded measured joint remains
    # >0.15rad away throughout. Neither admission nor ongoing following may fail.
    run.human_targets[side]['hand'][:] = before
    assert abs(before[run.ring-hand_slice.start]-run.sdk.measured[run.ring]) > .21
    count = len(run.sdk.sends)
    assert run.command('follow_'+side)['mode'] == 'HUMAN_'+side.upper()
    wait_for(lambda: len(run.sdk.sends) >= count+20)
    assert run.thread.is_alive() and not run.errors
    assert all(np.array_equal(pair[hand_index], before) for pair in run.sdk.sends[count:])
    # A new glove pose ramps from the last target; it must not jump to feedback.
    run.human_targets[side]['hand'][:] = .4
    count = len(run.sdk.sends)
    wait_for(lambda: len(run.sdk.sends) >= count+30)
    assert np.max(run.sdk.sends[-1][hand_index]) > .15
    for index in range(count, len(run.sdk.sends)):
        dt = max(.01, run.sdk.send_times[index]-run.sdk.send_times[index-1])
        delta = np.abs(run.sdk.sends[index][hand_index]-run.sdk.sends[index-1][hand_index])
        assert np.max(delta) <= .8*dt+.003
    assert run.status()['mode'] == 'HUMAN_'+side.upper() and not run.errors
    assert run.command('hold_'+side)['mode'] == 'HOLDING'
    wait_for(lambda: run.status()['mode'] == 'HOLD')
    count = len(run.sdk.sends)
    locked = run.core.last.copy()
    run.human_targets[side]['hand'][:] = -.4
    wait_for(lambda: len(run.sdk.sends) >= count+3)
    np.testing.assert_array_equal(run.core.last, locked)
    assert run.command('resume')['mode'] == 'RESUMING'


def test_real_owner_reports_send_failure_instead_of_generic_confirmation_timeout(running_owner):
    run = running_owner
    # Admission is allowed even with the same loaded grasp offset as the screenshot.
    run.sdk.fault = True
    with pytest.raises(RuntimeError, match='synthetic SDK send failure') as caught:
        run.command('follow_right')
    assert 'did not confirm' not in str(caught.value)
    wait_for(lambda: bool(run.errors))
    assert not any(frame.get('event') == 'human_follow' for _, frame in run.frames)


def test_bilateral_follow_and_stopping_one_side_preserve_the_other(running_owner):
    run = running_owner
    assert run.command('follow_left')['mode'] == 'HUMAN_LEFT'
    left_anchor = run.core.sides['left']['anchor'].copy()
    assert run.command('follow_right')['mode'] == 'HUMAN_BOTH'
    np.testing.assert_array_equal(run.core.sides['left']['anchor'], left_anchor)
    run.human_targets['left']['hand'][:] = .4
    run.human_targets['right']['hand'][:] = .4
    count = len(run.sdk.sends)
    wait_for(lambda: len(run.sdk.sends) >= count+10)
    assert run.command('hold_right')['mode'] == 'HUMAN_LEFT'
    locked_right = run.core.last[36:].copy()
    left_before = run.core.last[:29].copy()
    count = len(run.sdk.sends)
    wait_for(lambda: len(run.sdk.sends) >= count+8)
    np.testing.assert_array_equal(run.core.last[36:], locked_right)
    assert np.max(run.core.last[:29]-left_before) > 0
    wait_for(lambda: run.status()['sides']['right']['hold_confirmed'])
    assert run.command('follow_right')['mode'] == 'HUMAN_BOTH'
    assert run.command('hold')['mode'] == 'HOLDING'
    wait_for(lambda: run.status()['mode'] == 'HOLD')
    assert run.command('resume')['mode'] == 'RESUMING'
    assert not run.errors


@pytest.mark.parametrize('side', ['left', 'right'])
def test_hand_follow_keeps_independent_slew_without_measured_lead_clamp(side):
    state, _ = valid_robot_target()
    measured = state[7:29].copy()
    previous = measured.copy()
    ring = SHARPA_JOINT_NAMES.index('ring_MCP_AA')
    measured[ring], previous[ring] = -.074830, -.289715
    target = previous.copy()
    target[ring] = .2
    for _ in range(120):
        command = owner.smooth_hand_target(target, previous, measured, .01, side=side)
        assert np.max(np.abs(command-previous)) <= .008001
        previous = command
    np.testing.assert_allclose(previous, target, atol=1e-6)
    # Loaded feedback stays unchanged even when a contact force resists motion.
    assert np.max(np.abs(previous-measured)) > .15


@pytest.mark.parametrize('field', ['target', 'previous', 'measured'])
def test_nonfinite_hand_input_is_still_rejected(field):
    values = {key: np.zeros(22) for key in ('target', 'previous', 'measured')}
    values[field][3] = np.nan
    with pytest.raises(ValueError, match='finite'):
        owner.smooth_hand_target(**values, dt=.01, side='right')


@pytest.mark.parametrize('dt', [0., -.01, float('nan')])
def test_invalid_tick_duration_is_still_rejected(dt):
    with pytest.raises(ValueError, match='positive finite'):
        owner.smooth_hand_target(np.zeros(22), np.zeros(22), np.zeros(22), dt, side='right')


def valid_robot_target():
    safety = pytest.importorskip('teleop_core.safety')
    from deploy.fr3_sharpa_runtime.sdk_direct import hand_joint_limits
    limits = hand_joint_limits()
    arms = (np.asarray(safety.LOWER_LIMITS)+np.asarray(safety.UPPER_LIMITS))/2
    hands = limits.mean(axis=1)
    return np.concatenate((arms[:7], hands, arms[7:], hands)).astype(np.float32), limits


@pytest.mark.parametrize('side', ['left', 'right'])
@pytest.mark.parametrize('edge', [0, 1])
def test_human_follow_native_boundaries_survive_float32_and_final_dispatch(side, edge):
    from deploy.fr3_sharpa_runtime.dagger_hand_retarget import project_target
    from deploy.fr3_sharpa_runtime.sdk_direct import _hand_bounds_float32
    previous, limits = valid_robot_target()
    part = owner.SIDE_SLICES[side][1]
    lower, upper = _hand_bounds_float32(limits)
    boundary = (lower, upper)[edge]
    previous[part] = boundary + (.004 if edge == 0 else -.004)
    measured = limits.mean(axis=1).astype(np.float32)
    original = limits[:, edge].copy()
    projected, _ = project_target(SHARPA_JOINT_NAMES, original, limits)
    source = np.asarray(projected, dtype=np.float32)  # Actual InputCache representation.
    # At least one native boundary rounds outside the driver's float64 limits.
    assert np.any((source < limits[:, 0]) | (source > limits[:, 1]))
    candidate = previous.copy()
    candidate[part] = owner.smooth_hand_target(source, previous[part], measured, .01, side=side)
    command = policy_execution.policy_command(previous, candidate)
    np.testing.assert_array_equal(command[part], boundary)
    assert np.max(np.abs(command[part]-previous[part])) <= .008001
    assert np.all(command[part] >= limits[:, 0]) and np.all(command[part] <= limits[:, 1])
    np.testing.assert_array_equal(original, limits[:, edge])
    np.testing.assert_array_equal(source, np.asarray(projected, dtype=np.float32))
    np.testing.assert_array_equal(measured, limits.mean(axis=1).astype(np.float32))


@pytest.mark.parametrize('side', ['left', 'right'])
@pytest.mark.parametrize('field', ['target', 'previous'])
def test_human_follow_boundary_repair_does_not_hide_real_invalid_angles(side, field):
    state, limits = valid_robot_target()
    values = dict(target=state[7:29].copy(), previous=state[7:29].copy(), measured=state[7:29].copy())
    values[field][5] = limits[5, 0]-.001
    with pytest.raises(ValueError, match=side + ' Sharpa index_MCP_FE'):
        owner.smooth_hand_target(**values, dt=.01, side=side)


@pytest.mark.parametrize('side', ['left', 'right'])
def test_interior_hand_follow_preserves_existing_per_joint_slew(side):
    from deploy.fr3_sharpa_runtime.sdk_direct import _hand_bounds_float32
    state, limits = valid_robot_target()
    lower, upper = _hand_bounds_float32(limits)
    previous = state[7:29].copy()
    measured = previous.copy()
    random = np.random.default_rng(195)
    for _ in range(100):
        target = random.uniform(lower, upper).astype(np.float32)
        expected = previous + np.clip(target-previous, -.008, .008)
        command = owner.smooth_hand_target(target, previous, measured, .01, side=side, limits=limits)
        np.testing.assert_array_equal(command, expected)
        previous = command


@pytest.mark.parametrize('side', ['left', 'right'])
def test_range_failure_reports_joint_value_bounds_and_excess(side):
    previous, limits = valid_robot_target()
    candidate = previous.copy()
    part = owner.SIDE_SLICES[side][1]
    candidate[part.start+5] = limits[5, 0]-.001
    with pytest.raises(ValueError) as caught:
        policy_execution.policy_command(previous, candidate)
    message = str(caught.value)
    assert side + ' Sharpa SDK command exceeds Wave joint limits' in message
    assert 'index_MCP_FE action[1]=' in message
    assert 'allowed [' in message and 'excess=' in message


def test_real_range_validator_accepts_loaded_grip_but_prepare_gate_is_unchanged():
    from deploy.fr3_sharpa_runtime.feedback import LiveFeedback
    from deploy.fr3_sharpa_runtime.preflight import execute_preflight
    from deploy.fr3_sharpa_runtime.policy_prepare import target_chunk
    previous, _ = valid_robot_target()
    ring = SHARPA_JOINT_NAMES.index('ring_MCP_AA')
    previous[36+ring] = -.289715
    measured = previous.copy()
    measured[36+ring] = -.074830
    hand_target = previous[36:].copy()
    hand_target[ring] = -.1
    candidate = previous.copy()
    candidate[36:] = owner.smooth_hand_target(hand_target, previous[36:], measured[36:], .01, side='right')
    command = policy_execution.policy_command(previous, candidate)
    assert abs(command[36+ring]-measured[36+ring]) > .15
    np.testing.assert_allclose(command[36+ring], previous[36+ring]+.008, atol=1e-6)
    # The separate first-target/prepare entry check retains its existing limit.
    feedback = LiveFeedback(measured, (1_000_000_000,)*4, (1_000_000_000,)*4)
    with pytest.raises(ValueError, match='right_sharpa first-target delta'):
        execute_preflight(target_chunk(command), feedback,
            now_ros_ns=1_000_000_001, now_monotonic_ns=1_000_000_001, groups=('right_sharpa',))


def test_real_command_validator_still_rejects_out_of_range_hand():
    previous, limits = valid_robot_target()
    candidate = previous.copy()
    candidate[36] = limits[0, 1]+.01
    with pytest.raises(ValueError, match='Wave joint limits'):
        policy_execution.policy_command(previous, candidate)


def test_real_command_validator_still_rejects_excessive_single_step():
    previous, limits = valid_robot_target()
    index = int(np.flatnonzero(limits[:, 1]-limits[:, 0] > .6)[0])
    candidate = previous.copy()
    candidate[36+index] += .26
    with pytest.raises(ValueError, match='slew limit'):
        policy_execution.policy_command(previous, candidate)


@pytest.mark.parametrize('side_index', range(4))
def test_joint_feedback_250ms_freshness_is_unchanged(side_index):
    from deploy.fr3_sharpa_runtime.feedback import LiveFeedback
    stamps = [1_000_000_000]*4
    stamps[side_index] -= 250_000_001
    feedback = LiveFeedback(np.zeros(58), tuple(stamps), (1_000_000_000,)*4)
    with pytest.raises(ValueError, match='Stale/future feedback timestamp'):
        feedback.validate_freshness(now_ros_ns=1_000_000_000, now_monotonic_ns=1_000_000_000)
