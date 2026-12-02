"""Recorder callback backlog regressions; no ROS nodes or hardware are started."""
from collections import deque
import json
from types import SimpleNamespace

import pytest

from deploy.fr3_sharpa_control import mcap_capture
from deploy.fr3_sharpa_control.controller import DeploymentController
from deploy.fr3_sharpa_control.recorder_receive import receive_batch
from deploy.fr3_sharpa_runtime.tactile_recording import channels


@pytest.fixture
def tactile_capture(tmp_path, monkeypatch):
    streams = channels()
    capture = mcap_capture.Capture(tmp_path, dict(devices=[dict(channels=streams)]), streams)
    clock = SimpleNamespace(now=10.229)
    monkeypatch.setattr(mcap_capture, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    required = [ch for ch in streams if mcap_capture.channel_role(ch) == 'sensor']
    assert len(required) == 40
    stale_fingers = ('/left/tactile/index/', '/left/tactile/middle/',
                     '/right/tactile/ring/', '/right/tactile/pinky/')
    for ch in required:
        source = ch['source_topic']
        last = 10. if any(finger in source for finger in stale_fingers) else 10.18
        capture.receipts[source] = (last, 100)
    capture.active = True
    capture.started = 1
    yield capture, required, clock


def drain_streams(capture, required, clock, *, omitted_fingers=()):
    # Real DDS messages are delivered in subscription order. The previous loop
    # would check health after the first callback and reject the remaining four
    # still-ready fingers, as episode156 did after a ~188ms scheduling pause.
    pending = deque((ch, SimpleNamespace(payload=ch['topic'])) for ch in required
                    if not any(finger in ch['source_topic'] for finger in omitted_fingers))
    expected = list(pending)
    progress = [0]
    def spin_once(timeout):
        if pending:
            ch, message = pending.popleft()
            clock.now += .0001
            capture.accept(ch, message, 1_000_000_000+progress[0])
            progress[0] += 1
    result = receive_batch(spin_once, lambda: progress[0], capture.finished.is_set, clock=lambda: clock.now)
    return result, expected


def test_episode156_backlog_is_drained_before_all_finger_health_is_checked(tactile_capture):
    capture, required, clock = tactile_capture
    before = capture.health()
    assert len(before['stale']) == 16 and not before['ready']
    result, expected = drain_streams(capture, required, clock)
    assert result['drained'] and result['callbacks'] == 40
    assert capture.health()['ready'] and not capture.error
    # Every required callback is queued once, preserving the original payload,
    # and sparse contact_point streams are still not required.
    actual = [capture.queue.get_nowait() for _ in range(40)]
    assert [row[0]['topic'] for row in actual] == [ch['topic'] for ch, _ in expected]
    assert all(row[1] is message for row, (_, message) in zip(actual, expected))
    assert sum(capture.accepted_counts.values()) == 40
    assert not capture.finished.is_set()


@pytest.mark.parametrize('finger', ['index', 'middle', 'ring', 'pinky'])
def test_real_tactile_disconnection_still_fails_after_draining(tactile_capture, finger):
    capture, required, clock = tactile_capture
    side = 'left' if finger in ('index', 'middle') else 'right'
    omitted = f'/{side}/tactile/{finger}/'
    result, _ = drain_streams(capture, required, clock, omitted_fingers=(omitted,))
    assert result['drained']
    health = capture.health()
    assert not health['ready'] and len(health['stale']) == 4
    assert all(omitted in topic for topic in health['stale'])
    capture.fail('MCAP enabled channel disconnected/stale: '+json.dumps(health))
    assert capture.finished.is_set() and not capture.active
    assert 'disconnected/stale' in capture.error


def test_tactile_200ms_threshold_has_not_been_relaxed(tactile_capture):
    capture, required, clock = tactile_capture
    for ch in required:
        capture.receipts[ch['source_topic']] = (clock.now-.199, 10)
    assert capture.health()['ready']
    clock.now += .002
    assert not capture.health()['ready']


def test_continuously_busy_topic_cannot_starve_health_checks_or_stop_requests():
    count = [0]
    result = receive_batch(lambda timeout: count.__setitem__(0, count[0]+1), lambda: count[0],
                           lambda: False, clock=lambda: 0., max_callbacks=16)
    assert result['callbacks'] == 16 and not result['drained']


def test_drain_time_is_bounded_even_when_callbacks_are_slow():
    count, clock = [0], [0.]
    def spin(timeout):
        count[0] += 1
        clock[0] += .04
    result = receive_batch(spin, lambda: count[0], lambda: False,
                           clock=lambda: clock[0], drain_budget_s=.05)
    assert result['callbacks'] == 3 and not result['drained']


def test_stop_during_batch_does_not_run_additional_callbacks():
    count = [0]
    result = receive_batch(lambda timeout: count.__setitem__(0, count[0]+1), lambda: count[0],
                           lambda: count[0] > 0, clock=lambda: 0.)
    assert result['callbacks'] == 1


def test_idle_executor_finishes_batch_without_busy_waiting():
    timeouts = []
    result = receive_batch(timeouts.append, lambda: 0, lambda: False, clock=lambda: 0.)
    assert timeouts == [.05, 0.] and result['drained'] and result['callbacks'] == 0


def controller_for_run(tmp_path):
    controller = object.__new__(DeploymentController)
    controller.directory = controller.execution_directory = tmp_path
    controller.dagger_endpoint = tmp_path/'dagger.sock'
    controller.dagger_endpoint.touch()
    controller.dagger_run_id = 'test-run'
    controller.dagger_last = dict(run_id='test-run', mode='HUMAN_LEFT')
    controller.state = dict(running=True)
    controller.operation = 'execute'
    controller.agent = SimpleNamespace(set_mode=lambda _: None)
    return controller


@pytest.mark.parametrize('compact', [False, True])
def test_recording_failure_explains_control_connection_reset(tmp_path, monkeypatch, compact):
    from deploy.fr3_sharpa_runtime import dagger_io
    controller = controller_for_run(tmp_path)
    reason = 'MCAP enabled channel disconnected/stale: /sharpa/left/tactile/index/raw'
    report = dict(status='FAILED', error=reason)
    if compact:
        (tmp_path/'mcap').mkdir()
        (tmp_path/'mcap/episode.json').write_text(json.dumps({'run_summary': {'recording.json': report}}))
    else:
        (tmp_path/'recording.json').write_text(json.dumps(report))
    def reset(*args, **kwargs):
        raise ConnectionResetError(104, 'Connection reset by peer')
    monkeypatch.setattr(dagger_io, 'rpc', reset)
    status = controller.dagger_status()
    assert reason in status['communication_error'] and '104' not in status['communication_error']
    with pytest.raises(RuntimeError, match='录制器已失败.*index/raw'):
        controller.dagger_command(dict(run_id='test-run', command='hold_left',
                                       request_id='hold', expected_generation=1))


def test_command_validation_error_is_not_replaced_by_transport_diagnostic(tmp_path, monkeypatch):
    from deploy.fr3_sharpa_runtime import dagger_io
    controller = controller_for_run(tmp_path)
    def rejected(*args, **kwargs):
        raise RuntimeError('Control generation changed; refresh status')
    monkeypatch.setattr(dagger_io, 'rpc', rejected)
    with pytest.raises(RuntimeError, match='Control generation changed'):
        controller.dagger_command(dict(run_id='test-run', command='follow_left',
                                       request_id='follow', expected_generation=1))


def test_unrelated_transport_error_keeps_its_original_cause(tmp_path):
    controller = controller_for_run(tmp_path)
    assert controller.dagger_connection_error(ConnectionResetError(104, 'reset')) == '[Errno 104] reset'
    (tmp_path/'recording.json').write_text('invalid json')
    assert controller.dagger_connection_error(TimeoutError('status timeout')) == 'status timeout'
