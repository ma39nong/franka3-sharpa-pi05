"""Unit tests for shadow inference prefix decoupling, chunk logging, and smooth resume handoff."""
import time
import numpy as np
import pytest

from deploy.fr3_sharpa_runtime.dagger_execution import record_shadow_prediction
from deploy.fr3_sharpa_runtime.policy_candidate import CandidatePlan, CandidateCoverage
from deploy.fr3_sharpa_runtime.resume_handoff import (
    DIRECT_ENTRY_TOLERANCE_RAD,
    ResumeRejected,
    prediction_snapshot,
    prepare_resume,
)
from deploy.fr3_sharpa_runtime.rtc_stream import RTCTimeline
from deploy.fr3_sharpa_runtime.stage_handoff import BRIDGE_STEPS


def _make_frames(actions, start, *, execute_steps, speed_scale, approach_speed_rad_s):
    actions = np.asarray(actions, dtype=np.float32)[:execute_steps]
    diff = float(np.max(np.abs(actions[0] - np.asarray(start, dtype=np.float32))))
    bridge = 0 if diff < 1e-4 else 4
    if bridge:
        alpha = np.linspace(0.0, 1.0, bridge, endpoint=False, dtype=np.float32)[:, None]
        ramp = (1 - alpha) * np.asarray(start, dtype=np.float32) + alpha * actions[0]
        return np.concatenate([ramp, actions], axis=0), bridge
    return actions.copy(), 0


def _plan(mode='rtc', **extra):
    config = dict(
        mode=mode,
        execute_steps=15,
        speed_scale=1.0,
        approach_speed_rad_s=0.3,
        prediction_clip_rad=0.25,
        model_version='test-model',
        **extra,
    )
    return CandidatePlan(
        config,
        prepare=lambda actions: np.asarray(actions, dtype=np.float32),
        command=lambda previous, target: np.asarray(target, dtype=np.float32),
        frames=_make_frames,
    )


def _authority():
    return dict(run_id='run-1', intervention_id=7, stage='harvest_1', prompt='Left hand picks tomatoes')


def _query(qid, now_s):
    return dict(
        query_id=qid,
        captured_monotonic_ns=int(now_s * 1e9),
        topic_stamp_ns={},
        inference_started_monotonic_ns=int(now_s * 1e9),
        inference_completed_monotonic_ns=int((now_s + 0.05) * 1e9),
    )


def test_rtc_shadow_drops_stale_virtual_prefix_by_default_and_paces_requests():
    now = 100.0
    plan = _plan('rtc')
    stale = np.full((50, 58), 0.5, dtype=np.float32)
    seed_curve = dict(kind='rtc', actions=stale.tolist(), installed_at=now - 0.6, node_hz=30.0, skipped=0, task_epoch=1)
    plan.enter(_authority(), dict(last=np.zeros(58, dtype=np.float32), curve=seed_curve, query=_query('q0', now - 0.6)), now)

    # Past execute_steps (0.6s * 30 = 18 >= 15), so shadow requests a new prediction,
    # but MUST NOT pass stale virtual RTC previous_actions by default.
    settings = dict(delay_steps=4, schedule='exp', weight=5.0, hard_prefix=False)
    ticket = plan.request(now, settings, priority=False)
    assert ticket is not None
    assert ticket['context'] is None
    assert ticket['anchor_monotonic_s'] is None

    # Install clean observation-grounded prediction at human's new real state.
    human_state = np.full(58, -0.2, dtype=np.float32)
    fresh_actions = np.full((50, 58), -0.15, dtype=np.float32)
    assert plan.install(fresh_actions, None, human_state, _query('q1', now), ticket['epoch'], now)

    # While still within execute_steps during bridge/playback, non-priority requests are paced.
    assert plan.request(now + 0.1, settings, priority=False) is None
    # Once execute_steps (0.5s) elapses, next clean request fires with context=None.
    ticket2 = plan.request(now + 0.55, settings, priority=False)
    assert ticket2 is not None
    assert ticket2['context'] is None


def test_rtc_shadow_can_opt_in_to_legacy_virtual_prefix():
    now = 100.0
    plan = _plan('rtc', shadow_use_rtc_prefix=True)
    stale = np.full((50, 58), 0.5, dtype=np.float32)
    seed_curve = dict(kind='rtc', actions=stale.tolist(), installed_at=now - 0.6, node_hz=30.0, skipped=0, task_epoch=1)
    plan.enter(_authority(), dict(last=np.zeros(58, dtype=np.float32), curve=seed_curve, query=_query('q0', now - 0.6)), now)

    settings = dict(delay_steps=4, schedule='exp', weight=5.0, hard_prefix=False)
    ticket = plan.request(now, settings, priority=False)
    assert ticket is not None
    assert ticket['context'] is not None
    assert 'previous_actions' in ticket['context']


def test_shadow_tick_records_full_50_step_chunk_only_on_new_prediction():
    now = 200.0
    plan = _plan('rtc')
    plan.enter(_authority(), dict(last=np.zeros(58, dtype=np.float32), query=_query('q0', now - 0.2)), now)

    state = np.linspace(-0.1, 0.1, 58, dtype=np.float32)
    actions = np.tile(state, (50, 1)) + np.arange(50, dtype=np.float32)[:, None] * 0.001
    assert plan.install(actions, None, state, _query('q1', now), plan.epoch, now)

    first = plan.tick(now, int(now * 1e9))
    second = plan.tick(now + 1 / 30, int((now + 1 / 30) * 1e9))

    assert first['is_new_prediction'] is True
    assert first['actions_chunk'] is not None
    assert np.asarray(first['actions_chunk']).shape == (50, 58)
    assert np.allclose(first['actions_chunk'], actions)
    assert np.allclose(first['observation_state'], state)

    assert second['is_new_prediction'] is False
    assert second['actions_chunk'] is None
    assert second['observation_state'] is None

    # CandidateCoverage contract stays completely valid.
    cov = CandidateCoverage()
    cov.add(first)
    cov.add(second)
    report = cov.report(final=True)
    assert report['valid_samples'] == 2
    assert report['coverage'] == 'COMPLETE'


def test_prepare_resume_prefers_quintic_blend_when_pose_diff_exceeds_tolerance():
    now = time.monotonic()
    authority = _authority()
    config = dict(mode='rtc', speed_scale=1.0, execute_steps=15, model_version='test-model')
    expected = dict(
        run_id=authority['run_id'],
        control_intervention_id=authority['intervention_id'],
        stage=authority['stage'],
        prompt=authority['prompt'],
        model_version='test-model',
        mode='rtc',
        speed_scale=1.0,
        execute_steps=15,
    )

    previous = np.zeros(58, dtype=np.float32)
    # 0.02 rad > DIRECT_ENTRY_TOLERANCE_RAD (0.005), even though a 1-step jump would pass 0.0267 rad/tick.
    actions = np.full((50, 58), 0.02, dtype=np.float32)
    snap = prediction_snapshot(actions, _query('q-blend', now - 0.05), authority, config, anchor=now, epoch=1)

    entry = prepare_resume(
        snap,
        expected,
        previous,
        now,
        prepare=lambda a: (np.asarray(a, dtype=np.float32), {}),
        validate=lambda w: None,
        step=lambda a, b: None,
    )
    assert entry['bridge_steps'] == BRIDGE_STEPS
    assert entry['metrics']['entry_max_diff_rad'] == pytest.approx(0.02, abs=1e-5)
    assert entry['metrics']['entry_arm_max_diff_rad'] == pytest.approx(0.02, abs=1e-5)
    assert entry['metrics']['entry_hand_max_diff_rad'] == pytest.approx(0.02, abs=1e-5)
    # Verify smooth start (zero jump at t=now).
    assert np.allclose(entry['timeline'].sample(now), previous)
    assert np.allclose(entry['timeline'].sample(now + BRIDGE_STEPS / 30), actions[BRIDGE_STEPS], atol=1e-5)


def test_prepare_resume_allows_direct_entry_when_pose_is_already_aligned():
    now = time.monotonic()
    authority = _authority()
    config = dict(mode='rtc', speed_scale=1.0, execute_steps=15, model_version='test-model')
    expected = dict(
        run_id=authority['run_id'],
        control_intervention_id=authority['intervention_id'],
        stage=authority['stage'],
        prompt=authority['prompt'],
        model_version='test-model',
        mode='rtc',
        speed_scale=1.0,
        execute_steps=15,
    )

    previous = np.zeros(58, dtype=np.float32)
    actions = np.full((50, 58), DIRECT_ENTRY_TOLERANCE_RAD * 0.5, dtype=np.float32)
    snap = prediction_snapshot(actions, _query('q-direct', now - 0.05), authority, config, anchor=now, epoch=1)

    entry = prepare_resume(
        snap,
        expected,
        previous,
        now,
        prepare=lambda a: (np.asarray(a, dtype=np.float32), {}),
        validate=lambda w: None,
        step=lambda a, b: None,
    )
    assert entry['bridge_steps'] == 0


def test_prepare_resume_rejects_expired_curve_with_resume_rejected():
    now = time.monotonic()
    authority = _authority()
    config = dict(mode='rtc', speed_scale=1.0, execute_steps=15, model_version='test-model')
    expected = dict(
        run_id=authority['run_id'],
        control_intervention_id=authority['intervention_id'],
        stage=authority['stage'],
        prompt=authority['prompt'],
        model_version='test-model',
        mode='rtc',
        speed_scale=1.0,
        execute_steps=15,
    )
    actions = np.zeros((50, 58), dtype=np.float32)
    snap = prediction_snapshot(actions, _query('q-exp', now - 0.05), authority, config, anchor=now - 5.0, epoch=1)
    snap['source'] = dict(kind='rtc', actions=actions.tolist(), installed_at=now - 5.0, node_hz=30.0, skipped=0, task_epoch=1)

    with pytest.raises(ResumeRejected):
        prepare_resume(
            snap,
            expected,
            np.zeros(58, dtype=np.float32),
            now,
            prepare=lambda a: (np.asarray(a, dtype=np.float32), {}),
            validate=lambda w: None,
            step=lambda a, b: None,
        )


def _dummy_prediction(qid='q-shadow-1'):
    actions = np.full((50, 58), 0.12, dtype=np.float32)
    state = np.full(58, 0.05, dtype=np.float32).tolist()
    return dict(
        result=({}, actions, None),
        receipt=None,
        captured=123456789,
        completed_monotonic_ns=123999999,
        observation_state=state,
        query=dict(query_id=qid, captured_monotonic_ns=123456789, topic_stamp_ns={}),
    )


def test_record_shadow_prediction_splits_completed_and_installed_in_order():
    events = []

    class FakeCandidate:
        def request(self, op, **kwargs):
            assert op == 'install'
            # Completed event must already be logged before install runs.
            assert [e['event'] for e in events] == ['shadow_prediction_completed']
            return dict(status='PASS', epoch=2, installed=True)

    record_shadow_prediction(
        lambda **ev: events.append(ev),
        FakeCandidate(),
        generation=4,
        intervention_id=7,
        stage='harvest_1',
        prompt='Left hand picks tomatoes',
        prediction=_dummy_prediction('q-ok'),
        epoch=2,
    )
    assert [e['event'] for e in events] == ['shadow_prediction_completed', 'shadow_prediction_installed']
    assert events[0]['query_id'] == events[1]['query_id'] == 'q-ok'
    assert np.asarray(events[0]['actions']).shape == (50, 58)
    assert len(events[0]['observation_state']) == 58
    assert 'installed_monotonic_ns' in events[1]
    assert 'actions' not in events[1]


@pytest.mark.parametrize(
    'response,expected_reason',
    [
        (dict(status='PASS', epoch=2, installed=False, reason='joint limit exceeded'), 'joint limit exceeded'),
        (dict(status='PASS', epoch=2, installed=False, reason='candidate inactive or epoch mismatch'), 'candidate inactive or epoch mismatch'),
        (None, 'candidate worker IPC failed or timed out'),
    ],
)
def test_record_shadow_prediction_logs_install_failed_without_false_installed(response, expected_reason):
    events = []

    class FakeCandidate:
        def request(self, op, **kwargs):
            assert op == 'install'
            return response

    record_shadow_prediction(
        lambda **ev: events.append(ev),
        FakeCandidate(),
        generation=4,
        intervention_id=7,
        stage='harvest_1',
        prompt='Left hand picks tomatoes',
        prediction=_dummy_prediction('q-fail'),
        epoch=2,
    )
    assert [e['event'] for e in events] == ['shadow_prediction_completed', 'shadow_prediction_install_failed']
    assert events[0]['query_id'] == events[1]['query_id'] == 'q-fail'
    assert np.asarray(events[0]['actions']).shape == (50, 58)
    assert events[1]['reason'] == expected_reason

