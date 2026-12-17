"""Hardware-free regressions for the common RTC owner and stage coordinator."""
from types import SimpleNamespace

import numpy as np
import pytest

from deploy.fr3_sharpa_runtime.stage_handoff import (
    DT, HandoffObservationExpired, HandoffTrajectoryRejected, StageTimeline,
)
from deploy.fr3_sharpa_runtime.task_control import TaskControl
from deploy.fr3_sharpa_runtime.task_rtc import SDKTaskBackend
from deploy.fr3_sharpa_runtime.task_stages import IN_HAND_PROFILE


def timeline(phase):
    actions = np.zeros((50, 58), dtype=np.float32)
    actions[:, 0] = np.arange(50) * .001
    return StageTimeline(actions, 10 - phase * DT, 1, task_epoch=0)


def arm(plan, boundary, now, **kwargs):
    return plan.prepare_handoff(
        plan.actions[::-1], dict(boundary, captured_monotonic_s=now - .06),
        now, now + DT, plan.sample(now), 1., lambda window: None, **kwargs,
    )


@pytest.mark.parametrize("phase", [5, 15, 30, 45, 48.5, 49.9])
def test_immediate_switch_and_resume(phase):
    plan = timeline(phase)
    plan.pending = {"stale": True}
    boundary = plan.begin_switch(1, "adjust", 10.)
    assert plan.pending is None
    assert "finish_chunk_at" not in boundary
    with pytest.raises(ValueError, match="prefix"):
        plan.snapshot()
    with pytest.raises(ValueError, match="Old RTC"):
        plan.install()
    positions = [plan.sample(10 + i * DT)[0] for i in range(10)]
    assert np.all(np.diff(positions) >= 0)
    assert positions[-1] == pytest.approx(min(49, phase + 3) * .001)
    assert positions[6] == positions[-1]
    result = arm(plan, boundary, 10.08)
    np.testing.assert_allclose(plan.sample(10.09), plan.source.sample(10.09))
    end = result["bridge_end"]
    assert plan.status(end)["applied_token"] is None
    plan.sample(end)
    assert plan.status(end)["applied_token"] == boundary["token"]
    assert plan.switch is None
    assert plan.phase(end) == pytest.approx((end - 10.02) / DT)
    assert plan.snapshot(end, delay_steps=5, schedule="exp", weight=5)["previous_actions"].size


def test_superseding_mid_blend_after_old_chunk_end():
    plan = timeline(49.5)
    first = plan.begin_switch(1, "adjust", 10.)
    arm(plan, first, 10.08)
    previous = plan.sample(10.18)
    second = plan.begin_switch(2, "return", 10.18)
    np.testing.assert_allclose(previous, plan.sample(10.18))
    assert plan.status(10.3)["phase"] < 50
    assert second["deadline"] == first["deadline"]
    with pytest.raises(ValueError, match="Stale"):
        arm(plan, first, 10.26)
    result = arm(plan, second, 10.26)
    plan.sample(result["bridge_end"])
    assert plan.applied_token == second["token"]


def test_expiry_and_limiter_fail_closed():
    plan = timeline(45)
    with pytest.raises(TimeoutError, match="exhausted"):
        plan.status(10.2)
    boundary = plan.begin_switch(1, "adjust", 10.)
    with pytest.raises(HandoffObservationExpired, match="predates"):
        arm(plan, boundary, 10.04)
    with pytest.raises(HandoffObservationExpired):
        plan.prepare_handoff(plan.actions, dict(boundary, captured_monotonic_s=10.),
                             10.25, 10.26, plan.sample(10.25), 1., lambda window: None)
    with pytest.raises(HandoffTrajectoryRejected, match="endpoint"):
        arm(plan, boundary, 10.3, limit_step=lambda last, target: last)
    assert plan.bridge is None
    with pytest.raises(TimeoutError, match="deadline"):
        plan.sample(boundary["deadline"])


def test_deployment_switch_request_has_no_wait_flag():
    worker = SimpleNamespace(request=lambda req, timeout: {"boundary": req})
    backend = SDKTaskBackend(worker, SimpleNamespace(task_mode=IN_HAND_PROFILE))
    assert backend.begin_switch(1, "adjust") == dict(operation="stream_switch", task_epoch=1, request_id="adjust")


@pytest.mark.parametrize("dagger", [False, True])
def test_same_stage_keeps_rtc_and_takeover_only_records_selection(dagger):
    task = TaskControl(initial_stage="pickup", profile=IN_HAND_PROFILE)
    task.dagger_mode = dagger
    task.ready()
    task.command("start", "start", expected_version=0)
    ticket = task.ticket()
    task.activate(ticket, "first")
    task.command("stage", "same", target="pickup", expected_version=0)
    assert task.valid(ticket)
    task.dagger_suspended = dagger
    task.command("stage", "new", target="adjust_in_hand", expected_version=0)
    assert not task.valid(ticket)
    assert task.data["execution_state"] == ("RUNNING" if dagger else "SWITCH_REQUESTED")
    if dagger:
        assert task.data["manual_selected_stage"] == "adjust_in_hand"
