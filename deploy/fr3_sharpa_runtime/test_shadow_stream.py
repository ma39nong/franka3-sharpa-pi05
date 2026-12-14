"""Exercise the production coordinator with simulated observations, IPC and owner."""

import json
from threading import Event
import time
from types import SimpleNamespace

import numpy as np
import pytest

from . import candidate_client
from . import dagger_execution
from . import run
from . import startup_gate
from .shadow_archive import ShadowArchive


@pytest.mark.parametrize("mode", ["rtc", "serial"])
def test_continuous_takeover_during_frozen_playback(tmp_path, monkeypatch, mode):
    # No subprocess, SDK, ROS, camera or WebSocket is started.
    for key in ("SHARPA_RECORD_SOCKET", "SHARPA_DAGGER_SOCKET", "SHARPA_DAGGER_RUN_ID"):
        monkeypatch.setenv(key, "fake")
    monkeypatch.setenv("SHARPA_DAGGER_DIRECTORY", str(tmp_path))
    monkeypatch.setenv("SHARPA_COMPACT_RECORDS", "1")
    (tmp_path / "setup.bash").touch()
    config = tmp_path / "config/modes/gello.yaml"
    config.parent.mkdir(parents=True)
    config.touch()
    monkeypatch.setattr(run, "GELLO_REPO", tmp_path)
    monkeypatch.setattr(run, "_start_observation_worker", lambda *_: None)
    monkeypatch.setattr(run, "_observation_worker", None)
    monkeypatch.setattr(startup_gate, "wait_for_cameras", lambda: None)
    monkeypatch.setattr(dagger_execution, "require_capabilities", lambda *_: None)
    inputs = SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(dagger_execution, "subprocess", SimpleNamespace(STDOUT=-2, Popen=lambda *a, **kw: inputs))

    observations, contexts, installed = [], [], []
    sixth, release = Event(), Event()
    authority = {"mode": "HUMAN_LEFT", "generation": 3, "intervention_id": 8}
    normal_context = {"prefix_attention_horizon": 25, "token": "real-rtc"}
    deadline = time.monotonic() + 4

    def observe(overlay, prompt, **kwargs):
        n = len(observations) + 1
        observations.append(n)
        return {
            "observation/state": np.full(58, n),
            "_captured_monotonic_ns": time.monotonic_ns(),
            "_topic_stamp_ns": {"cam0": n},
        }

    def infer(obs, rtc_context, response_timeout):
        n = int(obs["observation/state"][0])
        contexts.append(rtc_context)
        if n == 6:
            sixth.set()
            assert release.wait(2)
        return {}, np.full((50, 58), n, dtype=np.float32), None

    monkeypatch.setattr(run, "live_observation", observe)
    runtime = SimpleNamespace(infer_chunk=infer, inspect_metadata=lambda **kw: {}, last_receipt=None)
    monkeypatch.setattr(dagger_execution, "SharpaRuntime", lambda *a, **kw: runtime)

    class FinishedError(Exception):
        pass

    def owner(request, timeout):
        assert time.monotonic() < deadline, "coordinator stalled"
        op = request["operation"]
        if op == "dagger_candidate_seed":
            return {"seed": {}}
        if op == "dagger_status":
            return {"dagger": authority, "consumed_since_install": 15, "policy_done": True}
        if op == "dagger_start":
            return {"candidate_config": {}, "dagger": authority}
        if op == "dagger_snapshot":
            return {"context": normal_context}
        if op == "dagger_install":
            assert authority["mode"] == "POLICY"
            raise FinishedError
        assert op in ("ready", "dagger_request_policy")
        return None

    def candidate_request(op, **kwargs):
        if op == "predict":
            # Even with NO virtual playback advances, six observations must be acquired.
            if not sixth.is_set():
                return {"ticket": None}
            return {"ticket": {"epoch": 4, "context": None}}
        if op == "install":
            installed.append(kwargs["state"][0])
            authority.update(mode="RESUMING", resume_token="resume")
            return {"installed": False, "reason": "test rejection"}
        if op == "resume_snapshot":
            # Stop the stream before releasing its last pending result.
            release.set()
            return {"snapshot": {"stage": None, "prompt": "lift"}}
        assert op in ("enter", "leave", "status")
        return {}

    def request(req, timeout):
        if req["operation"] == "dagger_resume_candidate":
            authority.update(mode="POLICY", generation=4, intervention_id=None)
            return {"skipped": 0}
        return owner(req, timeout)

    def status(*args, **kwargs):
        assert time.monotonic() < deadline
        return authority.copy()

    monkeypatch.setattr(dagger_execution, "dagger_rpc", status)
    candidate = SimpleNamespace(
        key=None,
        epoch=4,
        worker=object(),
        retry_at=0,
        request=candidate_request,
        close=lambda: None,
        interrupt=lambda: None,
    )
    monkeypatch.setattr(candidate_client, "CandidateClient", lambda *a: candidate)
    monkeypatch.setattr(
        dagger_execution,
        "MotionWorker",
        lambda *a, **kw: SimpleNamespace(request=request, close=lambda: setattr(inputs, "poll", lambda: 0)),
    )
    args = SimpleNamespace(
        sharpa_backend="sdk_direct",
        task_mode="none",
        execution_trace_dir=tmp_path,
        ros_overlay=tmp_path,
        policy_url="fake",
        initialization="current",
        prompt="lift",
        broker_mode=mode,
        rtc_initial_delay_steps=5,
        rtc_delay_buffer_size=10,
        rtc_prefix_attention_schedule="exp",
        rtc_max_guidance_weight=5.0,
        execute_steps=15,
        execute_speed_scale=1.0,
        prepare_speed_rad_s=0.3,
        prediction_clip_rad=0.05,
        num_chunks=0,
    )
    with pytest.raises(FinishedError):
        dagger_execution.execute_dagger(args)
    assert installed == [5]
    assert observations == list(range(1, 8))
    assert contexts == [None] * 6 + [normal_context if mode == "rtc" else None]
    rows = [json.loads(line) for line in (tmp_path / ShadowArchive.filename).read_text().splitlines()]
    assert len(rows) == len({row["query_id"] for row in rows}) == 6
    for n, row in enumerate(rows, 1):
        assert row["query"]["topic_stamp_ns"]["cam0"] == n
        assert row["observation_state"] == [n] * 58
        assert row["intervention_id"] == 8
        np.testing.assert_array_equal(row["actions"], np.full((50, 58), n))


def test_stage_switch_and_blocked_disk_never_gate_inference(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    from .shadow_stream import ShadowStream

    writing, unblock, old_inflight, finish_old, final, finish_new = [Event() for _ in range(6)]
    original = Path.open

    def blocked_open(path, *args, **kwargs):
        if path.name == ShadowArchive.filename:
            writing.set()
            assert unblock.wait(5)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", blocked_open)
    seen = []

    def infer(ticket, generation, context, shadow):
        assert context is None
        assert shadow
        n = len(seen)
        seen.append(ticket["stage_id"])
        if n == 1:
            old_inflight.set()
            assert finish_old.wait(3)
        if n == 65:
            final.set()
            assert finish_new.wait(3)
        return {
            "query": {"query_id": str(n)},
            "captured": n,
            "completed_monotonic_ns": n + 1,
            "observation_state": [n] * 58,
            "result": ({}, np.full((50, 58), n, dtype=np.float32), None),
        }

    archive = ShadowArchive(tmp_path, "run")
    pool = ThreadPoolExecutor(max_workers=1)
    streams = []
    try:

        def start(stage, epoch):
            key = (2, stage, stage)
            streams.append(ShadowStream(key, 3, epoch, None))
            pool.submit(streams[-1].run, archive, infer, {"stage_id": stage}, "model")
            return streams[-1]

        old = start("pickup", 1)
        assert writing.wait(2)
        assert old_inflight.wait(2)
        assert old.take().result(timeout=1)["query"]["query_id"] == "0"
        pending = old.take()
        old.stop()
        new = start("harvest_1", 2)
        finish_old.set()
        assert pending.result(timeout=1)["query"]["query_id"] == "1"
        assert final.wait(2)
        assert new.take().result(timeout=1)["query"]["query_id"] == "64"
        assert not unblock.is_set()
    finally:
        for stream in streams:
            stream.stop()
        finish_old.set()
        finish_new.set()
        unblock.set()
        pool.shutdown()
        archive.close()

    rows = [json.loads(line) for line in archive.path.read_text().splitlines()]
    assert seen == ["pickup"] * 2 + ["harvest_1"] * 64
    assert [row["stage"] for row in rows] == seen
    assert [row["query_id"] for row in rows] == list(map(str, range(66)))
    for n, row in enumerate(rows):
        np.testing.assert_array_equal(row["actions"], np.full((50, 58), n))
