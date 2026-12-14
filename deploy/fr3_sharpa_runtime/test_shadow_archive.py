"""No ROS or SDK. Exercise the real asynchronous archive and run teardown."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from deploy.fr3_sharpa_control import quality
from deploy.fr3_sharpa_control.recording import COMPACT_HEADER

from . import dagger_execution
from .shadow_archive import ShadowArchive


def prediction(qid):
    actions = np.arange(2900, dtype=np.float32).reshape(50, 58) / 2911
    return {
        "result": ({}, actions, None),
        "receipt": None,
        "captured": 100,
        "completed_monotonic_ns": 200,
        "observation_state": list(range(58)),
        "query": {"query_id": qid, "topic_stamp_ns": {"cam0": 99}},
    }


def submit(pool, archive, infer):
    return pool.submit(
        archive.predict, infer, {"stage_id": "pickup", "prompt": "lift"}, 4, None, (7, "pickup", "lift"), 2, "model-1"
    )


@pytest.mark.parametrize("fmt", ["rosbag", "mcap"])
@pytest.mark.parametrize("compact", ["0", "1"])
def test_session_drains_inflight_after_stage_change_and_exit(tmp_path, monkeypatch, fmt, compact):
    episode = tmp_path / "pending" / "episode1"
    if compact:
        (tmp_path / "run.log").write_text(COMPACT_HEADER + "\n")
    (tmp_path / quality.FILE).write_text(
        json.dumps({"archive": {"layout": "bag-episode-v1"}, "recording_format": fmt, "review_ready": False})
    )
    (tmp_path / fmt).symlink_to(episode, target_is_directory=True)
    for key, value in {
        "SHARPA_DAGGER_DIRECTORY": str(tmp_path),
        "SHARPA_RECORD_FORMAT": fmt,
        "SHARPA_DAGGER_RUN_ID": "run-1",
        "SHARPA_COMPACT_RECORDS": compact,
        "SHARPA_RECORD_SOCKET": "fake",
        "SHARPA_DAGGER_SOCKET": "fake",
    }.items():
        monkeypatch.setenv(key, value)
    started, release = Event(), Event()

    def late(ticket, generation, context, shadow):
        assert shadow
        assert ticket["stage_id"] == "pickup"
        started.set()
        assert release.wait(3)
        return prediction("last")

    def session(args, pool, archive):
        # Neither result is passed to candidate installation or read by the coordinator.
        submit(pool, archive, lambda *a, **kw: prediction("old-stage"))
        submit(pool, archive, late)
        assert started.wait(3)
        release.set()
        return "done"

    monkeypatch.setattr(dagger_execution, "_execute_dagger", session)
    assert dagger_execution.execute_dagger(SimpleNamespace(sharpa_backend="sdk_direct")) == "done"
    # The run writes before MCAP renames its temporary directory into place.
    episode.mkdir(parents=True)
    (episode / "episode.json").write_text("{}")
    if fmt == "mcap":
        (episode / "manifest.json").write_text('{"status":"complete"}')
    quality.finish(tmp_path, outcome="FINISHED", reason="test", returncode=0, recorder_closed=True)
    assert (episode / ShadowArchive.filename).read_bytes() == (tmp_path / ShadowArchive.filename).read_bytes()
    if fmt == "mcap":
        manifest = json.loads((episode / "manifest.json").read_text())
        assert ShadowArchive.filename in {row["path"] for row in manifest["files"]}
    rows = [json.loads(line) for line in (episode / ShadowArchive.filename).read_text().splitlines()]
    assert [r["query_id"] for r in rows] == ["old-stage", "last"]
    for row in rows:
        assert (row["stage"], row["prompt"], row["intervention_id"], row["generation"]) == ("pickup", "lift", 7, 4)
        assert row["query"]["topic_stamp_ns"]["cam0"] == 99
        assert row["observation_state"] == list(range(58))
        np.testing.assert_array_equal(row["actions"], prediction("expected")["result"][1])


@pytest.mark.parametrize("response", [None, {"installed": False, "reason": "epoch"}, {"installed": True}])
def test_slow_disk_does_not_block_prediction_or_install(tmp_path, monkeypatch, response):
    entered, release = Event(), Event()
    original = Path.open

    def slow_open(path, *args, **kwargs):
        if path.name == ShadowArchive.filename:
            entered.set()
            assert release.wait(5)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", slow_open)
    archive = ShadowArchive(tmp_path, "run-1")
    events = []
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = submit(pool, archive, lambda *a, **kw: prediction("first")).result(timeout=2)
            assert entered.wait(2)
            dagger_execution.record_shadow_prediction(
                lambda **event: events.append(event),
                SimpleNamespace(request=lambda *args, **kw: response),
                generation=4,
                intervention_id=7,
                stage="pickup",
                prompt="lift",
                prediction=result,
                epoch=2,
            )
            result["result"][1][:] = 0
            result["observation_state"][1] = -1
            result["query"]["topic_stamp_ns"]["cam0"] = -1
            submit(pool, archive, lambda *a, **kw: prediction("second")).result(timeout=2)
    finally:
        release.set()
        archive.close()
    assert events[-1]["event"] == (
        "shadow_prediction_installed" if response and response["installed"] else "shadow_prediction_install_failed"
    )
    rows = [json.loads(line) for line in archive.path.read_text().splitlines()]
    assert [r["query_id"] for r in rows] == ["first", "second"]
    assert rows[0]["observation_state"][1] == 1
    assert rows[0]["query"]["topic_stamp_ns"]["cam0"] == 99
    np.testing.assert_array_equal(rows[0]["actions"], prediction("expected")["result"][1])


def test_archive_error_does_not_fail_inference(tmp_path, capsys):
    archive = ShadowArchive(tmp_path, "run-1")
    archive.path.write_text("existing data")
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            value = prediction("disk-error")
            assert submit(pool, archive, lambda *a, **kw: value).result(timeout=2) is value
    finally:
        archive.close()
    assert archive.path.read_text() == "existing data"
    assert "query_id=disk-error" in capsys.readouterr().err
