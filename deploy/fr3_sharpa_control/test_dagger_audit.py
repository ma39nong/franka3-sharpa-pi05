"""Synthetic ROS2 CDR recordings only. No ROS nodes, SDK or hardware."""

import json
import os
import sqlite3
import time

import numpy as np
import pytest

from deploy.fr3_sharpa_runtime.shadow_archive import ShadowArchive

from . import dagger_audit as audit
from .mcap_actions import GROUPS
from .mcap_actions import output_topic
from .recording import write_json


def fixture_run(root, fmt):
    from rosbags.typesys import Stores
    from rosbags.typesys import get_typestore

    from .rosbag_contract import HAND_COMMANDS
    from .rosbag_lifecycle import HAND
    from .rosbag_lifecycle import VALIDATED

    store = get_typestore(Stores.ROS2_HUMBLE)
    types = store.types
    bag = root / fmt
    bag.mkdir()
    write_json(root / "recording.json", dict(status="COMPLETE", intervention_ids=[1, 2]))
    writer = None
    if fmt == "mcap":
        from mcap.writer import Writer

        writer = Writer(str(bag / "data.mcap"))
        writer.start()
    else:
        db = sqlite3.connect(bag / "recording.db3")
        db.executescript(
            "CREATE TABLE topics(id INTEGER PRIMARY KEY,name TEXT); CREATE TABLE messages(id INTEGER PRIMARY KEY,topic_id INTEGER,timestamp INTEGER,data BLOB);"
        )
    channels = {}

    def add(topic, msg):
        if isinstance(msg, dict):
            msg = types["std_msgs/msg/String"](json.dumps(msg))
        kind = msg.__msgtype__
        if topic not in channels:
            if writer:
                schema = writer.register_schema(kind, "ros2msg", store.generate_msgdef(kind, ros_version=2)[0].encode())
                channels[topic] = writer.register_channel(topic, "cdr", schema)
            else:
                channels[topic] = db.execute("INSERT INTO topics(name) VALUES (?)", (topic,)).lastrowid
        data = bytes(store.serialize_cdr(msg, kind))
        if writer:
            writer.add_message(channels[topic], stamp, data, stamp)
        else:
            db.execute("INSERT INTO messages(topic_id,timestamp,data) VALUES(?,?,?)", (channels[topic], stamp, data))

    archive = ShadowArchive(root, "run")
    for i in (1, 2):
        for step in range(11):
            stamp = i * 10**10 + step * 20_000_000
            mono = stamp - 1000000000
            if step in (0, 10):
                add(
                    audit.EVENTS if writer else "/dagger/events",
                    dict(
                        event="human_end" if step else "human_start",
                        intervention_id=i,
                        source_timestamp_ns=stamp,
                        monotonic_ns=mono,
                    ),
                )
            if step == 10:
                continue
            header = types["std_msgs/msg/Header"](types["builtin_interfaces/msg/Time"](*divmod(stamp, 10**9)), "")

            def joint(names, header=header):
                return types["sensor_msgs/msg/JointState"](
                    header, list(names), np.zeros(len(names)), np.zeros(0), np.zeros(0)
                )

            if writer:
                layout = types["std_msgs/msg/MultiArrayLayout"]([], 0)
                add(audit.OWNER, types["std_msgs/msg/UInt8MultiArray"](layout, np.array([2] * 4, dtype=np.uint8)))
                for g, (_, names) in GROUPS.items():
                    add(output_topic(g), joint(names))
            else:
                add(audit.FRAME, dict(action_owner=["human"] * 4, action=[0] * 58, source_timestamp_ns=stamp))
                add(VALIDATED, joint([f"{side}_fr3v2_joint{k}" for side in ("left", "right") for k in range(1, 8)]))
                for topic in HAND_COMMANDS.values():
                    add(topic, joint(HAND))
            add(
                audit.CANDIDATE,
                dict(
                    schema="sharpa.policy_candidate.v1",
                    control_intervention_id=i,
                    stamp_ns=stamp,
                    valid=True,
                    executed=False,
                    candidate=[0] * 58,
                    trajectory_phase="rtc",
                ),
            )
            if step in (2, 6):
                prediction = dict(
                    result=(None, np.zeros((50, 58))),
                    observation_state=[0] * 58,
                    captured=mono - 30000000,
                    completed_monotonic_ns=mono,
                    query=dict(query_id=f"{i}-{step}", inference_started_monotonic_ns=mono - 30000000),
                )
                archive.predict(lambda *a, p=prediction, **kw: p, None, 1, None, (i, "stage", "pick"), 1, "model")
    archive.close()
    if writer:
        writer.finish()
    else:
        db.commit()
        db.close()


@pytest.mark.parametrize("fmt", ["mcap", "rosbag"])
def test_postflight(tmp_path, fmt):
    fixture_run(tmp_path, fmt)
    result = audit.inspect_run(tmp_path, fmt)
    assert not result["warnings"]
    assert len(result["interventions"]) == 2
    for item in result["interventions"]:
        assert not item["warnings"]
        assert item["human_frames"] == item["candidate"]["valid_samples"] == 10
        assert set(item["command_counts"].values()) == {10}
        raw = item["shadow"]
        assert raw["completed"] == raw["saved"] == 2
        assert raw["hz"] == 12.5 and raw["mean_ms"] == raw["p95_ms"] == 30
        assert not raw["gaps"]
    path = tmp_path / audit.RAW
    lines = path.read_bytes().splitlines()
    path.write_bytes(b"\n".join([lines[0], lines[0], b"{", *lines[2:]]))
    bad = audit.inspect_run(tmp_path, fmt)
    assert len(bad["warnings"]) == 2
    assert bad["interventions"][0]["shadow"]["missing"] == ["1-6"]
    assert not bad["interventions"][1]["warnings"]


def test_gaps_and_open_recorder(tmp_path):
    ns = audit.NS
    issues = []
    raw = audit.shadow_metrics(
        {"x": (ns, ns + 100000000), "y": (ns * 2, ns * 2 + 100000000)}, dict(x=None, y=None), True, ns, ns * 2, issues
    )
    assert raw["gaps"][0]["offset_s"] == 0.1 and raw["gaps"][0]["duration_ms"] == 1000
    assert audit.inspect_run(tmp_path, "rosbag", False)["warnings"]


def test_background_report(tmp_path):
    fixture_run(tmp_path, "rosbag")
    before = {f: f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}
    audit.start(tmp_path, "rosbag", True, dict(os.environ))
    deadline = time.monotonic() + 10
    while not (tmp_path / audit.REPORT).exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    report = json.loads((tmp_path / audit.REPORT).read_text())
    assert report["status"] == "未发现缺失", report
    assert "12.50 Hz" in audit.summary(tmp_path)["text"]
    assert all(f.read_bytes() == data for f, data in before.items())


def test_no_takeover_and_corrupt_copy(tmp_path, monkeypatch):
    write_json(tmp_path / "recording.json", dict(status="COMPLETE"))
    write_json(tmp_path / "shadow_completions.json", dict(run_id="r", completions=[]))
    monkeypatch.setattr(audit, "rows", lambda *a: iter([(audit.OWNER, 1, [1] * 4)]))
    audit.publish(tmp_path, audit.inspect_run(tmp_path, "mcap"))
    assert audit.summary(tmp_path)["status"] == "无接管"
    write_json(tmp_path / "data_quality.json", dict(archive={"layout": "bag-episode-v1"}))
    (tmp_path / audit.RAW).write_text("broken")
    assert "归档副本" in audit.inspect_run(tmp_path, "mcap")["warnings"][0]


def test_missing_samples_and_discarded_boundary(tmp_path, monkeypatch):
    def data(*args):
        for stamp, kind in [(1, "discarded_human_start"), (100, "discarded_human_end")]:
            yield (
                audit.EVENTS,
                stamp,
                dict(event_type=kind, control_intervention_id=5, intervention_id=None, monotonic_ns=stamp),
            )
        for n in [1, 3]:
            yield audit.OWNER, n, [1] * 4
            yield audit.DISPATCH, n, n
            yield (
                audit.CANDIDATE,
                n,
                dict(
                    control_intervention_id=5,
                    stamp_ns=n,
                    sample_index=n,
                    valid=False,
                    candidate=None,
                    executed=False,
                    schema="sharpa.policy_candidate.v1",
                    trajectory_phase="waiting_prediction",
                ),
            )

    monkeypatch.setattr(audit, "rows", data)
    item = audit.inspect_run(tmp_path, "mcap")["interventions"][0]
    assert item["id"] == 5 and item["boundaries"]["discarded"]
    assert item["control_gaps_ns"]["frame_index"] == item["control_gaps_ns"]["sample_index"] == [[1, 3]]
    assert item["candidate"]["valid_samples"] == 0 and item["candidate"]["missing_intervals"]
    assert item["shadow"]["completed"] is None
