"""Read-only DAgger postflight. Only report files in the run directory are written."""

from collections import defaultdict
from contextlib import closing
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys
import threading

from .recording import run_report
from .recording import write_json

REPORT = "dagger_audit.json"
SUMMARY = "dagger_audit_summary.json"
DISPATCH = "/recording/dispatch"
OWNER = "/devices/rig/action/ownership"
CANDIDATE = "/recording/policy_candidate"
EVENTS = "/recording/events"
FRAME = "/dagger/frame"
RAW = "shadow_predictions.jsonl"
NS = 1_000_000_000


def rows(bag, fmt):
    from .dagger_mcap_io import joint_values
    from .dagger_mcap_io import messages
    from .mcap_actions import GROUPS
    from .mcap_actions import output_topic

    if fmt == "mcap":
        groups = {output_topic(g): g for g in GROUPS}
        for topic, stamp, msg in messages(bag, [OWNER, DISPATCH, EVENTS, CANDIDATE, *groups]):
            if topic in groups:
                group = groups[topic]
                joint_values(msg, group)
                yield group, stamp, None
            elif topic == DISPATCH:
                yield DISPATCH, stamp, msg.data[1]
            elif topic == OWNER:
                yield OWNER, stamp, list(msg.data)
            else:
                yield topic, stamp, json.loads(msg.data)
    else:
        from rosbags.typesys import Stores
        from rosbags.typesys import get_typestore

        from .rosbag_contract import HAND_COMMANDS
        from .rosbag_lifecycle import LEGACY_HANDS
        from .rosbag_lifecycle import VALIDATED
        from .rosbag_lifecycle import _joint

        joints = (VALIDATED, LEGACY_HANDS, *HAND_COMMANDS.values())
        store = get_typestore(Stores.ROS2_HUMBLE)
        for path in sorted(bag.glob("*.db3")):
            with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
                sql = """SELECT t.name,m.timestamp,m.data FROM messages m JOIN topics t
                         ON m.topic_id=t.id WHERE t.name IN (?,?,?,?,?,?,?) ORDER BY m.id"""
                for topic, stamp, blob in db.execute(sql, (FRAME, "/dagger/events", CANDIDATE, *joints)):
                    if topic in joints:
                        msg = store.deserialize_cdr(blob, "sensor_msgs/msg/JointState")
                        source = msg.header.stamp
                        for group in _joint(msg, topic):
                            yield group.split(".")[1], source.sec * NS + source.nanosec, None
                        continue
                    msg = store.deserialize_cdr(blob, "std_msgs/msg/String")
                    yield topic, stamp, json.loads(msg.data)


def vector(value, n):
    return (
        isinstance(value, list) and len(value) == n and all(type(v) in (int, float) and math.isfinite(v) for v in value)
    )


def shadow_data(directory, bag, archived, warnings):
    completed = defaultdict(dict)
    saved = defaultdict(dict)
    run_id = None
    ledger = directory / "shadow_completions.json"
    known = False
    try:
        data = json.loads(ledger.read_text())
        run_id = data["run_id"]
        for i, q, start, end in data["completions"]:
            if q in completed[i]:
                warnings.append(f"接管 {i} 重复完成 {q}")
            completed[i][q] = (start, end)
        known = True
    except Exception as error:
        completed.clear()
        warnings.append(f"无法核对完成总数，使用已保存记录估算频率 ({error})")
    path = directory / RAW
    copy = bag / RAW
    if archived and (path.exists() or copy.exists()):

        def sha(file):
            with file.open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").digest()

        if not (path.is_file() and copy.is_file() and sha(path) == sha(copy)):
            warnings.append("原始影子文件与归档副本缺失或不一致")
    seen = set()
    if copy.exists() or path.exists():
        with (copy if copy.exists() else path).open("rb") as f:
            for number, line in enumerate(f, 1):
                try:
                    row = json.loads(line)
                    i, q = row["intervention_id"], row["query_id"]
                    if not q or q in seen or row["query"]["query_id"] != q:
                        raise ValueError("query_id 重复或不匹配")
                    actions = row["actions"]
                    if (
                        row["schema"] != "sharpa.shadow_prediction.v1"
                        or (known and row["run_id"] != run_id)
                        or not vector(row["observation_state"], 58)
                        or len(actions) != 50
                        or not all(vector(a, 58) for a in actions)
                    ):
                        raise ValueError("模型输出、观测或来源异常")
                    timing = (row["query"]["inference_started_monotonic_ns"], row["completed_monotonic_ns"])
                    if known and completed[i].get(q) != timing:
                        warnings.append(f"接管 {i} 推理时间或编号不匹配 {q}")
                    saved[i][q] = timing
                    seen.add(q)
                except Exception as error:
                    warnings.append(f"原始影子第 {number} 行异常 ({error})")
    return (completed if known else saved), saved, known


def shadow_metrics(timings, saved, known, start, end, warnings):
    missing = sorted(timings.keys() - saved.keys())
    extra = sorted(saved.keys() - timings.keys())
    if missing or extra:
        warnings.append("影子完成与保存编号不一致")
    times = [(a, b) for a, b in timings.values() if type(a) is int and type(b) is int and 0 < a <= b]
    if len(times) != len(timings):
        warnings.append("推理时间戳缺失或异常")
    if not times:
        warnings.append("无可统计的影子推理")
    durations = sorted((b - a) / 1e6 for a, b in times)
    stamps = [b for a, b in times]
    intervals = [b - a for a, b in itertools.pairwise(stamps)]
    ordered = all(d > 0 for d in intervals)
    if not ordered:
        warnings.append("推理完成时间未递增")
    hz = (len(stamps) - 1) * NS / (stamps[-1] - stamps[0]) if intervals and ordered else None
    # Diagnostic heuristic only. A long interval does not prove a lost write.
    threshold = min(500_000_000, max(250_000_000, 3 * statistics.median(intervals or [0])))
    gaps = []
    if not start or not end:
        warnings.append("接管单调时钟边界不全")
    points = ([start] if start else []) + stamps + ([end] if end else [])
    for a, b in itertools.pairwise(points):
        if b - a > threshold:
            gaps.append(
                dict(
                    start_monotonic_ns=a,
                    end_monotonic_ns=b,
                    offset_s=(a - start) / NS if start else None,
                    duration_ms=(b - a) / 1e6,
                )
            )
    if gaps:
        warnings.append("影子完成间隔偏长")
    return dict(
        completed=len(timings) if known else None,
        saved=len(saved),
        missing=missing,
        extra=extra,
        hz=hz,
        mean_ms=statistics.mean(durations) if durations else None,
        p95_ms=durations[math.ceil(0.95 * len(durations)) - 1] if durations else None,
        max_ms=max(durations, default=None),
        gap_threshold_ms=threshold / 1e6,
        gaps=gaps,
    )


def inspect_run(directory, fmt, closed=True):
    from deploy.fr3_sharpa_runtime.policy_candidate import CandidateCoverage

    from .mcap_actions import GROUPS

    directory = Path(directory)
    bag = directory / fmt
    warnings = []
    report = dict(schema="sharpa.dagger_audit.v1", format=fmt, warnings=warnings, interventions=[])
    if not closed:
        warnings.append("录制未关闭，未读取活动文件")
        return report
    try:
        meta = run_report(directory, "recording.json")
    except (OSError, ValueError):
        meta = {}
    if meta.get("status") != "COMPLETE":
        warnings.append("录制未确认完整收尾")
    try:
        from .quality import read

        quality = read(directory)
    except (OSError, ValueError, KeyError):
        quality = {}
    if quality.get("shadow_archive_error"):
        warnings.append(quality["shadow_archive_error"])
    completed, saved, known = shadow_data(directory, bag, bool(quality.get("archive")), warnings)
    bounds = defaultdict(dict)
    owners = []
    indices = []
    samples = defaultdict(list)
    commands = defaultdict(list)
    candidates = defaultdict(CandidateCoverage)
    try:
        for topic, t, value in rows(bag, fmt):
            if topic in GROUPS:
                commands[topic].append(t)
            elif topic == DISPATCH:
                indices.append((t, int(value)))
            elif topic in (OWNER, FRAME):
                if topic == FRAME:
                    t = value["source_timestamp_ns"]
                    if "frame_index" in value:
                        indices.append((t, value["frame_index"]))
                    if not vector(value["action"], 58):
                        raise ValueError(f"无效动作 {t}")
                    value = [
                        ["hold", "policy", "human"].index(x)
                        for x in value.get("control_action_owner", value["action_owner"])
                    ]
                if len(value) != 4 or any(x not in (0, 1, 2) for x in value):
                    raise ValueError(f"归属异常 {t}")
                owners.append((t, 2 in value))
            elif topic == CANDIDATE:
                i = value["control_intervention_id"]
                if "sample_index" in value:
                    samples[i].append((value["stamp_ns"], value["sample_index"]))
                try:
                    candidates[i].add(value)
                except (KeyError, TypeError, ValueError) as error:
                    warnings.append(f"接管 {i} 候选异常 {t} ({error})")
            else:
                kind = value.get("event_type", value.get("event", ""))
                if kind.removeprefix("discarded_") not in ("human_start", "human_end"):
                    continue
                i = value.get("control_intervention_id") or value["intervention_id"]
                side = kind.split("_")[-1]
                if side in bounds[i]:
                    warnings.append(f"接管 {i} 重复边界 {side}")
                bounds[i][side] = value.get("source_timestamp_ns") or value.get("stamp_ns") or t
                bounds[i][side + "_mono"] = value.get("monotonic_ns")
                if value.get("incomplete"):
                    warnings.append(f"接管 {i} 未正常结束")
                if kind.startswith("discarded_"):
                    bounds[i]["discarded"] = True
    except Exception as error:
        warnings.append(f"录制解析不完整 ({error})")
    if any(
        h and not any(edge.get("start", t + 1) <= t and t < edge.get("end", t + 1) for edge in bounds.values())
        for t, h in owners
    ):
        warnings.append("人工跟随帧缺少对应的接管边界")
    if not owners:
        warnings.append("缺少控制帧")
    expected_frames = meta.get("counts", {}).get(OWNER if fmt == "mcap" else FRAME)
    if expected_frames is not None and expected_frames != len(owners):
        warnings.append("控制帧数量与录制统计不一致")
    if fmt == "mcap":
        from .mcap_actions import output_topic

        for g in GROUPS:
            count = meta.get("counts", {}).get(output_topic(g))
            if count is not None and count != len(commands[g]):
                warnings.append(f"{g} 数量与录制统计不一致")
    if indices and sorted(t for t, _ in indices) != sorted(t for t, _ in owners):
        warnings.append("控制帧与归属记录时间不一致")
    owners.sort()
    indices.sort()
    report["frames"] = len(owners)
    expected = meta.get("policy_candidate", {}).get("samples")
    report["candidate_samples"] = sum(c.count for c in candidates.values())
    if expected is not None and expected != report["candidate_samples"]:
        warnings.append("候选数量与录制统计不一致")
    ids = set(bounds) | set(completed) | set(saved) | set(candidates) | set(meta.get("intervention_ids", []))
    ids.update(int(i) for i in meta.get("intervention_intervals", {}))
    for i in sorted(ids, key=lambda i: bounds[i].get("start", math.inf)):
        issues = []
        edge = bounds[i]
        begin, finish = edge.get("start"), edge.get("end")
        if not begin or not finish or finish <= begin:
            issues.append("接管边界不完整")

        def inside(t, begin=begin, finish=finish):
            return bool(begin and begin <= t and (not finish or t < finish))

        frames = [t for t, human in owners if inside(t)]
        human = sum(h for t, h in owners if inside(t))
        counts = {g: sum(inside(t) for t in commands[g]) for g in GROUPS}
        if not frames or any(not count for count in counts.values()):
            issues.append("控制帧或动作流缺失")
        if not human and not edge.get("discarded"):
            issues.append("未发现人工跟随帧，请核对是否全程保持")
        gaps = {}
        for name, ts in [("ownership", frames), *((g, sorted(t for t in commands[g] if inside(t))) for g in counts)]:
            points = ([begin] if begin else []) + ts + ([finish] if finish else [])
            gaps[name] = [[a, b] for a, b in itertools.pairwise(points) if b - a > 100_000_000]
            if gaps[name] or len(set(ts)) != len(ts):
                issues.append(f"{name} 断档或重复")
        for name, series in (("frame_index", [(t, n) for t, n in indices if inside(t)]), ("sample_index", samples[i])):
            gaps[name] = [[a, b] for (a, x), (b, y) in itertools.pairwise(series) if y != x + 1]
            if gaps[name]:
                issues.append(f"{name} 序号不连续")
        coverage = candidates[i]
        if begin:
            coverage.expected.append([i, begin, finish])
        candidate = coverage.report(final=True)
        if candidate["coverage"] != "COMPLETE":
            issues.append("虚拟候选覆盖不完整")
        raw = shadow_metrics(completed[i], saved[i], known, edge.get("start_mono"), edge.get("end_mono"), issues)
        report["interventions"].append(
            dict(
                id=i,
                boundaries=edge,
                frames=len(frames),
                human_frames=human,
                command_counts=counts,
                control_gaps_ns=gaps,
                candidate=candidate,
                shadow=raw,
                warnings=issues,
            )
        )
    return report


def publish(directory, report):
    lines = list(report["warnings"][:5])
    for item in report["interventions"]:
        c = item["candidate"]
        s = item["shadow"]

        def show(value):
            return "—" if value is None else f"{value:.2f}"

        prefix = f"接管 {item['id']}" + ("（已丢弃标签）" if item["boundaries"].get("discarded") else "")
        total = s["completed"] if s["completed"] is not None else "?"
        lines.append(
            f"{prefix} · 人工跟随 {item['human_frames']} / 控制 {item['frames']} 帧 · 候选有效 {c['valid_samples']}/{c['samples']} · 原始保存 {s['saved']}/{total} 块"
        )
        lines.append(
            f"{show(s['hz'])} Hz · 耗时均值 / P95 / 最大 {show(s['mean_ms'])} / {show(s['p95_ms'])} / {show(s['max_ms'])} ms · 长间隔 {len(s['gaps'])} 次"
        )
        if s["gaps"]:
            lines.append(
                "接管后 "
                + "，".join(f"+{show(g['offset_s'])} s 持续 {show(g['duration_ms'])} ms" for g in s["gaps"][:3])
            )
        if item["warnings"]:
            lines.append("，".join(item["warnings"]))
    warn = bool(report["warnings"] or any(i["warnings"] for i in report["interventions"]))
    status = "有提示" if warn else "未发现缺失" if lines else "无接管"
    report["status"] = status
    write_json(directory / REPORT, report)
    write_json(directory / SUMMARY, dict(status=status, text="\n".join(lines)[:4096], path=str(directory / REPORT)))


def summary(directory):
    try:
        data = json.loads((Path(directory) / SUMMARY).read_text())
        return {k: str(data[k]) for k in ("status", "text", "path")}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def start(directory, fmt, closed, env):
    """Run independently of grading, recorder shutdown and the UI server."""

    def worker():
        try:
            write_json(directory / SUMMARY, dict(status="检查中", text="", path=""))
            root = Path(__file__).resolve().parents[2]
            # Use the recorder's dependency tree without starting ROS or pixi.
            command = [
                "bash",
                "-c",
                """
                source deploy/fr3_sharpa_runtime/env.sh
                python="$SHARPA_GELLO_REPO/portable_deps/litchi_hardware/.pixi/envs/ros2/bin/python"
                if [[ -z "$SHARPA_GELLO_REPO" || ! -x "$python" ]]; then python="$1"; fi
                shift
                export PYTHONPATH="$SHARPA_ROOT/.deployment/mcap-python:$PYTHONPATH"
                exec "$python" -B -m deploy.fr3_sharpa_control.dagger_audit "$@"
            """,
                "--",
                sys.executable,
                str(directory.absolute()),
                fmt,
                str(int(closed)),
            ]
            subprocess.run(
                command,
                cwd=root,
                env={**env, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
                check=True,
                start_new_session=True,
            )
        except Exception as error:
            publish(directory, dict(warnings=[f"离线验收未完成 ({error})"], interventions=[]))

    threading.Thread(target=worker, daemon=True, name="dagger-postflight").start()


if __name__ == "__main__":
    os.nice(10)
    directory = Path(sys.argv[1])
    try:
        result = inspect_run(directory, sys.argv[2], bool(int(sys.argv[3])))
    except Exception as exc:
        result = dict(warnings=[f"离线验收未完成 ({exc})"], interventions=[])
    publish(directory, result)
