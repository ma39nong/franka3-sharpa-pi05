"""Persistent ratings and deferred DAgger archive placement.

Deployment reports stay in their date directory. The rosbag link follows the
episode between pending and grade folders after background readers close.
"""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import time
import uuid

from .recording import write_json, compact_run

GRADES = {"A": "优等", "B": "一般", "C": "报错", "D": "无效"}
FILE = "data_quality.json"
RUN_PATH = re.compile(r"\d{4}-\d{2}-\d{2}/\d{2}\.\d{2}(?:-\d+)?")


@contextmanager
def locked(directory):
    with (Path(directory) / ("run.log" if compact_run(directory) else ".data_quality.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def read(directory):
    directory = Path(directory)
    if (directory / FILE).is_file():
        return json.loads((directory / FILE).read_text())
    if compact_run(directory):
        for name in ('mcap','rosbag'):
            episode = directory/name/'episode.json'
            if episode.is_file():
                return json.loads(episode.read_text())['quality']
    if compact_run(directory):
        with (directory/'run.log').open() as stream:
            last=None
            for line in stream:
                try:
                    event=json.loads(line)
                    if event.get('component')=='final_summary':last=event
                except (ValueError,AttributeError):pass
            if last and last.get('quality'):return last['quality']
    raise FileNotFoundError(directory / FILE)


def payload(directory, value=None):
    value = read(directory) if value is None else value
    return Path(directory) / ("mcap" if value.get("recording_format") == "mcap" else "rosbag")


def begin(directory, *, archive_parent=None, recording_format="rosbag"):
    if recording_format not in ("rosbag", "mcap"):
        raise ValueError("Unsupported recording format")
    directory = Path(directory)
    with locked(directory):
        if (directory / FILE).exists():
            raise ValueError("不能复用已有录制的评级记录")
        storage = None
        if archive_parent is not None:
            root = Path(archive_parent).expanduser().resolve()
            if root == directory.absolute() or root.is_relative_to(directory.absolute()):
                raise ValueError("DAgger 保存父目录不能位于本轮归档目录内部")
            for folder in (*GRADES, "pending"):
                (root / folder).mkdir(parents=True, exist_ok=True)
            with locked(root):
                counter = root / ".episode_sequence.json"
                last = json.loads(counter.read_text())["last"] if counter.exists() else -1
                for folder in (*GRADES, "pending"):
                    for path in (root / folder).iterdir():
                        match = re.fullmatch(r"episode(\d+)", path.name)
                        if match:
                            last = max(last, int(match[1]))
                episode = f"episode{last + 1}"
                write_json(counter, {"last": last + 1})
            target = root / "pending" / episode
            (directory / ("mcap" if recording_format == "mcap" else "rosbag")).symlink_to(target, target_is_directory=True)
            storage = {"root": str(root), "episode": episode, "layout": "bag-episode-v1"}
        from .operator_review import capture_context
        review_context=capture_context(directory) if archive_parent is not None else None
        write_json(directory / FILE, {
            "review_context": review_context,
            "archive": storage, "recording_format": recording_format,
            "annotation_required": archive_parent is not None,
            "schema": "sharpa.recording-quality.v1", "run_id": uuid.uuid4().hex,
            "grade": None, "label": None, "note": "", "revision": 0, "history": [],
            "review_ready": False, "execution": {"outcome": "RUNNING"},
        })


def save_quality(directory, value):
    directory = Path(directory)
    compact = compact_run(directory)
    if not compact or (directory/FILE).exists():
        write_json(directory / FILE, value)
    bag = payload(directory, value)
    if bag.is_dir():
        if compact:
            episode_path=bag/'episode.json'
            if episode_path.exists():
                episode=json.loads(episode_path.read_text());episode['quality']=value
                write_json(episode_path,episode)
        else:
            write_json(bag / FILE, value)
        episode_path=bag/'episode.json'
        if episode_path.exists():
            episode=json.loads(episode_path.read_text())
            episode['quality']=value
            if 'intervention_reviews' in value:
                episode['intervention_reviews']=value['intervention_reviews']
            if value.get('annotation'):
                episode.update(value['annotation'])
                episode['annotation_status']=value.get('annotation_status','COMPLETE')
                episode['annotation_revision']=value['revision']
            if value.get('task_card_asset'):
                episode.setdefault('assets',{})['task_card_ref']=value['task_card_asset']
            write_json(episode_path,episode)
        if value.get("recording_format") == "mcap" and (bag / "manifest.json").is_file():
            from .mcap_storage import seal
            seal(bag, json.loads((bag / "manifest.json").read_text())["status"])


def finish(directory, *, outcome, reason, returncode, recorder_closed):
    """Only the lifecycle owner seals evidence after recorder/robot cleanup."""
    directory = Path(directory)
    with locked(directory):
        value = read(directory)
        value.update(review_ready=bool(recorder_closed), execution={
            "outcome": outcome, "reason": reason, "returncode": returncode,
            "recorder_closed": bool(recorder_closed), "ended_unix_ns": time.time_ns(),
        })
        bag = payload(directory, value)
        if recorder_closed and value.get("archive") and bag.is_dir():
            # The MCAP target only exists after close. Include the sidecar before
            # save_quality reseals the manifest, also across separate filesystems.
            from deploy.fr3_sharpa_runtime.shadow_archive import ShadowArchive
            source = directory / ShadowArchive.filename
            target = bag / source.name
            if source.is_file() and not target.exists():
                temporary = bag / (".shadow-" + uuid.uuid4().hex)
                try:
                    shutil.copyfile(source, temporary)
                    temporary.rename(target)
                except OSError as error:
                    value["shadow_archive_error"] = str(error)
                    temporary.unlink(missing_ok=True)
        if (bag / "episode.json").is_file():
            episode = json.loads((bag / "episode.json").read_text())
            # A process/SDK error is not an operator judgment about task success.
            episode["execution_stop_reason"] = reason
            write_json(bag / "episode.json", episode)
        save_quality(directory, value)
    archive_when_ready(directory)


def archive_when_ready(directory):
    """Keep a requested grade durable until all background writers have ended."""
    directory = Path(directory).absolute()
    if not (directory / FILE).is_file() and not compact_run(directory):
        return
    with locked(directory):
        value = read(directory)
        storage = value.get("archive")
        if not storage or not value.get("grade") or not value["review_ready"]:
            return
        for name in ("video_export.json", "dagger/labels_export.json"):
            report = directory / name
            if report.exists():
                try:
                    status = json.loads(report.read_text()).get("status")
                except (OSError, ValueError):
                    return
                if status in ("QUEUED", "EXPORTING", "RUNNING"):
                    return
        # Older whole-run archives keep their existing location.
        if storage.get("layout") != "bag-episode-v1":
            return
        link = payload(directory, value)
        current = link.resolve()
        destination = Path(storage["root"]) / value["grade"] / storage["episode"]
        if current == destination or not current.is_dir():
            return
        try:
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"目标 episode 已存在，保留暂存数据：{destination}")
            current.rename(destination)
            replacement = directory / (".payload-" + uuid.uuid4().hex)
            try:
                replacement.symlink_to(destination, target_is_directory=True)
                os.replace(replacement, link)
            except OSError:
                destination.rename(current)
                replacement.unlink(missing_ok=True)
                raise
            value.pop("archive_error", None)
            save_quality(directory, value)
        except OSError as error:
            value["archive_error"] = str(error)
            save_quality(directory, value)


def resolve_run(output, relative):
    if not isinstance(relative, str) or RUN_PATH.fullmatch(relative) is None:
        raise ValueError("录制编号无效，请刷新录制列表")
    root = Path(output).expanduser().resolve()
    directory = (root / relative).resolve()
    alias = root / relative
    if not directory.is_dir():
        raise ValueError("录制目录不在所选归档父目录内")
    if not directory.is_relative_to(root):
        storage = read(alias).get("archive") or {}
        if storage.get("alias") != str(alias) or not directory.is_relative_to(Path(storage.get("root", "/nonexistent"))):
            raise ValueError("录制目录不在所选归档父目录内")
    return alias


def summary(directory):
    directory = Path(directory)
    value = read(directory)
    if (value["execution"].get("outcome") == "STOPPED"
            and value["execution"].get("reason") == "operator stop"
            and value["execution"].get("recorder_closed")
            and value["execution"].get("returncode") in (0, 130)):
        value["execution"]["outcome"] = "FINISHED"
    recording = {}
    evidence_error = None
    try:
        if (directory / "recording.json").exists():
            recording = json.loads((directory / "recording.json").read_text())
    except (OSError, ValueError) as error:
        evidence_error = str(error)
    if not recording and compact_run(directory):
        episode_path=payload(directory,value)/'episode.json'
        if episode_path.is_file():
            recording=json.loads(episode_path.read_text()).get('run_summary',{}).get('recording.json',{})
    if not recording and compact_run(directory):
        with (directory/'run.log').open() as stream:
            for line in stream:
                try:
                    event=json.loads(line)
                    if event.get('component')=='final_summary':recording=event.get('reports',{}).get('recording.json',{})
                except (ValueError,AttributeError):pass
    bag = payload(directory)
    started = recording.get("started_unix_ns") is not None
    available = bag.is_dir() or started
    bag_status = recording.get("status", "UNKNOWN")
    warnings = []
    if value["execution"].get("outcome") != "FINISHED":
        warnings.append("本次执行未正常完成，保留原始中断原因")
    if bag_status != "COMPLETE":
        warnings.append("录制未确认完整：" + str(bag_status))
    if not (bag / "metadata.yaml").is_file():
        warnings.append(value.get("recording_format", "rosbag") + " 缺少 metadata.yaml，需单独检查可读性")
    if evidence_error:
        warnings.append("录制报告无法读取：" + evidence_error)
    if available and recording.get("ended_unix_ns") is None:
        warnings.append("录制器未留下完整收尾报告，人工评级不会补全该证据")
    postflight={}
    if value.get('recording_format','rosbag')=='rosbag':
        state_file=bag/'collection_state.json'
        if state_file.is_file():
            try:
                state=json.loads(state_file.read_text())
                if not isinstance(state,dict):raise ValueError('验收报告顶层必须是对象')
                valid=state.get('finalized') is True and not state.get('failures')
                postflight={'rosbag_postflight_status':'PASSED' if valid else 'FAILED',
                            'rosbag_postflight_failures':state.get('failures',[])}
                if not valid:warnings.append('rosbag数据验收未通过：'+'; '.join(map(str,state.get('failures',[]))))
            except (OSError,ValueError) as error:
                postflight={'rosbag_postflight_status':'FAILED'};warnings.append('rosbag验收报告不可读：'+str(error))
        else:
            postflight={'rosbag_postflight_status':'UNVERIFIED'}
            if started:warnings.append('rosbag尚未完成数据验收；COMPLETE仅表示录制器收尾')
    storage = value.get("archive")
    archive_directory = (bag.resolve() if storage.get("layout") == "bag-episode-v1"
                         else directory.resolve()) if storage else None
    archive_pending = bool(storage and value["grade"] and archive_directory.parent.name != value["grade"])
    from .operator_review import choices, outcome
    review_choices=choices(directory,value) if value.get('archive') else None
    release = json.loads((directory/'storage_release.json').read_text()) if (directory/'storage_release.json').is_file() else None
    if release:
        warnings.append('本机原始载荷已释放或正在释放；日志、评价及空间管理凭据保留')
    return {**value, **postflight, "directory": str(directory),
            "storage_release":release,
            "review_choices":review_choices,"review_outcome":outcome(value.get('annotation')),
            "intervention_ids": recording.get('intervention_ids'),
            "intervention_reviews": recording.get('intervention_reviews', []),
            "control_intervention_ids": recording.get('control_intervention_ids', recording.get('intervention_ids')),
            "policy_candidate": recording.get('policy_candidate'),
            "archive_directory": str(archive_directory) if storage else None,
            "archive_pending": archive_pending, "recording_status": bag_status,
            "recording_error": recording.get("error"), "counts": recording.get("counts", {}),
            "has_recording": available,
            "can_rate": bool(value["review_ready"] and available and not release),
            "warnings": warnings,
            "training_validation": "UNVERIFIED"}


def list_recordings(output, *, limit=100):
    root = Path(output).expanduser().resolve()
    if not root.is_dir():
        return []
    # Bounded to the date/minute layout; never recursively scan bag payloads.
    paths = sorted(set(root.glob("????-??-??/*/" + FILE)) |
                   {p.parent/FILE for p in root.glob("????-??-??/*/run.log") if compact_run(p.parent)}, reverse=True)
    result = []
    for path in paths:
        relative = path.parent.relative_to(root).as_posix()
        if RUN_PATH.fullmatch(relative) is None:
            continue
        try:
            resolve_run(root, relative)
            archive_when_ready(path.parent)
            result.append({"relative": relative, **summary(path.parent)})
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if len(result) >= limit:
            break
    return result


def store_task_card(directory, value, card):
    import yaml
    from .mcap_storage import digest
    bag=payload(directory,value)
    content=yaml.safe_dump(card,allow_unicode=True,sort_keys=True)
    import hashlib
    checksum=hashlib.sha256(content.encode()).hexdigest()
    storage=value.get('archive')
    root=Path(storage['root']) if storage else directory
    target=root/'_shared/task-cards'/checksum/'configs/task_card.yaml'
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and digest(target)!=checksum:
        raise ValueError('已归档任务卡内容被改动')
    if not target.exists():
        temporary=target.with_name('.task-card-'+uuid.uuid4().hex)
        try:
            with temporary.open('x') as stream:stream.write(content)
            os.replace(temporary,target)
        finally:
            temporary.unlink(missing_ok=True)
    value['task_card_asset']={'path':os.path.relpath(target,bag.resolve()),'sha256':checksum}


def rate(output, relative, *, run_id, grade, note="", expected_revision, annotation=None, task_card_path=None, review=None):
    if grade not in GRADES:
        raise ValueError("请选择 A 优等、B 一般、C 报错或 D 无效")
    if not isinstance(note, str) or len(note) > 2000:
        raise ValueError("评级备注最多2000字")
    if type(expected_revision) is not int:
        raise ValueError("缺少评级版本，请刷新列表")
    directory = resolve_run(output, relative)
    with locked(directory):
        value = read(directory)
        if value["run_id"] != run_id or value["revision"] != expected_revision:
            raise ValueError("录制或评级版本已变化，请刷新后再保存")
        evidence = summary(directory)
        if not evidence["can_rate"]:
            raise ValueError("录制尚未收尾或没有录制数据，暂不能评级")
        if annotation is not None and review is not None:
            raise ValueError('不能同时提交两套评价内容')
        if review is not None:
            from .operator_review import prepare
            identifiers=evidence['intervention_ids']
            saved = [dict(intervention_id=r['intervention_id'], failure_code=r['failure_code'])
                     for r in evidence['intervention_reviews'] if not r['discard']]
            # Latest final edits override the original live answers. Keep the
            # latter unchanged as audit evidence, not as an immutable choice.
            defaults = {r['intervention_id']:r for r in saved}
            for row in (value.get('annotation') or {}).get('dagger', {}).get('segments') or []:
                if row['intervention_id'] in (identifiers or []):
                    defaults[row['intervention_id']] = row
            if isinstance(review, dict) and isinstance(review.get('segments'), list):
                review = {**review, 'segments': list(review['segments'])}
                for row in defaults.values():
                    submitted = [r for r in review['segments'] if isinstance(r, dict) and r.get('intervention_id') == row['intervention_id']]
                    if not submitted:
                        review['segments'].append(row)
            prepared,card,complete=prepare(directory,value,identifiers,review)
            value['intervention_reviews']=evidence['intervention_reviews']
            value['annotation']=prepared
            value['annotation_status']='COMPLETE' if complete else 'NEEDS_TASK_SETUP'
            value['operator_review']=review
            store_task_card(directory,value,card)
        if annotation is not None:
            from .dagger_metadata import validate_annotation
            identifiers=summary(directory)['intervention_ids']
            if identifiers is None:
                raise ValueError('历史录制缺少接管编号索引，需先从原始事件核对，不允许猜测编号')
            value['annotation']=validate_annotation(annotation,identifiers)
            value['annotation_status']='COMPLETE'
            import yaml
            from .dagger_metadata import validate_codes
            bag=payload(directory,value)
            existing=value.get('task_card_asset')
            card_path=(Path(task_card_path).expanduser().resolve() if task_card_path else
                       (bag/existing['path']).resolve() if existing else None)
            if card_path is None:
                raise ValueError('请提供任务卡 YAML 路径，用登记表校验失败编码')
            card=yaml.safe_load(card_path.read_text())
            validate_codes(value['annotation'],card)
            store_task_card(directory,value,card)
            value['task_card_source_path']=str(card_path)
        if value.get('annotation_required') and not value.get('annotation'):
            raise ValueError('本轮 DAgger 须填写逐次接管原因后再分类')
        if grade=='D' and value.get('annotation') and value['annotation']['task_result'] is not None and (value['annotation']['task_result']!='unknown' or value['annotation']['end_reason']!='invalid'):
            raise ValueError('D 只用于无效录制，请先选择“无效采集”；任务失败仍可按实际录制质量评 A、B 或 C')
        event = {"grade": grade, "label": GRADES[grade], "note": note.strip(),
                 "revision": value["revision"] + 1, "rated_unix_ns": time.time_ns()}
        if value.get('annotation'):
            event['annotation']=value['annotation']
        value.update(event)
        value["history"].append(event)
        save_quality(directory, value)
    archive_when_ready(directory)
    return summary(directory)


def annotate(output, relative, *, run_id, expected_revision, annotation):
    directory=resolve_run(output,relative)
    current=read(directory)
    if not current.get('grade'):
        raise ValueError('请先选择数据质量等级')
    return rate(output,relative,run_id=run_id,grade=current['grade'],note=current.get('note',''),
                expected_revision=expected_revision,annotation=annotation)


def update_note(output, relative, *, run_id, note, expected_revision):
    directory = resolve_run(output, relative)
    value = read(directory)
    if not value.get("grade"):
        raise ValueError("请先在质量弹窗中选择评级")
    return rate(output, relative, run_id=run_id, grade=value["grade"],
                note=note, expected_revision=expected_revision)


def previous_unclassified(output, *, previous=None):
    """Latest actual DAgger recording only; independent of format, Home and export.

    Read compact and transient reports so the gate also survives UI restarts.
    Historical earlier ungraded episodes do not become a backlog requirement.
    """
    from .recording import run_report
    candidates=set()
    root=Path(output).expanduser().resolve()
    if root.is_dir():
        candidates.update(path.parent for path in root.glob('????-??-??/*/run.log'))
        candidates.update(path.parent for path in root.glob('????-??-??/*/'+FILE))
    if previous is not None:candidates.add(Path(previous))
    latest=None
    for directory in sorted(candidates,reverse=True)[:100]:
        try:
            run=run_report(directory,'run.json')
            if not (run.get('settings',{}).get('dagger') or run.get('dagger_enabled')):continue
            value=read(directory)
            recording=run_report(directory,'recording.json')
            stamp=recording.get('started_unix_ns')
            if not stamp:continue  # No actual episode gate opened.
            if latest is None or stamp>latest[0]:latest=(stamp,directory,value)
        except FileNotFoundError:continue
    if latest is None:return None
    if latest[2].get('grade') in GRADES and (not latest[2].get('annotation_required') or latest[2].get('annotation')):return None
    _,directory,value=latest
    return dict(directory=str(directory),episode=(value.get('archive') or {}).get('episode',directory.name),run_id=value['run_id'])


def require_previous_classified(output, *, previous=None):
    pending=previous_unclassified(output,previous=previous)
    if pending:raise ValueError('请先完成上一段 DAgger 样本的质量分类：'+pending['episode'])
