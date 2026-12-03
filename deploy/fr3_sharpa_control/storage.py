"""Deployment storage policy: positive no-start evidence or verified remote copies."""
from contextlib import suppress
from collections import Counter
import json
import math
import os
from pathlib import Path
import posixpath
import re
import shutil
import threading
import time

from . import quality, storage_transfer as transport
from .recording import run_report, write_json as atomic_json

PAYLOAD = {'.mcap', '.db3', '.mp4', '.h264', '.avi', '.mkv', '.npy', '.npz', '.parquet', '.png', '.jpg', '.jpeg', '.bin'}
ACTIVE = {'QUEUED', 'EXPORTING', 'RUNNING', 'RECORDING'}


def write_json(path, value):
    path = Path(path)
    atomic_json(path, value)
    with path.open('rb') as stream:
        os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {} if default is None else default


def report(run, name):
    try:
        return run_report(run, name)
    except (OSError, ValueError):
        return {}


def settings(value):
    result = dict(value)
    if set(result) != {'output', 'dagger_output', 'host', 'user', 'port', 'remote_root', 'auto_failed', 'auto_archive', 'min_free_gib'}:
        raise ValueError('空间策略字段不完整或存在未知项')
    for key in ('auto_failed', 'auto_archive'):
        if type(result[key]) is not bool:
            raise ValueError('空间管理开关无效')
    n = result['min_free_gib']
    if type(n) not in (float, int) or not math.isfinite(n) or n < 0:
        raise ValueError('剩余空间阈值必须是非负数')
    for key in ('output', 'dagger_output', 'remote_root'):
        p = Path(result[key]).expanduser()
        if not p.is_absolute() or '..' in p.parts or p == Path('/'):
            raise ValueError('请填写明确的绝对目录，不能使用根目录')
        result[key] = str(p)
    transport.ssh(result)
    return result


def safe_files(root):
    """Never follow links, including links in parent directories."""
    root = Path(root)
    if any(p.is_symlink() for p in (root, *root.parents)):
        raise ValueError('清理实体路径中存在符号链接：' + str(root))
    if not root.is_dir():
        return []
    paths = list(root.rglob('*'))
    if any(p.is_symlink() for p in paths):
        raise ValueError('载荷目录包含链接，未清理：' + str(root))
    return [p for p in paths if p.is_file()]


def converter_active():
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        with suppress(OSError):
            if any(p in (b'convest.dagger.worker', b'convest.gui.worker') for p in path.read_bytes().split(b'\0')):
                return True
    return False


class StorageManager:
    def __init__(self, controller):
        self.controller = controller
        self.path = controller.root / '.deployment/storage_settings.json'
        self.journals = controller.root / '.deployment/storage_receipts'
        from .plan import desktop
        output = str(desktop() / 'Sharpa部署记录')
        self.cfg = settings({**dict(output=output, dagger_output=output + '/DAgger', host='192.168.10.202',
            user='user', port=22, remote_root='/data/data-demo/real/tomato/data/mcap/sharpa/full-block-more/dagger-data-early',
            auto_failed=True, auto_archive=True, min_free_gib=50), **read(self.path)})
        self.enabled = self.path.exists()
        self.lock = threading.RLock()
        self.thread = None
        self.result = dict(state='idle', message='先扫描占用；启用自动上传后，核验成功才释放原始载荷。')
        self.last_rows = []
        self.stop = threading.Event()
        self.monitor = None

    def busy(self):
        return bool(self.thread and self.thread.is_alive())

    def blocked(self):
        c = self.controller
        return bool((c.thread and c.thread.is_alive()) or
            (c.home_thread and c.home_thread.is_alive()) or any(t.is_alive() for t in c.export_threads))

    def status(self):
        with suppress(OSError):
            p = Path(self.cfg['output'])
            volume = next(v for v in (p, *p.parents) if v.is_dir())
            self.result['free_gib'] = shutil.disk_usage(volume).free / 1024**3
        return dict(settings=self.cfg, enabled=self.enabled, job=dict(self.result), busy=self.busy(), rows=self.last_rows)

    def save(self, value):
        with self.controller.lock, self.lock:
            if self.busy() or self.blocked():
                raise ValueError('请等待执行、导出和空间管理任务结束再修改设置')
            self.cfg = settings(value)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_json(self.path, self.cfg)
            self.enabled = True
        return self.status()

    def guard_start(self, plan):
        if plan['settings'].get('record'):
            p = Path(plan['settings']['output']).expanduser()
            volume = next(v for v in (p, *p.parents) if v.is_dir())
            free = shutil.disk_usage(volume).free / 1024**3
            if free < self.cfg['min_free_gib']:
                raise ValueError(f'可用空间仅 {free:.1f} GiB，低于 {self.cfg["min_free_gib"]:g} GiB；请在录制空间管理中释放空间')

    def inspect(self, run):
        cfg = self.cfg
        run = Path(run)
        if run.is_symlink() or not re.fullmatch(r'\d{4}-\d{2}-\d{2}/\d{2}\.\d{2}(?:-\d+)?', run.relative_to(cfg['output']).as_posix()):
            raise ValueError('不是受管的部署归档目录')
        q = quality.read(run)
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', str(q.get('run_id', ''))):
            raise ValueError('缺少录制身份')
        raw = quality.payload(run, q).resolve()
        roots = [Path(cfg[k]).resolve() for k in ('output', 'dagger_output')]
        if not any(raw.is_relative_to(p) and raw != p for p in roots):
            raise ValueError('录制指向空间管理目录之外，保留数据')
        archive = q.get('archive')
        if archive:
            if not re.fullmatch(r'episode\d+', archive.get('episode', '')) or Path(archive['root']).resolve() != roots[1]:
                raise ValueError('DAgger 目录与空间策略不一致，保留数据')
            expected = roots[1] / (q.get('grade') or 'pending') / archive['episode']
            if raw != expected or read(raw / 'episode.json').get('quality', {}).get('run_id') != q['run_id']:
                raise ValueError('DAgger 载荷身份或归档位置尚未确认，保留数据')
        rec = report(run, 'recording.json')
        life = read(run / 'capture_lifecycle.json')
        closed = q.get('review_ready') is True and q.get('execution', {}).get('recorder_closed') is True
        exports = [report(run, 'video_export.json'), read(run / 'dagger/labels_export.json')]
        exporting = any(r.get('status') in ACTIVE for r in exports)
        if self.controller.execution_directory and Path(self.controller.execution_directory) == run:
            exporting |= bool(self.controller.thread and self.controller.thread.is_alive())
        started = rec.get('started_unix_ns') is not None
        no_start = (not started and (
            ('started_unix_ns' in rec and rec.get('status') in ('NOT_STARTED', 'FAILED') and not any(rec.get('counts', {}).values()))
            or (life.get('never_started') is True and life.get('recorder_closed') is True)))
        failed = q.get('execution', {}).get('outcome') == 'FAILED'
        # A missing report never proves that an older recording did not start.
        state = 'busy' if not closed or exporting else 'failed_unstarted' if failed and no_start else 'reviewed' if q.get('grade') in quality.GRADES else 'needs_review'
        paths = safe_files(raw)
        # The run itself may have a managed mcap/rosbag link. Do not recurse it.
        side = []
        for p in run.rglob('*'):
            if p.is_symlink() or not p.is_file() or p.is_relative_to(raw):
                continue
            if any((run / v).is_symlink() for v in p.relative_to(run).parents if v != Path('.')):
                continue
            side.append(p)
        binary = [p for p in set(paths + side) if p.suffix.lower() in PAYLOAD]
        receipt = read(self.journals / (q['run_id'] + '.json'))
        return dict(id=q['run_id'], directory=str(run), raw=str(raw), episode=(q.get('archive') or {}).get('episode', run.name),
            grade=q.get('grade'), state=state, bytes=sum(p.stat().st_size for p in binary),
            recording_status=rec.get('status'),
            video_bytes=sum(p.stat().st_size for p in binary if p.suffix.lower() == '.mp4'),
            files=[str(p) for p in sorted(binary)], side=[str(p) for p in side], quality=q,
            release=receipt.get('state'), error=receipt.get('error'))

    def scan(self):
        rows = []
        root = Path(self.cfg['output'])
        if not root.is_dir():
            raise ValueError('部署归档目录不存在，请先在空间策略中选择实际目录：' + str(root))
        if root.is_dir():
            for run in sorted(root.glob('????-??-??/*'), reverse=True):
                if not run.is_dir():
                    continue
                try:
                    rows.append(self.inspect(run))
                except (OSError, ValueError, KeyError) as error:
                    rows.append(dict(id='', directory=str(run), episode=run.name, state='unknown', bytes=0, video_bytes=0, error=str(error)))
        ids = [r.get('id') for r in rows if r.get('id')]
        duplicate = {i for i, count in Counter(ids).items() if count > 1}
        for row in rows:
            if row.get('id') in duplicate:
                row.update(id='', state='unknown', error='录制身份重复，请核对复制的目录；未处理')
        self.last_rows = [{k: v for k, v in r.items() if k not in ('files', 'side', 'quality')} for r in rows]
        volume = next(p for p in (root, *root.parents) if p.is_dir())
        self.result.update(free_gib=shutil.disk_usage(volume).free / 1024**3)
        return rows

    def release(self, row, selected, evidence):
        """Recheck every selected file before unlinking; retain all logs/metadata."""
        run = Path(row['directory'])
        with self.controller.lock, quality.locked(run):
            if converter_active():
                raise ValueError('转换端正在使用本机原包，本次不释放')
            fresh = self.inspect(run)
            if fresh['id'] != row['id'] or fresh['state'] == 'busy':
                raise ValueError('录制状态发生变化，未清理')
            if any(name not in fresh['files'] for name in selected):
                raise ValueError('清理清单发生变化')
            for item in selected.values():
                p = Path(item['file'])
                if p.stat().st_size != item['size'] or transport.sha(p) != item['sha256']:
                    raise ValueError('清理前本机文件变化：' + str(p))
            self.journals.mkdir(parents=True, exist_ok=True)
            journal = self.journals / (row['id'] + '.json')
            previous = read(journal)
            continuing = previous.get('state') == 'verified' and previous.get('evidence') == evidence
            before = previous.get('freed_bytes', 0) if continuing else 0
            recorded_files = {**(previous.get('files', {}) if continuing else {}), **selected}
            data = dict(state='verified', directory=str(run), evidence=evidence, files=recorded_files, freed_bytes=before)
            write_json(journal, data)  # Durable evidence precedes any unlink.
            if evidence['kind'] != 'derived_playback_only':
                write_json(run / 'storage_release.json', dict(state='releasing', evidence=evidence, receipt=str(journal)))
            for item in selected.values():
                p = Path(item['file'])
                if any(v.is_symlink() for v in (p, *p.parents)):
                    raise ValueError('清理路径被替换为链接')
                p.unlink()
                data['freed_bytes'] += item['size']
                write_json(journal, data)
            data.update(state='released', finished_ns=time.time_ns())
            write_json(journal, data)
            if evidence['kind'] != 'derived_playback_only':
                write_json(run / 'storage_release.json', dict(state='released', evidence=evidence, receipt=str(journal), freed_bytes=data['freed_bytes']))
        return data['freed_bytes'] - before

    def archive(self, row):
        cfg = self.cfg
        run, raw = Path(row['directory']), Path(row['raw'])
        q = row['quality']
        if row['state'] != 'reviewed' or not raw.is_dir() or not row['bytes']:
            raise ValueError('仅已收尾、已评价的原包可以上传后释放')
        dest = Path(cfg['remote_root']) / q['grade'] / row['episode'] if q.get('archive') else Path(cfg['remote_root']) / 'deployment' / run.parent.name / (run.name + '-' + row['id'])
        manifests = []
        info = read(raw / 'episode.json')
        from .mcap_storage import digest
        units = {}
        for ref in info.get('assets', {}).values():
            if not isinstance(ref, dict) or not ref.get('path'):
                raise ValueError('共享资产引用缺失')
            if Path(ref['path']).is_absolute():
                raise ValueError('共享资产必须使用归档相对引用')
            target = (raw / ref['path']).resolve(strict=True)
            if not ref.get('sha256') or digest(target) != ref['sha256']:
                raise ValueError('共享资产校验失败：' + str(target))
            if target.is_relative_to(raw):
                continue
            if not any(p.name in ('assets', '_shared') for p in target.parents):
                raise ValueError('共享资产不在已知资产目录内')
            unit = next((p for p in (target, *target.parents) if re.fullmatch('[a-f0-9]{64}', p.name)), target if target.is_dir() else target.parent)
            units[str(unit)] = unit
        for unit in units.values():
            target = posixpath.normpath(str(dest / os.path.relpath(unit, raw)))
            manifest = transport.files(unit)
            transport.transfer(cfg, unit, target, manifest)
            manifests.append(dict(source=str(unit), destination=target, files=manifest))
        manifest = transport.files(raw)
        transport.transfer(cfg, raw, dest, manifest)
        manifests.append(dict(source=str(raw), destination=str(dest), files=manifest))
        # Extra run videos and logs are independent of the standard episode manifest.
        side = sorted(Path(p) for p in row['side'])
        if side:
            extra = [dict(path=p.relative_to(run).as_posix(), size=p.stat().st_size, sha256=transport.sha(p)) for p in side]
            extra_dest = Path(cfg['remote_root']) / '.deployment-runs' / row['id']
            transport.transfer(cfg, run, extra_dest, extra)
            manifests.append(dict(source=str(run), destination=str(extra_dest), files=extra))
        for unit in manifests:
            for item in unit['files']:
                p = Path(unit['source']) / item['path']
                if p.stat().st_size != item['size'] or transport.sha(p) != item['sha256']:
                    raise ValueError('上传核验期间本机内容变化，未释放')
        # Independently re-read remote content immediately before local deletion.
        for unit in manifests:
            transport.call(cfg, dict(operation='verify', destination=unit['destination'], files=unit['files']))
        uploaded = {str(Path(unit['source']) / item['path']): item for unit in manifests for item in unit['files']}
        selected = {p: dict(file=p, size=uploaded[p]['size'], sha256=uploaded[p]['sha256']) for p in row['files']}
        return self.release(row, selected, dict(kind='202_sha256', server={k: cfg[k] for k in ('host', 'user', 'port')}, archives=manifests))

    def resume(self, row, action='auto'):
        previous = read(self.journals / (row['id'] + '.json'))
        if previous.get('state') != 'verified':
            return None
        evidence = previous['evidence']
        allowed = {
            '202_sha256': action == 'archive' or action == 'auto' and self.cfg['auto_archive'],
            'positive_no_start_evidence': action == 'failed' or action == 'auto' and self.cfg['auto_failed'],
            'derived_playback_only': action == 'videos',
        }
        if not allowed.get(evidence['kind'], False):
            return None
        if evidence['kind'] == '202_sha256':
            server = evidence['server']
            if server != {k: self.cfg[k] for k in ('host', 'user', 'port')}:
                raise ValueError('服务器设置已改变，不释放旧上传记录')
            for unit in evidence['archives']:
                transport.call(server, dict(operation='verify', destination=unit['destination'], files=unit['files']))
        elif evidence['kind'] == 'positive_no_start_evidence' and row['state'] != 'failed_unstarted':
            raise ValueError('未开始采集的证据已变化')
        selected = {k: v for k, v in previous['files'].items() if Path(k).exists()}
        return self.release(row, selected, evidence)

    @staticmethod
    def selected(paths):
        return {p: dict(file=p, size=Path(p).stat().st_size, sha256=transport.sha(p)) for p in paths}

    def start(self, action, ids=None):
        if action not in ('scan', 'failed', 'videos', 'archive', 'auto'):
            raise ValueError('未知空间管理操作')
        if ids is not None and (not isinstance(ids, list) or len(ids) > 10000 or any(not isinstance(i, str) for i in ids)):
            raise ValueError('录制选择无效')
        with self.controller.lock, self.lock:
            if self.busy():
                raise ValueError('已有空间管理任务，请等待完成')
            # A second local consumer must not lose its source while converting.
            if action != 'scan':
                if converter_active():
                    raise ValueError('转换端正在处理本机数据，请先停止并等待转换收尾')
            self.result = dict(state='running', message='正在扫描录制占用…', freed_bytes=0, errors=[])
            def work():
                try:
                    rows = self.scan()
                    for row in rows:
                        if not row.get('id') or not row.get('bytes') or (ids is not None and row['id'] not in ids):
                            continue
                        try:
                            amount = 0
                            self.result['message'] = '正在处理 ' + row['episode']
                            resumed = self.resume(row, action) if action != 'scan' else None
                            if resumed is not None:
                                amount = resumed
                            elif row['state'] == 'failed_unstarted' and (action == 'failed' or action == 'auto' and self.cfg['auto_failed']):
                                amount = self.release(row, self.selected(row['files']), dict(kind='positive_no_start_evidence'))
                            elif action == 'archive' or action == 'auto' and self.cfg['auto_archive']:
                                if row['state'] == 'reviewed':
                                    amount = self.archive(row)
                            elif action == 'videos' and row['state'] in ('reviewed', 'failed_unstarted'):
                                # Only derived run-side MP4s, never camera media inside the raw episode.
                                if row['recording_status'] != 'COMPLETE' or not any(p.suffix.lower() in ('.mcap', '.db3') and p.stat().st_size > 0 for p in safe_files(Path(row['raw']))):
                                    raise ValueError('本机缺少可重新生成回放的原包，保留视频；请使用上传核验后释放')
                                paths = [p for p in row['files'] if p in row['side'] and Path(p).suffix.lower() == '.mp4']
                                amount = self.release(row, self.selected(paths), dict(kind='derived_playback_only'))
                            self.result['freed_bytes'] += amount
                        except Exception as error:
                            self.result['errors'].append(row['episode'] + '：' + str(error))
                    self.scan()
                    self.result.update(state='finished', message='扫描完成' if action == 'scan' else '处理完成；日志、评价与释放凭据已保留')
                except Exception as error:
                    self.result.update(state='error', message=str(error))
            self.thread = threading.Thread(target=work, name='deployment-storage', daemon=True)
            self.thread.start()
        return self.status()

    def start_monitor(self):
        def monitor():
            while not self.stop.wait(60):
                if self.enabled and not self.busy() and (self.cfg['auto_failed'] or self.cfg['auto_archive']):
                    with suppress(ValueError):
                        self.start('auto')
        self.monitor = threading.Thread(target=monitor, name='deployment-storage-monitor', daemon=True)
        self.monitor.start()
