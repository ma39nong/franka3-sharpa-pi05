import json
from pathlib import Path
import shutil
import threading
from types import SimpleNamespace

import pytest

from . import storage
from .recording import write_json


def fixture(tmp_path, *, started=True, grade='A', outcome='FINISHED'):
    c = SimpleNamespace(root=tmp_path, lock=threading.RLock(), thread=None, execution_directory=None,
                        home_thread=None, export_threads=[])
    manager = storage.StorageManager(c)
    manager.cfg.update(output=str(tmp_path/'runs'), dagger_output=str(tmp_path/'dagger'), remote_root=str(tmp_path/'remote'))
    run = tmp_path/'runs/2026-12-03/12.00';run.mkdir(parents=True)
    raw = run/'mcap';raw.mkdir()
    (raw/'data.mcap').write_bytes(b'actual sensor data')
    write_json(raw/'episode.json', dict(assets={}))
    (run/'run.log').write_text('hardware diagnosis\n')
    (run/'video').mkdir();(run/'video/three.mp4').write_bytes(b'playback')
    q = dict(run_id='test-run', recording_format='mcap', grade=grade, review_ready=True,
             execution=dict(outcome=outcome, recorder_closed=True), archive=None)
    write_json(run/'data_quality.json',q)
    rec = dict(started_unix_ns=None,status='COMPLETE' if started else 'NOT_STARTED',counts={} if not started else {'rgb':3})
    if started:rec['started_unix_ns']=123
    write_json(run/'recording.json',rec)
    return manager,run,raw


def remote(monkeypatch,manager,tmp_path):
    copies={}
    def verify(cfg,request):
        target=copies[request['destination']]
        assert storage.transport.files(target)==request['files']
        return dict(status='verified')
    def transfer(cfg,source,destination,manifest):
        key=str(destination);target=tmp_path/'copies'/str(len(copies))
        target.mkdir(parents=True)
        for item in manifest:
            p=target/item['path'];p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(Path(source)/item['path'],p)
        copies[key]=target
        return verify(cfg,dict(destination=key,files=manifest))
    monkeypatch.setattr(storage.transport,'transfer',transfer)
    monkeypatch.setattr(storage.transport,'call',verify)
    return copies,verify


def test_only_positive_no_start_failure_can_be_discarded(tmp_path):
    m,run,raw=fixture(tmp_path,started=False,grade=None,outcome='FAILED')
    row=m.inspect(run);assert row['state']=='failed_unstarted'
    amount=m.release(row,m.selected(row['files']),dict(kind='positive_no_start_evidence'))
    assert amount>0 and not (raw/'data.mcap').exists()
    assert (run/'run.log').exists() and (raw/'episode.json').exists()
    assert json.loads((m.journals/'test-run.json').read_text())['state']=='released'


def test_missing_report_is_not_no_start_evidence(tmp_path):
    m,run,raw=fixture(tmp_path,started=False,grade=None,outcome='FAILED')
    (run/'recording.json').unlink()
    assert m.inspect(run)['state']=='needs_review'
    write_json(run/'capture_lifecycle.json',dict(never_started=True,recorder_closed=True))
    assert m.inspect(run)['state']=='failed_unstarted'


def test_opened_gate_overrides_no_start_marker(tmp_path):
    m,run,raw=fixture(tmp_path,started=True,grade=None,outcome='FAILED')
    write_json(run/'capture_lifecycle.json',dict(never_started=True,recorder_closed=True))
    assert m.inspect(run)['state']=='needs_review'


@pytest.mark.parametrize('grade',['A','B','C','D'])
def test_all_grades_uploaded_verified_then_binary_only_released(tmp_path,monkeypatch,grade):
    m,run,raw=fixture(tmp_path,grade=grade)
    copies,_=remote(monkeypatch,m,tmp_path)
    amount=m.archive(m.inspect(run))
    assert amount>0 and not (raw/'data.mcap').exists() and not (run/'video/three.mp4').exists()
    assert (raw/'episode.json').is_file() and (run/'run.log').is_file()
    assert any((p/'data.mcap').exists() for p in copies.values())


def test_connection_or_remote_corruption_never_deletes(tmp_path,monkeypatch):
    m,run,raw=fixture(tmp_path)
    def fail(*a,**kw):raise OSError('202 disconnected')
    monkeypatch.setattr(storage.transport,'transfer',fail)
    with pytest.raises(OSError):m.archive(m.inspect(run))
    assert (raw/'data.mcap').exists() and (run/'video/three.mp4').exists()
    copies,verify=remote(monkeypatch,m,tmp_path)
    def corrupt(cfg,request):
        for p in copies.values():
            if (p/'data.mcap').exists():(p/'data.mcap').write_bytes(b'bad')
        return verify(cfg,request)
    monkeypatch.setattr(storage.transport,'call',corrupt)
    with pytest.raises(AssertionError):m.archive(m.inspect(run))
    assert (raw/'data.mcap').exists()


def test_local_change_during_remote_readback_never_deletes(tmp_path,monkeypatch):
    m,run,raw=fixture(tmp_path)
    _,verify=remote(monkeypatch,m,tmp_path)
    def mutate(cfg,request):
        result=verify(cfg,request);(raw/'data.mcap').write_bytes(b'changed later');return result
    monkeypatch.setattr(storage.transport,'call',mutate)
    with pytest.raises(ValueError,match='本机文件变化'):m.archive(m.inspect(run))
    assert (raw/'data.mcap').read_bytes()==b'changed later'


def test_exporting_active_and_symlink_escape_are_protected(tmp_path):
    m,run,raw=fixture(tmp_path)
    write_json(run/'video_export.json',dict(status='EXPORTING'))
    assert m.inspect(run)['state']=='busy'
    (run/'video_export.json').unlink()
    m.controller.execution_directory=run;m.controller.thread=SimpleNamespace(is_alive=lambda:True)
    assert m.inspect(run)['state']=='busy'
    m.controller.thread=None
    (raw/'link').symlink_to(tmp_path/'private')
    with pytest.raises(ValueError,match='链接'):m.inspect(run)


def test_low_disk_blocks_recording_but_not_unrecorded_execution(tmp_path,monkeypatch):
    m,run,raw=fixture(tmp_path)
    monkeypatch.setattr(storage.shutil,'disk_usage',lambda p:SimpleNamespace(free=1024**3))
    with pytest.raises(ValueError,match='空间仅'):m.guard_start(dict(settings=dict(record=True,output=str(run))))
    m.guard_start(dict(settings=dict(record=False,output=str(run))))


def test_interrupted_release_can_resume_after_fresh_remote_verification(tmp_path,monkeypatch):
    m,run,raw=fixture(tmp_path);copies,verify=remote(monkeypatch,m,tmp_path)
    original=Path.unlink;calls=[0]
    def interrupt(p,*args,**kw):
        if p.suffix in storage.PAYLOAD:
            calls[0]+=1
            if calls[0]==2:raise OSError('interrupted')
        return original(p,*args,**kw)
    monkeypatch.setattr(Path,'unlink',interrupt)
    with pytest.raises(OSError):m.archive(m.inspect(run))
    monkeypatch.setattr(Path,'unlink',original)
    row=m.inspect(run);assert m.resume(row)>0
    assert not (raw/'data.mcap').exists() and not (run/'video/three.mp4').exists()


def test_shared_asset_verified_and_copied_without_local_deletion(tmp_path,monkeypatch):
    m,run,raw=fixture(tmp_path);copies,_=remote(monkeypatch,m,tmp_path)
    shared=tmp_path/'runs/_shared'/('a'*64);shared.mkdir(parents=True)
    (shared/'devices.yaml').write_text('device: franka-sharpa')
    from .mcap_storage import digest
    import os
    write_json(raw/'episode.json',dict(assets=dict(devices_ref=dict(path=os.path.relpath(shared/'devices.yaml',raw),sha256=digest(shared/'devices.yaml')))))
    m.archive(m.inspect(run))
    assert (shared/'devices.yaml').exists() and any((p/'devices.yaml').exists() for p in copies.values())


def test_remote_protocol_verifies_publication_and_rejects_overwrite(tmp_path):
    import subprocess,sys
    source=tmp_path/'source';source.mkdir();(source/'data.mcap').write_bytes(b'original')
    manifest=storage.transport.files(source);dest=tmp_path/'server/A/episode7'
    def call(operation):
        return subprocess.run([sys.executable,'-c',storage.transport.REMOTE],
            input=json.dumps(dict(operation=operation,destination=str(dest),files=manifest)),
            capture_output=True,text=True)
    p=call('prepare');assert p.returncode==0,p.stderr
    stage=Path(json.loads(p.stdout)['stage']);shutil.copyfile(source/'data.mcap',stage/'data.mcap')
    assert call('commit').returncode==0 and call('verify').returncode==0
    assert not stage.exists() and (dest/'data.mcap').read_bytes()==b'original'
    (dest/'data.mcap').write_bytes(b'another recording')
    assert call('prepare').returncode!=0
    assert (dest/'data.mcap').read_bytes()==b'another recording'


def test_dagger_upload_keeps_episode_name_and_validates_link_identity(tmp_path,monkeypatch):
    m,run,raw=fixture(tmp_path);copies,_=remote(monkeypatch,m,tmp_path)
    target=Path(m.cfg['dagger_output'])/'A/episode7';target.parent.mkdir(parents=True)
    raw.rename(target);raw.symlink_to(target,target_is_directory=True)
    q=json.loads((run/'data_quality.json').read_text())
    q['archive']=dict(layout='bag-episode-v1',root=m.cfg['dagger_output'],episode='episode7')
    write_json(run/'data_quality.json',q);write_json(target/'episode.json',dict(assets={},quality=q))
    m.archive(m.inspect(run))
    assert str(Path(m.cfg['remote_root'])/'A/episode7') in copies
    assert not (target/'data.mcap').exists() and raw.is_symlink()


def test_video_cleanup_does_not_resume_raw_archive_release(tmp_path):
    m,run,raw=fixture(tmp_path)
    m.journals.mkdir(parents=True);write_json(m.journals/'test-run.json',dict(state='verified',files={},evidence=dict(kind='202_sha256')))
    assert m.resume(m.inspect(run),'videos') is None
    assert (raw/'data.mcap').exists()


def test_http_scan_and_csrf_protection_without_enabling_automatic_cleanup(tmp_path):
    import urllib.request,urllib.error
    from .ui import server_for
    root=tmp_path/'repo';root.mkdir()
    server=server_for(root,port=0)
    worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
    base='http://127.0.0.1:'+str(server.server_port)
    try:
        m,run,raw=fixture(tmp_path/'sample')
        server.controller.storage.cfg=m.cfg
        with urllib.request.urlopen(base+'/api/info') as response:token=json.load(response)['token']
        request=urllib.request.Request(base+'/api/storage-run',data=json.dumps(dict(action='scan')).encode(),headers={'Content-Type':'application/json'})
        with pytest.raises(urllib.error.HTTPError) as error:urllib.request.urlopen(request)
        assert error.value.code==403
        request.add_header('X-Control-Token',token)
        with urllib.request.urlopen(request) as response:assert json.load(response)['job']['state'] in ('running','finished')
        server.controller.storage.thread.join(timeout=3)
        with urllib.request.urlopen(base+'/api/storage-status') as response:status=json.load(response)
        assert status['rows'][0]['bytes']>0 and status['enabled'] is False
        assert (raw/'data.mcap').exists() and not server.controller.storage.path.exists()
    finally:
        server.controller.storage.stop.set();server.shutdown();server.server_close();worker.join(timeout=3)


def test_auto_preserves_started_but_unreviewed_failure(tmp_path):
    m,run,raw=fixture(tmp_path,grade=None,outcome='FAILED')
    m.start('auto');m.thread.join(timeout=3)
    assert m.result['state']=='finished' and not m.result['errors']
    assert (raw/'data.mcap').exists()


def test_playback_cleanup_keeps_source_and_review_available(tmp_path):
    m,run,raw=fixture(tmp_path)
    m.start('videos',['test-run']);m.thread.join(timeout=3)
    assert m.result['state']=='finished' and not m.result['errors']
    assert (raw/'data.mcap').exists() and not (run/'video/three.mp4').exists()
    assert not (run/'storage_release.json').exists()


def test_converter_starting_during_upload_prevents_release(tmp_path,monkeypatch):
    m,run,raw=fixture(tmp_path);remote(monkeypatch,m,tmp_path)
    monkeypatch.setattr(storage,'converter_active',lambda:True)
    with pytest.raises(ValueError,match='转换端'):m.archive(m.inspect(run))
    assert (raw/'data.mcap').exists()


def test_copied_recording_identity_does_not_select_two_directories(tmp_path):
    m,run,raw=fixture(tmp_path)
    shutil.copytree(run,run.with_name('12.01'))
    rows=m.scan()
    assert len(rows)==2 and all(r['state']=='unknown' and not r['id'] for r in rows)
    assert (raw/'data.mcap').exists()
