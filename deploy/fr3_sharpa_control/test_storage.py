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
    manager.cfg.update(output=str(tmp_path/'runs'), dagger_output=str(tmp_path/'dagger'))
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


def test_copied_recording_identity_does_not_select_two_directories(tmp_path):
    m,run,raw=fixture(tmp_path)
    shutil.copytree(run,run.with_name('12.01'))
    rows=m.scan()
    assert len(rows)==2 and all(r['state']=='unknown' and not r['id'] for r in rows)
    assert (raw/'data.mcap').exists()


@pytest.mark.parametrize('grade', ['A','B','C','D'])
def test_local_auto_never_releases_started_raw_recordings(tmp_path, grade):
    m,run,raw=fixture(tmp_path,grade=grade)
    m.start('auto');m.thread.join(timeout=3)
    assert (raw/'data.mcap').exists() and (run/'video/three.mp4').exists()
    row=m.inspect(run)
    with pytest.raises(ValueError,match='已开始采集'):
        m.release(row,m.selected(row['files']),dict(kind='positive_no_start_evidence'))
    assert (raw/'data.mcap').exists()


def test_deprecated_upload_settings_and_actions_cannot_reactivate(tmp_path):
    m,run,raw=fixture(tmp_path)
    m.path.parent.mkdir(parents=True)
    write_json(m.path,dict(m.cfg,host='192.168.10.202',user='user',port=22,
                          remote_root='/data/old',auto_archive=True))
    migrated=storage.StorageManager(m.controller)
    assert set(migrated.cfg)=={'output','dagger_output','auto_failed','min_free_gib'}
    with pytest.raises(ValueError,match='未知空间管理操作'):migrated.start('archive')
    assert not hasattr(migrated,'archive')
    assert (raw/'data.mcap').exists()


def test_raw_camera_mp4_cannot_be_deleted_as_derived_playback(tmp_path):
    m,run,raw=fixture(tmp_path)
    camera=raw/'camera.mp4';camera.write_bytes(b'original camera media')
    row=m.inspect(run)
    with pytest.raises(ValueError,match='原包外'):
        m.release(row,m.selected([str(camera)]),dict(kind='derived_playback_only'))
    assert camera.exists()


def test_local_no_start_cleanup_resume_after_interruption(tmp_path, monkeypatch):
    m,run,raw=fixture(tmp_path,started=False,grade=None,outcome='FAILED')
    original=Path.unlink;count=[0]
    def interrupt(p,*args,**kwargs):
        if p.suffix in storage.PAYLOAD:
            count[0]+=1
            if count[0]==2:raise OSError('interrupted')
        return original(p,*args,**kwargs)
    monkeypatch.setattr(Path,'unlink',interrupt)
    row=m.inspect(run)
    with pytest.raises(OSError):m.release(row,m.selected(row['files']),dict(kind='positive_no_start_evidence'))
    monkeypatch.setattr(Path,'unlink',original)
    assert m.resume(m.inspect(run))>0
    assert (run/'run.log').exists() and not (raw/'data.mcap').exists()
