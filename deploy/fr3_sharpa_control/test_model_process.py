"""Restarted GUI recovers its own orphan model, never the robot or unknown service."""
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess

import pytest

from . import controller, model_process
from .model_process import RecoveredModel, previous_gui_processes


def stat(pid, birth='123', parent=1):
    fields = ['0']*22
    fields[0], fields[1], fields[19] = 'S', str(parent), birth
    return f'{pid} (model server) ' + ' '.join(fields)


@pytest.fixture
def service(tmp_path):
    root = tmp_path/'repository'
    directory = root/'.deployment/control_model_sessions/2026-12-02/17.33'
    directory.mkdir(parents=True)
    plan = dict(settings=dict(repository=str(root), mode='rtc'), commit='test-commit',
                model=dict(identity='checkpoint-identity', profile='full-delta', checkpoint=str(tmp_path/'checkpoint')),
                port=18767)
    (directory/'run.json').write_text(json.dumps(plan))
    (directory/'model.log').touch()
    proc = tmp_path/'proc'
    (proc/'net').mkdir(parents=True)
    (proc/'net/tcp').write_text('header\n0: 0100007F:494F 00000000:0000 0A 0 0 0 1000 0 12345\n')
    process = proc/'1234'
    (process/'fd').mkdir(parents=True)
    (process/'stat').write_text(stat(1234))
    (process/'cmdline').write_bytes(b'python\0-m\0deploy.fr3_sharpa_runtime.serve\0--enable-rtc\0')
    (process/'cwd').symlink_to(root, target_is_directory=True)
    (process/'environ').write_bytes(('SHARPA_MODEL_PROFILE=full-delta\0SHARPA_FULL_DELTA_PORT=18767\0'
        f'SHARPA_FULL_DELTA_CHECKPOINT={plan["model"]["checkpoint"]}\0').encode())
    for fd in ('1', '2'):
        (process/'fd'/fd).symlink_to(directory/'model.log')
    (process/'fd/3').symlink_to('socket:[12345]')
    return plan, root, proc, process, directory


def test_read_only_discovery_matches_the_previous_gui_log_and_live_socket(service):
    plan, root, proc, _, directory = service
    assert previous_gui_processes(plan, root, proc=proc) == [(1234, '123', directory)]


@pytest.mark.parametrize('change', ['module', 'checkpoint', 'port', 'log', 'record', 'socket', 'uid', 'active_gui'])
def test_discovery_refuses_unknown_changed_or_still_owned_services(service, monkeypatch, change):
    plan, root, proc, process, directory = service
    if change == 'module':
        (process/'cmdline').write_bytes(b'python\0-m\0deploy.fr3_sharpa_runtime.run\0')
    elif change in ('checkpoint', 'port'):
        (process/'environ').write_bytes((process/'environ').read_bytes().replace(
            plan['model']['checkpoint'].encode() if change == 'checkpoint' else b'18767', b'wrong'))
    elif change == 'log':
        for fd in ('1', '2'):
            (process/'fd'/fd).unlink()
            (process/'fd'/fd).symlink_to(root/'unknown.log')
    elif change == 'record':
        value = json.loads((directory/'run.json').read_text())
        value['model']['identity'] = 'other-model'
        (directory/'run.json').write_text(json.dumps(value))
    elif change == 'socket':
        (process/'fd/3').unlink()
    elif change == 'uid':
        monkeypatch.setattr(model_process.os, 'getuid', lambda: -1)
    else:
        gui = proc/'4321'
        gui.mkdir()
        (gui/'cmdline').write_bytes(b'python\0-m\0deploy.fr3_sharpa_control.ui\0')
        (process/'stat').write_text(stat(1234, parent=4321))
    assert previous_gui_processes(plan, root, proc=proc) == []


def test_pid_reuse_closes_handle_and_never_signals_new_process(service, monkeypatch):
    _, _, proc, process, directory = service
    monkeypatch.setattr(model_process.os, 'pidfd_open', lambda _pid: os.open('/dev/null', os.O_RDONLY))
    sent = []
    monkeypatch.setattr(model_process.signal, 'pidfd_send_signal', lambda fd, value: sent.append(value))
    handle = RecoveredModel(1234, '123', directory, proc=proc)
    try:
        controller.interrupt(handle)
        assert sent == [signal.SIGINT]
        (process/'stat').write_text(stat(1234, birth='456'))
        handle.send_signal(signal.SIGKILL)
        assert sent == [signal.SIGINT] and handle.poll() == 0 and handle.fd is None
    finally:
        handle.close()


def test_matching_service_is_stoppable_after_gui_restart_but_not_during_execution(service, monkeypatch):
    plan, root, _, _, directory = service
    c = controller.DeploymentController(root)
    c.plan = plan
    monkeypatch.setattr(controller, 'port_listening', lambda _: True)
    c._probe = lambda _: True
    calls = []
    class Model:
        pid = 98765
        alive = True
        def poll(self): return None if self.alive else 0
        def wait(self, timeout=None): self.alive = False; return 0
    model = Model()
    model.directory = directory
    monkeypatch.setattr(controller, 'recover_ui_model', lambda *_: model)
    monkeypatch.setattr(controller, 'interrupt', lambda value: calls.append(value))
    c._prepare_model({})
    c.model_ready = True
    assert c.snapshot()['model_owned'] and c.model_directory == directory
    c.state['running'], c.operation = True, 'execute'
    with pytest.raises(ValueError, match='先停止执行'):
        c.close_model()
    assert calls == []
    c.state['running'] = False
    c.close_model()
    assert calls == [model] and not c.snapshot()['model_running']


def test_unverified_external_model_is_never_closed(service, monkeypatch):
    plan, root, _, _, _ = service
    c = controller.DeploymentController(root)
    c.plan = plan
    c._probe = lambda _: True
    monkeypatch.setattr(controller, 'port_listening', lambda _: True)
    monkeypatch.setattr(controller, 'recover_ui_model', lambda *_: None)
    c._prepare_model({})
    c.model_ready = True
    assert not c.snapshot()['model_owned']
    with pytest.raises(ValueError, match='外部终端'):
        c.close_model()


def test_real_button_handler_keeps_correct_enabled_state():
    from .ui import HTML
    node = shutil.which('node')
    if not node:
        pytest.skip('Node required for real GUI handler')
    code = 'function renderModelStop(' + HTML.split('function renderModelStop(', 1)[1].split('async function refresh()', 1)[0]
    script = "const assert=require('node:assert/strict'),button={};const $=()=>button;\n" + code + """
renderModelStop({execution_running:false,model_owned:true,model_loading:false});
assert.equal(button.disabled,false);
renderModelStop({execution_running:true,model_owned:true,model_loading:false});
assert.equal(button.disabled,true);assert.ok(button.title.includes('停止执行'));
renderModelStop({execution_running:false,model_owned:false,model_loading:true});
assert.equal(button.disabled,false);
renderModelStop({execution_running:false,model_owned:false,model_loading:false});
assert.equal(button.disabled,true);assert.ok(button.title.includes('启动推理'));
"""
    result = subprocess.run([node, '-e', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
