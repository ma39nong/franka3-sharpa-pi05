"""Recover only a previous GUI model service after its launcher has exited."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def process_state(directory):
    value = (directory/'stat').read_text()
    fields = value[value.rfind(')')+2:].split()
    return fields[0], fields[19]  # state and kernel start-time ticks, not wall time.


def model_identity(plan):
    return (plan['settings']['repository'], plan['commit'], plan['model']['identity'],
            plan['model']['profile'], plan['port'], plan['settings']['mode'])


def has_gui_ancestor(directory, proc):
    """Leave a model belonging to a still-running GUI under that GUI's control."""
    visited = set()
    while True:
        value = (directory/'stat').read_text()
        parent = int(value[value.rfind(')')+2:].split()[1])
        if parent <= 1 or parent in visited:
            return False
        visited.add(parent)
        directory = proc/str(parent)
        try:
            words = (directory/'cmdline').read_bytes().decode().split('\0')
        except FileNotFoundError:
            return False
        if 'deploy.fr3_sharpa_control.ui' in words:
            return True


def listener_inodes(port, proc):
    result = set()
    for name in ('tcp', 'tcp6'):
        path = proc/'net'/name
        if not path.exists():
            continue
        for row in path.read_text().splitlines()[1:]:
            fields = row.split()
            if fields[3] == '0A' and int(fields[1].rsplit(':', 1)[1], 16) == port:
                result.add('socket:['+fields[9]+']')
    return result


def previous_gui_processes(plan, root, *, proc=Path('/proc')):
    """Read-only match: live socket, UID, module, cwd, model env and GUI log/run."""
    from deploy.fr3_sharpa_runtime.model_profiles import get_model_profile
    proc, root = Path(proc), Path(root).resolve()
    profile = get_model_profile(plan['model']['profile'])
    sockets = listener_inodes(plan['port'], proc)
    if not sockets:
        return []
    found = []
    for directory in proc.glob('[0-9]*'):
        try:
            if directory.stat().st_uid != os.getuid():
                continue
            words = (directory/'cmdline').read_bytes().decode().split('\0')
            if len(words) < 3 or words[1:3] != ['-m', 'deploy.fr3_sharpa_runtime.serve']:
                continue
            if has_gui_ancestor(directory, proc):
                continue
            if (directory/'cwd').resolve() != Path(plan['settings']['repository']).resolve():
                continue
            env = dict(item.split('=', 1) for item in (directory/'environ').read_bytes().decode().split('\0') if '=' in item)
            if (env.get('SHARPA_MODEL_PROFILE') != profile.name
                    or env.get(profile.port_env) != str(plan['port'])
                    or Path(env.get(profile.checkpoint_env, '')).resolve() != Path(plan['model']['checkpoint']).resolve()):
                continue
            targets = {os.readlink(fd) for fd in (directory/'fd').iterdir()}
            if not targets.intersection(sockets):
                continue
            logs = {(directory/'fd'/str(fd)).resolve() for fd in (1, 2)}
            for log in logs:
                if log.name not in ('model.log', 'run.log'):
                    continue
                try:
                    relative = log.relative_to(root/'.deployment/control_model_sessions')
                except ValueError:
                    continue
                if len(relative.parts) != 3:
                    continue
                recorded = json.loads((log.parent/'run.json').read_text())
                if model_identity(recorded) != model_identity(plan):
                    continue
                state, birth = process_state(directory)
                if state not in ('Z', 'X'):
                    found.append((int(directory.name), birth, log.parent))
                    break
        except (OSError, ValueError, KeyError, IndexError):
            continue
    return found


class RecoveredModel:
    """Popen-like lifecycle using pidfd so a reused PID is never signalled."""
    def __init__(self, pid, birth, directory, *, proc=Path('/proc')):
        self.pid, self.birth, self.directory = pid, birth, directory
        self.proc = Path(proc)
        self.fd = None
        self.fd = os.pidfd_open(pid)
        self.returncode = None
        if self.poll() is not None:
            raise ProcessLookupError('旧推理进程已退出或身份已变化')

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def poll(self):
        try:
            state, birth = process_state(self.proc/str(self.pid))
            if birth == self.birth and state not in ('Z', 'X'):
                return None
        except OSError:
            pass
        self.returncode = 0  # Non-child exit status is unavailable; liveness is known.
        self.close()
        return self.returncode

    def send_signal(self, value):
        if self.poll() is None:
            try:
                signal.pidfd_send_signal(self.fd, value)
            except ProcessLookupError:
                self.poll()

    def wait(self, timeout=None):
        deadline = None if timeout is None else time.monotonic()+timeout
        while self.poll() is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(str(self.pid), timeout)
            time.sleep(.02)
        return self.returncode

    def __del__(self):
        self.close()


def recover_ui_model(plan, root):
    candidates = previous_gui_processes(plan, root)
    if len(candidates) != 1:
        return None
    try:
        return RecoveredModel(*candidates[0])
    except (OSError, ProcessLookupError):
        return None
