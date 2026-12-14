"""Shared, on-demand preview process and latest-frame HTTP transport.

Only this worker's process group is owned here. No camera/recorder/control API
is called, including during failure, last-viewer cleanup and GUI shutdown.
"""
import base64
from contextlib import suppress
import json
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import threading
import time

CAMERAS = (2, 0, 1)
STALE_S = 2.
MAX_LINE_BYTES = 256 * 1024


class CameraPreview:
    def __init__(self, root, *, command=None):
        self.root = Path(root)
        self.command = command or ['bash', str(Path(__file__).with_name('camera_preview.sh'))]
        self.condition = threading.Condition()
        self.process = None
        self.last_process = None
        self.closed = False
        self.ended = False
        self.viewers = set()
        self.frames = {}
        self.sequence = 0
        self.errors = {}
        self.error = ''

    def _start(self):
        # Called under condition. stdout is continuously drained, never queued.
        self.frames.clear()
        self.errors.clear()
        self.error = ''
        self.ended = False
        self.process = subprocess.Popen(self.command, cwd=self.root, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        start_new_session=True)
        process = self.process
        self.last_process = process
        threading.Thread(target=self._read, args=(process,), daemon=True).start()
        threading.Thread(target=self._read_errors, args=(process,), daemon=True).start()

    def acquire(self):
        with self.condition:
            if self.closed:
                raise RuntimeError('相机预览服务已关闭')
            if self.process is None:
                try:
                    self._start()
                except OSError as error:
                    self.error = f'无法启动相机预览：{error}'
                    raise RuntimeError(self.error) from error
            if self.ended or self.process.poll() is not None:
                raise RuntimeError(self.error or '相机预览进程已退出，等待重新连接')
            viewer = object()
            self.viewers.add(viewer)
            return viewer

    def release(self, viewer):
        with self.condition:
            self.viewers.discard(viewer)
            if self.viewers:
                return
            process, self.process = self.process, None
            self.frames.clear()
            self.condition.notify_all()
        self._stop(process)

    @staticmethod
    def _stop(process):
        if process is None:
            return
        # The shell/pixi wrappers and their child belong to this preview only.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=2)
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=2)

    def close(self):
        with self.condition:
            self.closed = True
            process, self.process = self.process, None
            self.frames.clear()
            self.condition.notify_all()
        self._stop(process)

    def _read_errors(self, process):
        try:
            while line := process.stderr.readline(4096):
                detail = line.decode('utf-8', errors='replace').strip()
                if detail:
                    with self.condition:
                        if self.last_process is process:
                            self.error = detail[-1000:]
        finally:
            process.stderr.close()

    def _read(self, process):
        try:
            while line := process.stdout.readline(MAX_LINE_BYTES + 1):
                if len(line) > MAX_LINE_BYTES:
                    raise ValueError('相机预览进程返回过大的消息')
                # pixi/ROS may print a startup line; only our JSON is protocol.
                if not line.startswith(b'{'):
                    continue
                report = json.loads(line)
                camera = report['camera']
                if camera not in CAMERAS:
                    raise ValueError('Invalid preview camera')
                with self.condition:
                    if self.process is not process:
                        return
                    if 'error' in report:
                        self.errors[camera] = str(report['error'])[:500]
                        self.frames.pop(camera, None)
                    else:
                        jpeg = base64.b64decode(report['jpeg'], validate=True)
                        received = float(report['received'])
                        if not jpeg.startswith(b'\xff\xd8') or not 0 <= time.monotonic() - received <= .5:
                            continue
                        self.sequence += 1
                        self.frames[camera] = (self.sequence, received, jpeg)
                        self.errors.pop(camera, None)
                    self.condition.notify_all()
        except (OSError, ValueError, KeyError, TypeError) as error:
            with self.condition:
                if self.process is process:
                    self.error = str(error)[:1000]
        finally:
            process.stdout.close()
            with self.condition:
                if self.process is process:
                    self.ended = True
                    self.condition.notify_all()

    def status(self):
        with self.condition:
            running = bool(self.process and self.process.poll() is None and not self.ended)
            cameras = {}
            for camera in CAMERAS:
                frame = self.frames.get(camera)
                age = time.monotonic() - frame[1] if frame else None
                cameras[str(camera)] = {'ready': running and age is not None and age <= STALE_S,
                                        'age_s': age, 'error': self.errors.get(camera, '')}
            return {'running': running, 'error': self.error if not running else '',
                    'viewers': len(self.viewers), 'cameras': cameras}

    def latest(self, camera, after, viewer, timeout=.2):
        with self.condition:
            def changed():
                frame = self.frames.get(camera)
                return (self.closed or viewer not in self.viewers or self.ended
                        or frame is not None and frame[0] != after)
            self.condition.wait_for(changed, timeout=timeout)
            frame = self.frames.get(camera)
            if frame and frame[0] != after and time.monotonic() - frame[1] <= STALE_S:
                return frame
            return None

    def active(self, viewer):
        with self.condition:
            return bool(not self.closed and viewer in self.viewers and self.process
                        and self.process.poll() is None and not self.ended)

    def next_frames(self, after, viewer):
        with self.condition:
            def changed():
                return (self.closed or viewer not in self.viewers or self.ended
                        or any(frame[0] != after.get(camera) and time.monotonic() - frame[1] <= STALE_S
                               for camera, frame in self.frames.items()))
            self.condition.wait_for(changed, timeout=.2)
            now = time.monotonic()
            return [(camera, *frame) for camera, frame in self.frames.items()
                    if frame[0] != after.get(camera) and now - frame[1] <= STALE_S]

    def stream(self, handler):
        """Own all errors after headers; a cancelled MJPEG is not a JSON error."""
        try:
            viewer = self.acquire()
        except RuntimeError as error:
            handler.send(503, {'error': str(error)})
            return
        try:
            handler.connection.settimeout(1.)
            handler.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 32768)
            handler.send_response(200)
            handler.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            handler.send_header('Cache-Control', 'no-store')
            handler.send_header('X-Content-Type-Options', 'nosniff')
            handler.send_header('Connection', 'close')
            handler.end_headers()
            sequences = {}
            while self.active(viewer):
                # Detect disconnect even when there have never been any frames.
                readable, _, _ = select.select([handler.connection], [], [], 0)
                if readable and not handler.connection.recv(1, socket.MSG_PEEK):
                    break
                for camera, sequence, _, jpeg in self.next_frames(sequences, viewer):
                    sequences[camera] = sequence
                    header = (f'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n'
                              f'X-Camera: {camera}\r\nX-Sequence: {sequence}\r\n\r\n').encode('ascii')
                    handler.wfile.write(header + jpeg + b'\r\n')
                    handler.wfile.flush()
        except (OSError, ValueError):
            pass
        finally:
            handler.close_connection = True
            self.release(viewer)
