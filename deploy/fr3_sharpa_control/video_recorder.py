"""Task-gated deployment MP4 capture. No bag, joint subscriptions or episodes."""
from fractions import Fraction
import json
from pathlib import Path
import signal
import socketserver
import threading
import time

from .export_video import CAMERAS
from .recording import write_json


class VideoSink:
    """Encode three previews and a triptych on one monotonic receipt-time axis."""
    def __init__(self, directory, *, fps=30, width=640, height=360):
        import av
        self.av = av
        self.fps, self.width, self.height = fps, width, height
        self.writers = {}
        self.latest = {name: None for name in CAMERAS.values()}
        self.origin = self.last_stamp = None
        self.last_pts = -1
        self.frames = 0
        self.seen = set()
        output = Path(directory) / 'video'
        output.mkdir(exist_ok=True)
        try:
            for name in (*self.latest, 'three_cameras'):
                path = output / (name + '.mp4')
                if path.exists():
                    raise FileExistsError(path)
                container = av.open(str(path), 'w', format='mp4', options={'movflags': '+faststart'})
                self.writers[name] = (container, None)
                stream = container.add_stream('libx264', rate=fps)
                self.writers[name] = (container, stream)
                stream.width = width * (3 if name == 'three_cameras' else 1)
                stream.height = height
                stream.pix_fmt = 'yuv420p'
                stream.codec_context.thread_count = 1
                stream.options = {'preset': 'veryfast', 'crf': '20', 'bf': '0'}
        except BaseException:
            self.close()
            raise

    def _write(self):
        import numpy as np
        panels = []
        for name, pixels in self.latest.items():
            panel = pixels if pixels is not None else np.zeros((self.height, self.width, 3), np.uint8)
            panels.append(panel)
            self._encode(name, panel)
        self._encode('three_cameras', np.concatenate(panels, axis=1))
        self.frames += 1

    def _encode(self, name, pixels):
        container, stream = self.writers[name]
        frame = self.av.VideoFrame.from_ndarray(pixels, format='rgb24')
        frame.pts, frame.time_base = self.last_pts, Fraction(1, self.fps)
        for packet in stream.encode(frame):
            container.mux(packet)

    def _update(self, topic, message):
        import numpy as np
        encoding = message.encoding.lower()
        if encoding not in ('rgb8', 'bgr8'):
            raise ValueError('Unsupported deployment video encoding: ' + message.encoding)
        pixels = np.frombuffer(bytes(message.data), np.uint8).reshape(message.height, message.step)
        pixels = pixels[:, :message.width*3].reshape(message.height, message.width, 3)
        if encoding == 'bgr8':
            pixels = pixels[:, :, ::-1]
        pixels = np.ascontiguousarray(pixels)
        name = CAMERAS[topic]
        h, w = pixels.shape[:2]
        scale = min(self.width / w, self.height / h)
        rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
        resized = self.av.VideoFrame.from_ndarray(pixels, format='rgb24').reformat(
            width=rw, height=rh, interpolation='BILINEAR').to_ndarray(format='rgb24')
        panel = np.zeros((self.height, self.width, 3), np.uint8)
        panel[(self.height-rh)//2:(self.height-rh)//2+rh,
              (self.width-rw)//2:(self.width-rw)//2+rw] = resized
        self.latest[name] = panel
        self.seen.add(name)

    def accept_batch(self, samples):
        """One bounded snapshot, one output frame; never replay an old backlog."""
        stamp = max(sample[2] for sample in samples)
        if self.last_stamp is not None and stamp < self.last_stamp:
            raise ValueError('Deployment video receipt clock moved backwards')
        for topic, message, _ in samples:
            self._update(topic, message)
        if self.origin is None:
            self.origin = stamp
        pts = round((stamp-self.origin) * self.fps / 1e9)
        if pts > self.last_pts:
            # Gaps are represented in MP4 timestamps, rather than by encoding
            # catch-up frames. A slow preview must not accelerate playback.
            self.last_pts = pts
            self._write()
        self.last_stamp = stamp

    def close(self):
        error = None
        for container, stream in self.writers.values():
            try:
                if stream is not None:
                    for packet in stream.encode():
                        container.mux(packet)
            except Exception as exc:
                error = error or exc
            finally:
                try:
                    container.close()
                except Exception as exc:
                    error = error or exc
        self.writers.clear()
        if error:
            raise error


class VideoCapture:
    def __init__(self, directory, *, clock=time.monotonic_ns, sink_factory=VideoSink):
        self.directory, self.clock, self.sink_factory = Path(directory), clock, sink_factory
        self.lock = threading.RLock()
        self.finished = threading.Event()
        self.closing = threading.Event()
        self.closed = threading.Event()
        self.pending = {}
        self.pending_ready = threading.Condition(self.lock)
        self.last_rx = {}
        self.counts = {topic: 0 for topic in CAMERAS}
        self.received_counts = dict(self.counts)
        self.superseded_counts = dict(self.counts)
        self.active = False
        self.error = None
        self.report = dict(status='PREPARED', recording_format='video', started_unix_ns=None,
                           time_axis='host_monotonic_receipt_time', topics=CAMERAS,
                           buffering='latest-frame-per-camera', nominal_fps=30,
                           slow_encoder_policy='replace_pending_frames_preserve_receipt_time')
        self.sink = self.worker = None

    def persist(self):
        with self.lock:
            report = {**self.report, 'counts': dict(self.counts),
                      'received_counts': dict(self.received_counts),
                      'superseded_counts': dict(self.superseded_counts)}
            write_json(self.directory/'recording.json', report)
            write_json(self.directory/'video_export.json', report)

    def readiness(self):
        now = self.clock()
        missing = [topic for topic in CAMERAS if topic not in self.last_rx]
        stale = [topic for topic, stamp in self.last_rx.items() if now-stamp > 200_000_000]
        return dict(ready=not (missing or stale), missing=missing, stale=stale)

    def accept(self, topic, message, stamp=None):
        with self.lock:
            stamp = self.clock() if stamp is None else stamp
            self.last_rx[topic] = stamp
            if not self.active:
                return
            self.received_counts[topic] += 1
            if topic in self.pending:
                self.superseded_counts[topic] += 1
            self.pending[topic] = (topic, message, stamp)
            self.pending_ready.notify()

    def _fail(self, error):
        self.error = self.error or str(error)
        self.report.update(status='FAILED', error=self.error)
        self.active = False
        self.finished.set()

    def _encode(self):
        next_frame = time.monotonic()
        try:
            while True:
                with self.pending_ready:
                    while not self.pending and not self.closing.is_set():
                        self.pending_ready.wait()
                    if not self.pending:
                        break
                    delay = next_frame-time.monotonic()
                    if delay > 0 and not self.closing.is_set():
                        self.pending_ready.wait(timeout=delay)
                        continue
                    samples = list(self.pending.values())
                    self.pending.clear()
                self.sink.accept_batch(samples)
                with self.lock:
                    for topic, _, _ in samples:
                        self.counts[topic] += 1
                next_frame = max(next_frame+1/30, time.monotonic())
        except Exception as error:
            with self.lock:
                self._fail(error)

    def request(self, operation):
        if operation == 'stop':
            self.close()
            return dict(status='PASS' if not self.error else 'FAIL', error=self.error, active=False)
        if operation == 'start':
            deadline = time.monotonic() + 5
            while True:
                with self.lock:
                    if self.error or self.finished.is_set():
                        raise RuntimeError(self.error or 'Video recorder already stopped')
                    if self.active:
                        return dict(status='PASS', active=True)
                    health = self.readiness()
                    if health['ready']:
                        try:
                            self.sink = self.sink_factory(self.directory)
                            self.report.update(status='RECORDING', started_unix_ns=time.time_ns())
                            self.active = True
                            self.worker = threading.Thread(target=self._encode, name='deployment-video-encode', daemon=True)
                            self.worker.start()
                            self.persist()
                        except Exception as error:
                            self._fail(error)
                            raise
                        return dict(status='PASS', active=True)
                if time.monotonic() >= deadline:
                    raise TimeoutError('Deployment video cameras not ready: ' + json.dumps(health))
                time.sleep(0.02)
        if operation == 'status':
            with self.lock:
                if self.error:
                    raise RuntimeError(self.error)
                return dict(status='PASS', active=self.active, sensor_readiness=self.readiness())
        raise ValueError('Unknown video recorder operation')

    def close(self):
        with self.lock:
            if self.closing.is_set():
                owner = False
            else:
                owner = True
                self.active = False
                self.finished.set()
                self.closing.set()
                self.pending_ready.notify_all()
        if not owner:
            self.closed.wait()
            return
        try:
            if self.worker is not None:
                self.worker.join()
            if self.sink is not None:
                try:
                    self.sink.close()
                    if self.sink.seen != set(CAMERAS.values()) or not self.sink.frames:
                        raise RuntimeError('Deployment video missing camera frames')
                except Exception as error:
                    self._fail(error)
                self.report['frames'] = self.sink.frames
            if not self.error:
                self.report['status'] = 'COMPLETE' if self.report['started_unix_ns'] else 'NOT_STARTED'
            self.report['ended_unix_ns'] = time.time_ns()
            self.persist()
        finally:
            self.closed.set()


def main(args):
    if args.check:
        import tempfile
        from types import SimpleNamespace
        import numpy as np
        with tempfile.TemporaryDirectory(prefix='sharpa-video-check-') as temporary:
            sink = VideoSink(temporary, width=64, height=64)
            try:
                message = SimpleNamespace(encoding='rgb8', height=64, width=64, step=192,
                                          data=np.zeros((64,64,3), np.uint8).tobytes())
                sink.accept_batch([(topic, message, 0) for topic in CAMERAS])
            finally:
                sink.close()
        print('Deployment MP4 encoder OK; no bag, model, ROS node or hardware started')
        return
    if args.directory is None or args.socket is None:
        raise ValueError('--directory and --socket required')
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import Image
    rclpy.init()
    node = rclpy.create_node('sharpa_deployment_video_recorder')
    capture = VideoCapture(args.directory)
    qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
    subscriptions = [node.create_subscription(Image, topic,
        lambda message, topic=topic: capture.accept(topic, message), qos) for topic in CAMERAS]

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                reply = capture.request(json.loads(self.rfile.readline(65536))['operation'])
            except Exception as error:
                reply = dict(status='FAIL', error=str(error))
            self.wfile.write(json.dumps(reply).encode() + b'\n')

    server = None
    try:
        args.socket.parent.mkdir(parents=True, exist_ok=True)
        server = socketserver.ThreadingUnixStreamServer(str(args.socket), Handler)
        args.socket.chmod(0o600)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        signal.signal(signal.SIGINT, lambda *_: capture.finished.set())
        signal.signal(signal.SIGTERM, lambda *_: capture.finished.set())
        capture.persist()
        while rclpy.ok() and not capture.finished.is_set():
            if (args.socket.parent/'stop-recording').exists():
                break
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        try:
            capture.close()
        finally:
            if server is not None:
                server.shutdown()
                server.server_close()
                args.socket.unlink(missing_ok=True)
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
