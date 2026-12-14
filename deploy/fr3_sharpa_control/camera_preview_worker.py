"""Read-only ROS RGB subscriber for the browser preview (no device controls)."""
import base64
import json
import sys
import time

import cv2
import numpy as np

CAMERAS = (2, 0, 1)
FPS = 30
MAX_MESSAGE_BYTES = 256 * 1024 * 1024


def thumbnail(message):
    """Respect ROS encoding and row padding; resize before JPEG compression."""
    channels = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1}
    count = channels.get(message.encoding)
    if count is None or not 0 < message.width <= 8192 or not 0 < message.height <= 8192:
        raise ValueError('Unsupported preview image encoding or dimensions')
    row_bytes = message.width * count
    if (message.step < row_bytes or len(message.data) != message.step * message.height
            or len(message.data) > MAX_MESSAGE_BYTES):
        raise ValueError('Invalid preview image stride/data length')
    pixels = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
    pixels = pixels[:, :row_bytes].reshape(message.height, message.width, count)
    scale = min(320 / message.width, 240 / message.height, 1.)
    pixels = cv2.resize(pixels, (max(1, round(message.width * scale)),
                                 max(1, round(message.height * scale))))
    conversion = {'rgb8': cv2.COLOR_RGB2BGR, 'rgba8': cv2.COLOR_RGBA2BGR,
                  'bgra8': cv2.COLOR_BGRA2BGR}
    if message.encoding in conversion:
        pixels = cv2.cvtColor(pixels, conversion[message.encoding])
    ok, jpeg = cv2.imencode('.jpg', pixels, [cv2.IMWRITE_JPEG_QUALITY, 70])
    if not ok:
        raise ValueError('Preview JPEG encoding failed')
    return jpeg.tobytes()


def main():
    # Keep ROS and image dependencies out of the GUI's Python process.
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import Image

    class PreviewSubscriber(Node):
        def __init__(self):
            super().__init__('deployment_camera_preview')
            self.latest = {}
            self.last_sent = {}
            qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                             reliability=ReliabilityPolicy.BEST_EFFORT)
            self.inputs = [self.create_subscription(
                Image, f'/cam{index}/color/image_raw',
                lambda msg, index=index: self.latest.update({index: (time.monotonic(), msg)}), qos)
                for index in CAMERAS]
            self.create_timer(1 / FPS, self.flush_latest)

        def flush_latest(self):
            # No catch-up bursts when the encoder or IPC has been delayed.
            for index in CAMERAS:
                now = time.monotonic()
                if now - self.last_sent.get(index, -1.) < 1 / FPS - .001:
                    continue
                item = self.latest.pop(index, None)
                if item is None or now - item[0] > .5:
                    continue
                received, message = item
                self.last_sent[index] = now
                try:
                    report = {'camera': index, 'received': received,
                              'jpeg': base64.b64encode(thumbnail(message)).decode('ascii')}
                except (ValueError, cv2.error) as error:
                    report = {'camera': index, 'error': str(error)}
                print(json.dumps(report), flush=True)

    cv2.setNumThreads(1)
    rclpy.init()
    node = PreviewSubscriber()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException, BrokenPipeError):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(f'Camera preview failed: {error}', file=sys.stderr, flush=True)
        raise SystemExit(1)
