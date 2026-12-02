"""DAgger-only bounded V4 target projection before the existing ROS validator.

Only generated targets are projected. Original keypoint stamps, schema checks,
freshness checks and the downstream motion owner's limits/slew remain in force.
"""
from dataclasses import replace
import math

from .protocol import SHARPA_JOINT_NAMES
from .sdk_direct import DEFAULT_PREDICTION_CLIP_RAD


def project_target(names, positions, limits):
    if tuple(names) != SHARPA_JOINT_NAMES or len(positions) != 22 or len(limits) != 22:
        raise ValueError('Invalid V4 hand target schema')
    projected, corrections = [], []
    for name, value, bounds in zip(names, positions, limits):
        value = float(value)
        lower, upper = map(float, bounds)
        if not all(math.isfinite(v) for v in (value, lower, upper)) or lower > upper:
            raise ValueError('Nonfinite/invalid V4 hand target or limits: ' + name)
        target = min(upper, max(lower, value))
        difference = abs(target - value)
        if difference > DEFAULT_PREDICTION_CLIP_RAD:
            raise ValueError(f'V4 {name} requires {difference:.6f} rad correction; '
                             f'allowance {DEFAULT_PREDICTION_CLIP_RAD:.6f} rad')
        projected.append(target)
        if difference:
            corrections.append(dict(joint=name, original_rad=value, target_rad=target,
                                    correction_rad=difference))
    return tuple(projected), corrections


class BoundedRetargeter:
    def __init__(self, inner, schema, warn):
        if tuple(schema.names) != SHARPA_JOINT_NAMES:
            raise ValueError('DAgger and Sharpa hand joint schemas differ')
        self.inner, self.schema, self.warn = inner, schema, warn

    def retarget(self, frame):
        action = self.inner.retarget(frame)
        positions, corrections = project_target(action.features['joint_names'],
                                                action.features['joint_position'], self.schema.limits)
        if corrections:
            side = getattr(frame.side, 'value', frame.side)
            self.warn(f'{side} V4 target projected to existing hand limits: {corrections}')
        # Preserve source timestamp, sequence, side and the original action.
        return replace(action, features={**action.features, 'joint_position': positions})

    def close(self):
        self.inner.close()


def main():
    import rclpy
    from manus_sharpa_teleop.retarget_node import RetargetNode
    from litchi_hardware.hardware.sharpa.schema import SHARPA_WAVE_JOINT_SCHEMA

    rclpy.init()
    node = None
    try:
        node = RetargetNode()
        node._retargeter = BoundedRetargeter(node._retargeter, SHARPA_WAVE_JOINT_SCHEMA,
                                           node._warn_throttled)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
