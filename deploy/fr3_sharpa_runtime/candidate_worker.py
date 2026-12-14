"""ROS publisher for unexecuted policy proposals; deliberately no device owner."""
import json
import sys
import time

from .policy_candidate import CandidatePlan, TOPIC


def make_plan(config):
    from .policy_execution import prepare_policy_actions, policy_command, install_policy_rtc
    from .sdk_direct import chunk_command_frames
    from .ros_transport import RTCCommandLimiter
    limiter = RTCCommandLimiter(config['gateway_speed']) if config.get('limited') else None
    return CandidatePlan(config,
        prepare=lambda actions: prepare_policy_actions(actions, limiter=limiter,
            max_correction_rad=config['prediction_clip_rad'])[0],
        command=lambda previous, target: policy_command(previous, target, limiter=limiter,
            arm_speed=config['gateway_speed'] if limiter is not None else None),
        frames=chunk_command_frames,
        install_rtc=lambda timeline, actions, receipt, now, previous: install_policy_rtc(
            timeline, actions, receipt, now, previous, task_epoch=timeline.task_epoch,
            arm_speed=config['gateway_speed'] if limiter is not None else None))


def main():
    import rclpy
    from std_msgs.msg import String
    from .dagger_io import OwnerCommands
    rclpy.init()
    node = rclpy.create_node('dagger_policy_candidate_recorder')
    # This process has precisely one publisher, and no hardware subscriptions.
    publisher = node.create_publisher(String, TOPIC, 60)
    commands = OwnerCommands(sys.stdin)
    plan = None
    last = None
    next_tick = time.monotonic()
    try:
        while rclpy.ok():
            for _ in range(4):
                request = commands.next()
                if request is None:
                    break
                try:
                    operation = request['operation']
                    if operation == 'close':
                        return
                    now = time.monotonic()
                    if operation == 'configure':
                        plan = make_plan(request['config'])
                    elif operation == 'enter':
                        plan.enter(request['authority'], request['seed'], now)
                    elif operation == 'leave':
                        plan.leave()
                        last = dict(valid=False,trajectory_phase='idle',error=None)
                    elif operation == 'predict':
                        ticket = plan.request(now, request['settings'],priority=request.get('priority',False))
                    elif operation == 'resume_snapshot':
                        snapshot = plan.resume_snapshot(now)
                    elif operation == 'install':
                        installed = bool(plan.install(request['actions'], request['receipt'], request['state'],
                                     request['query'], request['epoch'], now))
                    elif operation == 'failure':
                        if request['epoch'] == plan.epoch:
                            plan.fail(request['reason'], now)
                    elif operation != 'status':
                        raise ValueError('Unknown candidate operation')
                    result = dict(status='PASS', epoch=plan.epoch if plan else 0,
                                  candidate_status=last, ticket=ticket if operation=='predict' else None,
                                  snapshot=snapshot if operation=='resume_snapshot' else None,
                                  **({'installed': installed,
                                      **({} if installed else {'reason': 'candidate inactive or epoch mismatch'})}
                                     if operation == 'install' else {}))
                except Exception as error:
                    if plan is not None and plan.active and operation!='resume_snapshot':
                        plan.fail(str(error), time.monotonic())
                    result = dict(status='PASS' if operation in ('install','resume_snapshot') else 'FAIL', reason=str(error),
                                  epoch=plan.epoch if plan else 0, candidate_status=last,
                                  **({'installed': False} if operation == 'install' else {}))
                print(json.dumps(result, allow_nan=False), flush=True)
            now = time.monotonic()
            if now >= next_tick:
                if plan is not None:
                    value = plan.tick(now, node.get_clock().now().nanoseconds)
                    if value is not None:
                        message = String(); message.data = json.dumps(value, allow_nan=False)
                        publisher.publish(message)
                        last = {key:value[key] for key in ('valid','trajectory_phase','error','stamp_ns','sample_index')}
                next_tick += 1/30
                if next_tick <= now:
                    next_tick = now + 1/30  # Never burst old samples to catch up.
            rclpy.spin_once(node, timeout_sec=0)
            time.sleep(.002)
    finally:
        commands.close()
        node.destroy_node(); rclpy.shutdown()


if __name__ == '__main__':
    main()
