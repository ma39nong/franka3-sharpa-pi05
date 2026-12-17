"""Bounded online trajectory handover for manual stages and RTC updates.

The worker remains the sole 30Hz owner. A switch revokes old receipts, permits
only a bounded tail, and blends two time-aligned ABSOLUTE command trajectories.
This is a command continuity contract, not a physical stop/hold certificate.
"""

import math
import uuid

import numpy as np

from .protocol import as_finite_action_chunk
from .rtc_stream import RTCTimeline

SWITCH_MAX_SECONDS = 0.75
BRIDGE_STEPS = 6
DT = 1 / 30
HANDOFF_MAX_OBSERVATION_AGE_S = 0.240


class HandoffTrajectoryRejected(ValueError):
    """A fresh candidate is unsuitable, while its switch ticket is still valid."""


class HandoffObservationExpired(HandoffTrajectoryRejected):
    """Discard this observation, but retain the pending switch and its deadline."""


def handoff_retry_budget(boundary, now):
    """Keep the original deadline and leave room for the minimum bridge."""
    budget = boundary['deadline'] - now - (BRIDGE_STEPS + 1) * DT
    if budget <= 0:
        raise TimeoutError('Online stage switch deadline leaves no time for a fresh handover')
    return budget


def handoff_prediction_budget(boundary, captured, now):
    """Reserve one dispatch tick before the owner's authoritative age check."""
    remaining = handoff_retry_budget(boundary, now)
    age = now - captured
    if not math.isfinite(age) or age < 0:
        raise ValueError('Invalid online handover observation timestamp')
    if captured < boundary["requested_at"]:
        raise HandoffObservationExpired("Observation predates the stage request")
    fresh = HANDOFF_MAX_OBSERVATION_AGE_S - DT - age
    if fresh <= 0:
        raise HandoffObservationExpired('Online handover prediction has no dispatch-time freshness budget')
    return min(remaining, fresh)


def aligned_candidate(actions, captured, start, epoch):
    """Fractional phase preserves sensor-time alignment without rounding ahead."""
    candidate = RTCTimeline(as_finite_action_chunk(actions), start, 1.0, task_epoch=epoch)
    candidate.skipped = max(0.0, start - captured) * candidate.node_hz
    return candidate


def trajectory_metrics(commands):
    """Command-space diagnostics only: no invented acceleration/jerk limits."""
    commands = np.asarray(commands)
    groups = {"left_arm": slice(0, 7), "left_hand": slice(7, 29),
              "right_arm": slice(29, 36), "right_hand": slice(36, 58)}
    result = {}
    for name, part in groups.items():
        result[name] = {}
        for order, label in ((1, "velocity_rad_s"), (2, "acceleration_rad_s2"), (3, "jerk_rad_s3")):
            delta = np.diff(commands[:, part], n=order, axis=0) / DT**order
            result[name][label] = float(np.max(np.abs(delta))) if delta.size else 0.0
    return result


class DeceleratingSource:
    """Slow the old command clock to zero while the new observation is collected."""

    def __init__(self, curve, start, remaining):
        self.curve = curve
        self.start = start
        # Integrating the speed profile gives half the duration in source time.
        self.duration = min(BRIDGE_STEPS * DT, 2 * max(0.0, remaining))

    def source_time(self, now):
        if not math.isfinite(now):
            raise ValueError("Invalid handover clock")
        if now <= self.start or not self.duration:
            return min(now, self.start)
        u = min(1.0, (now - self.start) / self.duration)
        # Integral of 1 - smoothstep(u), with speed in [0, 1].
        return self.start + self.duration * (u - u**3 + 0.5 * u**4)

    def sample(self, now):
        return self.curve.sample(self.source_time(now))


class BlendCurve:
    """Pure time sampling, also used to supersede an already armed bridge."""

    def __init__(self, source, candidate, start, steps=BRIDGE_STEPS):
        self.source, self.candidate, self.start = source, candidate, start
        self.end = start + steps * DT

    def sample(self, now):
        if now < self.start:
            return self.source.sample(now)
        alpha = np.clip((now - self.start) / (self.end - self.start), 0.0, 1.0)
        weight = alpha**3 * (10 - 15 * alpha + 6 * alpha**2)
        if now >= self.end:
            return self.candidate.sample(now)
        return (1 - weight) * self.source.sample(now) + weight * self.candidate.sample(now)


def validate_command_step(previous, command, arm_speed):
    """Additional conservative gate; never replaces gateway or SDK checks."""
    if not math.isfinite(arm_speed) or arm_speed <= 0:
        raise ValueError("Unknown FR3 gateway speed; online handover blocked")
    delta = np.abs(np.asarray(command) - np.asarray(previous))
    arms = np.r_[delta[:7], delta[29:36]]
    if np.any(arms > arm_speed * DT + 1e-7):
        raise ValueError("Online handover exceeds live FR3 gateway per-tick speed")
    from .sdk_direct import SDK_SLEW_LIMIT_RAD

    if np.any(np.r_[delta[7:29], delta[36:]] >= SDK_SLEW_LIMIT_RAD):
        raise ValueError("Online handover exceeds existing Sharpa slew limit")


def prepare_rtc_entry(actions, skipped, last_command, arm_speed, validate_ranges, validate_transition):
    """Replace only a discontinuous entry prefix with a bounded blend.

    The endpoint stays on the original time axis. Every replaced model target
    must be in range, even if it would be skipped by the blend.
    """
    validate_ranges(actions[skipped:skipped + 1])
    try:
        validate_transition(np.stack((last_command, actions[skipped])))
    except ValueError as direct_error:
        # Keep a favorable direct entry unchanged. Start at 0.2 s and
        # give the splice up to 0.4 s if the first blend is too steep.
        for steps in range(BRIDGE_STEPS, min(12, len(actions) - skipped - 1) + 1):
            end = skipped + steps
            try:
                validate_ranges(actions[skipped:end + 1])
            except ValueError:
                break
            alpha = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)[:, None]
            weight = alpha**3 * (10 - 15 * alpha + 6 * alpha**2)
            prefix = (1 - weight) * last_command + weight * actions[end]
            prefix[-1] = actions[end]
            try:
                validate_transition(prefix)
                for previous, command in zip(prefix, prefix[1:]):
                    validate_command_step(previous, command, arm_speed)
            except ValueError:
                continue
            result = actions.copy()
            result[skipped:end + 1] = prefix
            return result, steps
        raise direct_error
    return actions, 0


class StageTimeline(RTCTimeline):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.switch = None
        self.bridge = None
        self.applied_token = None
        self.source = self.original_source = None

    def source_curve(self):
        if self.source is not None:
            return self.source
        curve = RTCTimeline(self.actions, self.installed_at, 1.0, task_epoch=self.task_epoch)
        curve.skipped = self.skipped
        return curve

    def begin_switch(self, epoch, request_id, now):
        self.status(now)  # Inspect only; bridge completion belongs to a device tick.
        if self.node_hz != 30:
            raise ValueError("Online handover requires the native 30Hz timeline")
        if type(epoch) is not int or self.task_epoch is None or epoch <= self.task_epoch:
            raise ValueError("Switch epoch must advance monotonically")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("Switch requires an operator request ID")
        deadline = self.switch["deadline"] if self.switch else now + SWITCH_MAX_SECONDS
        if deadline - now <= (BRIDGE_STEPS + 2) * DT:
            raise TimeoutError("Insufficient time left for an online switch")
        if self.bridge is not None:
            # A replacement request must also bound the superseded blend.
            self.source = DeceleratingSource(self.bridge["curve"], now, BRIDGE_STEPS * DT)
            self.bridge = None
        elif not self.switch:
            remaining = (49 - self.phase(now)) / self.node_hz
            self.source = self.original_source = DeceleratingSource(self.source_curve(), now, remaining)
        self.pending = None
        self.generation += 1
        self.task_epoch = epoch
        self.switch = dict(
            token=uuid.uuid4().hex,
            task_epoch=epoch,
            request_id=request_id,
            source_generation=self.generation,
            source_sha256=self.digest,
            requested_at=now,
            deadline=deadline,
        )
        return dict(self.switch)

    def phase(self, now):
        # Status polling must follow the bounded source clock even past the
        # original chunk end. Normal playback still faults on exhaustion.
        if self.switch:
            now = self.original_source.source_time(now)
        return super().phase(now)

    def sample(self, now):
        if self.switch and now >= self.switch["deadline"]:
            raise TimeoutError("Online stage switch deadline exceeded; stop required")
        if self.bridge is None:
            return self.source.sample(now) if self.source is not None else super().sample(now)
        bridge = self.bridge
        target = bridge["curve"].sample(now)
        if now >= bridge["curve"].end:
            candidate = bridge["candidate"]
            token = self.switch["token"]
            # Move the candidate's original time anchor; never restart its clock
            # after spending time executing the bridge.
            self._install(candidate.actions, candidate.installed_at, candidate.skipped)
            self.applied_token = token
            self.bridge = self.switch = None
            self.source = self.original_source = None
            return target
        return target

    def status(self, now):
        # Only actual device ticks call sample() and commit bridge completion.
        status = super().status(now)
        if self.switch and now >= self.switch["deadline"]:
            raise TimeoutError("Online stage switch deadline exceeded")
        return {
            **status,
            "task_epoch": self.task_epoch,
            "handoff": ({**self.switch, "state": "bridging" if self.bridge else "waiting"} if self.switch else None),
            "applied_token": self.applied_token,
            "applied_monotonic_s": getattr(self, "applied_monotonic_s", None),
        }

    def prepare_handoff(self, actions, ticket, now, next_tick, last_command, arm_speed, validate,
                        *, validate_continuation=True, limit_step=None):
        if not self.switch or self.bridge:
            raise ValueError("No pending online handover or duplicate installation")
        expected = self.switch
        if any(
            ticket.get(key) != expected[key]
            for key in ("token", "task_epoch", "request_id", "source_generation", "source_sha256")
        ):
            raise ValueError("Stale online handover token/epoch/source")
        captured = ticket.get("captured_monotonic_s")
        if (not isinstance(captured, (int, float)) or not math.isfinite(captured)
                or captured > now):
            raise ValueError("Invalid online handover observation timestamp")
        if captured < expected["requested_at"]:
            raise HandoffObservationExpired("Observation predates the stage request")
        if now - captured > HANDOFF_MAX_OBSERVATION_AGE_S:
            raise HandoffObservationExpired("Online handover observation/result is stale (>240ms)")
        start = max(now, next_tick)
        end = start + BRIDGE_STEPS * DT
        if end + DT >= expected["deadline"]:
            raise TimeoutError("New stage arrived too late for the bounded bridge")
        candidate = aligned_candidate(actions, captured, start, self.task_epoch)
        source = self.source_curve()
        # Give a larger displacement more time, within the original switch
        # deadline. The 30 Hz tick and the gateway's speed bound do not change.
        max_steps = math.ceil((expected["deadline"] - start) / DT) - 2
        rejection = "No bridge duration fits the switch deadline"
        for steps in range(BRIDGE_STEPS, max_steps + 1):
            curve = BlendCurve(source, candidate, start, steps)
            if curve.end + DT >= expected["deadline"]:
                break
            commands = [np.asarray(last_command)]
            try:
                for i in range(steps + 1):
                    target = curve.sample(start + i * DT)
                    command = limit_step(commands[-1], target) if limit_step is not None else target
                    validate_command_step(commands[-1], command, arm_speed)
                    commands.append(command)
                # A limiter may smooth intermediate ticks, but a distant candidate
                # must not be declared joined while still chasing its endpoint.
                if not np.allclose(commands[-1], target, rtol=0, atol=1e-6):
                    raise ValueError("Limited bridge cannot reach the candidate endpoint")
            except ValueError as error:
                rejection = str(error)
                continue
            break
        else:
            raise HandoffTrajectoryRejected(rejection)
        if curve.end + DT >= expected["deadline"]:
            raise HandoffTrajectoryRejected(rejection)
        bridge_command_count = len(commands)
        # Retain continuation for diagnostics. The worker can check this
        # replaceable suffix at dispatch, after any intervening RTC updates.
        for i in range(steps + 1, math.ceil(50 - candidate.skipped)):
            commands.append(candidate.sample(start + i * DT))
        continuation = np.asarray(commands[bridge_command_count - 1 :])
        if validate_continuation:
            from .sdk_direct import SDK_SLEW_LIMIT_RAD
            hand_delta = np.diff(continuation[:, np.r_[7:29, 36:58]], axis=0)
            if np.any(np.abs(hand_delta) >= SDK_SLEW_LIMIT_RAD):
                raise HandoffTrajectoryRejected("Online handover exceeds existing Sharpa slew limit")
        # Reuse the range/hand slew validator on the bridge. Callers with
        # per-frame checks can defer both checks for the replaceable suffix.
        range_commands = commands if validate_continuation else commands[:bridge_command_count]
        for offset in range(0, len(range_commands) - 1, 49):
            window = np.asarray(range_commands[offset : offset + 50])
            padded = np.repeat(window[-1][None, :], 50, axis=0)
            padded[: len(window)] = window
            try:
                validate(padded)
            except ValueError as error:
                raise HandoffTrajectoryRejected(str(error)) from error
        self.bridge = dict(start=start, candidate=candidate, curve=curve)
        arm_delta = np.diff(continuation[:, np.r_[0:7, 29:36]], axis=0)
        continuation_arm_speed = float(np.max(np.abs(arm_delta)) / DT) if arm_delta.size else 0.0
        return dict(
            accepted=True,
            applied=False,
            token=expected["token"],
            generation=self.generation,
            skipped=candidate.skipped,
            bridge_start=start,
            bridge_end=curve.end,
            bridge_steps=steps,
            observation_age_s=now - captured,
            alignment_rounding_s=0.0,
            trajectory_metrics=trajectory_metrics(commands),
            speed_validation_scope="bridge_and_entry",
            continuation_arm_speed_rad_s=continuation_arm_speed,
            continuation_exceeds_gateway_speed=continuation_arm_speed > arm_speed,
        )

    def snapshot(self, *args, **kwargs):
        if self.switch:
            raise ValueError("Ordinary RTC prefix forbidden during stage handover")
        return super().snapshot(*args, **kwargs)

    def install(self, *args, **kwargs):
        if self.switch:
            raise ValueError("Old RTC result cannot install during stage handover")
        return super().install(*args, **kwargs)

    def invalidate(self):
        self.switch = self.bridge = None
        self.source = self.original_source = None
        super().invalidate()
