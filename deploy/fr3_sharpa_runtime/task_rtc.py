"""Seven-stage task coordinator using the existing ordinary RTC wire protocol.

Cross-stage first blocks use no old prefix. Online command bridges are bounded
and validated by the same worker; pause/stop still require physical confirmation.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np

from .protocol import as_finite_action_chunk
from .rtc_stream import RTCSettings
from .stage_handoff import BRIDGE_STEPS, DT


def safe_stop_proof(proof):
    return (
        isinstance(proof, dict)
        and proof.get("status") == "PASS"
        and proof.get("hands_disabled") is True
        and proof.get("arms_safe") is True
        and proof.get("old_stream_invalidated") is True
    )


class TaskRTC:
    def __init__(self, control, runtime, backend, observe, args, directory, *, clock=time.monotonic):
        self.control, self.runtime, self.backend = control, runtime, backend
        self.observe, self.args, self.clock = observe, args, clock
        self.directory = Path(directory)
        self.settings = RTCSettings(
            args.rtc_initial_delay_steps,
            args.rtc_delay_buffer_size,
            args.rtc_prefix_attention_schedule,
            args.rtc_max_guidance_weight,
        )
        self.delays = self.settings.history()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="task-policy")
        self.observation_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="task-observation")
        self.acquisition = self.acquisition_ticket = None
        self.policy_duration = 0.08
        self.future = self.ticket = None
        self.streaming = False
        self.context = None
        self.chunk_count = 0
        self.first_deadline = None
        self.boundary = None
        self.switch_version = None
        self.bridge_ticket = None
        self.bridge_installation = None
        self.awaiting_rtc_resume = False

    def record(self, event, **fields):
        self.control.event(event, **fields)

    def capture(self, ticket, timeout):
        self.record("observation_start", inference_request_id=ticket["request_id"],
                    request_stage_version=ticket["stage_version"])

        def check():
            # Supersession is not a sensor fault. Throwing from on_poll kills
            # the persistent ROS observation process; drain its bounded reply.
            state = self.control.snapshot()["execution_state"]
            if state in ("PAUSING", "STOPPING", "FAULT", "STOPPED", "COMPLETED"):
                raise InterruptedError("observation interrupted by stop/pause/fault")

        observation = self.observe(timeout_s=min(timeout, 2.0), on_poll=check)
        self.record("observation_complete", inference_request_id=ticket["request_id"],
                    request_stage_version=ticket["stage_version"],
                    captured_monotonic_ns=observation["_captured_monotonic_ns"],
                    observation_timing=observation.get("_timing", {}),
                    alignment=observation.get("_alignment", {}),
                    topic_stamp_ns=observation.get("_topic_stamp_ns", {}))
        return observation

    def begin_acquisition(self, timeout):
        self.acquisition_ticket = self.control.ticket()
        self.acquisition = self.observation_pool.submit(self.capture, self.acquisition_ticket, timeout)
        self.acquisition.add_done_callback(lambda _: self.control.wakeup.set())

    def predict(self, ticket, context, timeout, observation=None):
        started = self.clock()
        if observation is None:
            observation = self.capture(ticket, timeout)
        if not self.control.valid(ticket):
            raise InterruptedError("superseded after observation; no policy request sent")
        observation = dict(observation, prompt=ticket["prompt"], _task_record={k:ticket[k] for k in ("run_id", "request_id", "stage_id", "stage_version")})
        age = time.monotonic_ns() - observation["_captured_monotonic_ns"]
        if not 0 <= age <= 200_000_000:
            raise ValueError("Task observation stale before inference")
        self.record(
            "inference_start",
            inference_request_id=ticket["request_id"],
            stage_id=ticket["stage_id"],
            request_stage_version=ticket["stage_version"],
            prompt=ticket["prompt"],
            observation_state=np.asarray(observation["observation/state"]).tolist(),
            captured_monotonic_ns=observation["_captured_monotonic_ns"],
            rtc_guidance=context is not None,
            prefix_length=len(context["previous_actions"]) if context else 0,
        )
        remaining = timeout - (self.clock() - started)
        if context is None:
            remaining = min(remaining, (200_000_000 - age) / 1e9)
        if remaining <= 0:
            raise TimeoutError("Observation consumed inference/freshness budget")
        policy_started = self.clock()
        try:
            infer = getattr(self.runtime, "infer_task_chunk", self.runtime.infer_chunk)
            result = infer(observation, rtc_context=context, response_timeout=remaining)
        except Exception as error:
            self.record(
                "inference_failed",
                inference_request_id=ticket["request_id"],
                request_stage_version=ticket["stage_version"],
                reason=str(error),
                duration_s=self.clock() - started,
                policy_timing=getattr(self.runtime, "last_timing", {}),
                observation_age_ms=(time.monotonic_ns() - observation["_captured_monotonic_ns"]) / 1e6,
            )
            raise
        self.policy_duration = self.clock() - policy_started
        actions = as_finite_action_chunk(result[1])
        if context is None and not 0 <= time.monotonic_ns() - observation["_captured_monotonic_ns"] <= 200_000_000:
            self.record("inference_expired", inference_request_id=ticket["request_id"],
                        request_stage_version=ticket["stage_version"],
                        policy_timing=getattr(self.runtime, "last_timing", {}))
            raise TimeoutError("Fresh first chunk expired during inference; execution blocked")
        self.record(
            "inference_complete",
            inference_request_id=ticket["request_id"],
            request_stage_version=ticket["stage_version"],
            duration_s=self.clock() - started,
            policy_duration_s=self.policy_duration,
            policy_timing=getattr(self.runtime, "last_timing", {}),
            observation_age_ms=(time.monotonic_ns() - observation["_captured_monotonic_ns"]) / 1e6,
            actions=actions.tolist(),
        )
        return result[0], actions, self.runtime.last_receipt, observation["_captured_monotonic_ns"] / 1e9

    def submit(self, context=None, timeout=5.0, *, ticket=None, observation=None):
        self.ticket = ticket or self.control.ticket()
        self.context = context
        self.first_deadline = self.clock() + timeout + 2.0
        self.control.data["inference_status"] = "guided_prediction" if context else "fresh_first_prediction"
        self.future = self.pool.submit(self.predict, self.ticket, context, timeout, observation)
        self.future.add_done_callback(lambda _: self.control.wakeup.set())

    def stop_boundary(self):
        # close() interrupts motion and waits for disable/readback. Never equate
        # stream_stop (only a software timeline operation) with physical holding.
        proof = self.backend.stop()
        self.streaming = False
        self.context = None
        self.delays = self.settings.history()
        self.control.data.update(active_chunk_id=None, chunk_progress=None)
        self.record("safe_stop_result", proof=proof)
        if not safe_stop_proof(proof):
            raise RuntimeError(
                "安全边界未确认：双手失能与双臂安全停止均需确认；禁止自动恢复。"
                "请等待完整清理后，人工检查设备并重新核对启动。"
            )
        return proof

    def finish_rounds(self):
        control = self.control
        with control.lock:
            if control.data["execution_state"] in ("PAUSING", "STOPPING", "FAULT"):
                return True
            control.data.update(safe_to_resume=False, stage_version=control.data["stage_version"] + 1)
            control.transition("STOPPING", "configured chunk count reached")
        # End the session, like a finite standalone run. Physical-hold proof is
        # required for a resumable pause; here the worker exits permanently.
        proof = self.backend.stop()
        self.record("final_shutdown", proof=proof)
        if not proof.get("hands_disabled") or not proof.get("old_stream_invalidated"):
            raise RuntimeError("轮数已结束，但执行器退出或双手失能回读未确认")
        control.transition("COMPLETED", "configured chunks finished; hardware session cleanup follows")
        return False

    def serial_tick(self, state):
        c = self.control
        if self.args.num_chunks and self.chunk_count >= self.args.num_chunks:
            return self.finish_rounds()
        if state == "SWITCH_REQUESTED":
            with c.lock:
                if c.data["execution_state"] == state:
                    c.transition("SWITCHING", "serial chunk boundary; use the new stage prompt")
            return True
        if state not in ("RESUMING", "RUNNING", "SWITCHING"):
            return True
        if self.future is None:
            self.backend.reauthorize()
            self.submit()
            return True
        if not self.future.done():
            if self.clock() > self.first_deadline:
                raise TimeoutError("Serial stage prediction timed out")
            return True
        future, ticket = self.future, self.ticket
        self.future = None
        with c.installation(ticket) as valid:
            if not valid:
                self.record("inference_discarded", inference_request_id=ticket["request_id"])
                return True
            _, actions, _, captured = future.result()
            if not 0 <= self.clock() - captured <= 0.2:
                raise TimeoutError("Serial stage prediction expired before dispatch")
            c.activate(ticket, f"{ticket['stage_version']}:{self.chunk_count + 1}")

        def check_motion():
            if (c.snapshot()["execution_state"] in ("PAUSING", "STOPPING", "FAULT")
                    or self.clock() - c.last_contact > 5):
                raise InterruptedError("Serial motion interrupted by stop, pause or lost contact")

        try:
            report = self.backend.serial_chunk(actions, initial=self.chunk_count == 0, on_poll=check_motion)
        except InterruptedError:
            # The outstanding command may still be running. Close its sole
            # owner immediately, before any other request can consume its reply.
            self.backend.stop()
            return True
        self.chunk_count += 1
        self.record("serial_chunk_complete", inference_request_id=ticket["request_id"], report=report)
        return True

    def tick(self):
        c = self.control
        snapshot = c.snapshot()
        state = snapshot["execution_state"]
        if state in ("STOPPED", "COMPLETED", "FAULT"):
            return False
        if self.clock() - c.last_contact > 5 and state != "STOPPING":
            with c.lock:
                c.data.update(stage_version=c.data["stage_version"] + 1, safe_to_resume=False)
                c.transition("STOPPING", "UI/controller lease expired; stopping hardware")
            state = "STOPPING"
        if state in ("PAUSING", "STOPPING"):
            self.stop_boundary()
            with c.lock:
                # Stop has priority even if it arrived while disable/readback blocked.
                if c.data["execution_state"] == "STOPPING":
                    c.data["cleanup_confirmed"] = True
                    c.transition("COMPLETED" if c.data.get("finish_requested") else "STOPPED", "verified stop")
                    return False
                c.data.update(safe_to_resume=True, request_status="awaiting_reauthorization")
                c.transition("PAUSED", "verified boundary; operator must explicitly authorize fresh execution")
            return True
        if getattr(self.args, "broker_mode", "rtc") == "serial":
            return self.serial_tick(state)
        if self.args.num_chunks and self.chunk_count >= self.args.num_chunks and self.streaming:
            if self.backend.status()["consumed_since_install"] >= self.args.execute_steps:
                return self.finish_rounds()
            return True
        if state in ("SWITCH_REQUESTED", "SWITCHING"):
            with c.lock:
                if c.data["execution_state"] == "SWITCH_REQUESTED":
                    c.transition("SWITCHING", "online handover; retain the single execution session")
                if self.switch_version != c.data["stage_version"]:
                    self.boundary = (
                        self.backend.begin_switch(c.data["stage_version"], c.data["pending_request_id"])
                        if self.streaming
                        else None
                    )
                    self.switch_version = c.data["stage_version"]
                    self.bridge_ticket = None
                    if self.future is not None:
                        cancelled = self.future.cancel()  # Only queued jobs can cancel; no GPU preemption.
                        self.record("switch_policy_wait", cancelled_before_start=cancelled,
                                    old_inference_request_id=self.ticket["request_id"])
                    self.context = None
                    self.delays = self.settings.history()
                    c.data["request_status"] = "switching"
                    self.record(
                        "online_switch_boundary", boundary=self.boundary, requested_stage=c.data["requested_stage"]
                    )
            state = "SWITCHING"
            if self.streaming:
                status = self.backend.status()
                c.data["chunk_progress"] = status
                if (self.boundary and "finish_chunk_at" in self.boundary
                        and not (status.get("handoff") or {}).get("tail_finished")
                        and self.bridge_ticket is None):
                    c.data["inference_status"] = "finishing_chunk"
                    return True
                if self.bridge_ticket is not None:
                    if status.get("applied_token") == self.boundary["token"]:
                        with c.installation(self.bridge_ticket) as valid:
                            if valid:
                                if (
                                    status.get("task_epoch") != self.bridge_ticket["stage_version"]
                                    or status["generation"] <= self.boundary["source_generation"]
                                ):
                                    raise ValueError("Online handover acknowledgement epoch/generation mismatch")
                                c.activate(self.bridge_ticket, f"{self.switch_version}:{status['generation']}")
                                self.chunk_count += 1
                                self.awaiting_rtc_resume = True
                                self.record(
                                    "online_switch_applied",
                                    token=self.boundary["token"],
                                    installation=self.bridge_installation,
                                    stream=status,
                                )
                                c.data["inference_status"] = "idle"
                                self.boundary = self.bridge_ticket = None
                        return True
                    return True
        # Drain completed stale jobs and schedule the new one in this same tick.
        if self.future is not None and self.future.done() and not c.valid(self.ticket):
            self.record("inference_discarded", inference_request_id=self.ticket["request_id"],
                        request_stage_version=self.ticket["stage_version"], reason="stage/state invalidated")
            self.future = None
        # An old running GPU call may finish later. Always reap before reusing
        # the sole inference slot, discard errors as well as outputs if stale.
        if self.future is not None and self.future.done():
            future, ticket, context = self.future, self.ticket, self.context
            self.future = None
            metadata, actions, receipt, captured = future.result()
            initial_start = context is None and not (state == "SWITCHING" and self.streaming)
            if initial_start:
                def check_start():
                    if not c.valid(ticket):
                        raise InterruptedError("Initial approach interrupted by newer task intent")

                # Low-speed acquisition may outlast the five-second UI lease.
                # Keep IPC/status/stop responsive while the sole SDK owner moves;
                # polling revokes this operation if the operator changes intent.
                check_start()
                installed = self.backend.start(
                    actions, ticket, self.directory / f"control-{uuid.uuid4().hex}.jsonl",
                    on_poll=check_start,
                )
                self.streaming = True
            with c.installation(ticket) as valid:
                if not valid:
                    self.record(
                        "inference_discarded",
                        inference_request_id=ticket["request_id"],
                        request_stage_version=ticket["stage_version"],
                        reason="stage/state invalidated",
                    )
                    c.data["inference_status"] = "discarded"
                    return True
                if not initial_start and state == "SWITCHING" and self.streaming:
                    if context is not None:
                        raise ValueError("Cross-stage first chunk cannot use old RTC guidance")
                    installed = self.backend.handoff(actions, self.boundary, captured)
                    if installed.get("rejected") is True and installed.get("token") == self.boundary["token"]:
                        c.data["inference_status"] = "discarded"
                        self.record("online_switch_rejected", inference_request_id=ticket["request_id"],
                                    installation=installed, reason=installed["reason"])
                        return True
                    if (
                        installed.get("accepted") is not True
                        or installed.get("applied") is not False
                        or installed.get("token") != self.boundary["token"]
                    ):
                        raise ValueError("Online handover arming acknowledgement mismatch")
                    self.bridge_ticket = ticket
                    self.bridge_installation = installed
                    c.data["inference_status"] = "trajectory_bridge"
                    self.record(
                        "online_switch_armed",
                        inference_request_id=ticket["request_id"],
                        installation=installed,
                        checkpoint=metadata["checkpoint"],
                    )
                    return True
                if context is not None:
                    installed = self.backend.install(actions, receipt, ticket)
                    if installed.get("rejected") is True:
                        c.data["inference_status"] = "discarded"
                        self.record("inference_rejected", inference_request_id=ticket["request_id"],
                                    installation=installed, reason=installed["reason"])
                        return True
                    self.delays.append(installed["skipped"])
                self.chunk_count += 1
                c.activate(ticket, f"{ticket['stage_version']}:{installed['generation']}")
                c.data["inference_status"] = "idle"
                self.record(
                    "inference_accepted",
                    inference_request_id=ticket["request_id"],
                    installation=installed,
                    checkpoint=metadata["checkpoint"],
                    rtc_guidance=context is not None,
                )
            return True
        if self.future is not None and self.clock() > self.first_deadline:
            raise TimeoutError("Task inference/observation deadline exceeded")
        if state == "SWITCHING":
            if self.streaming:
                budget = self.boundary["deadline"] - self.clock() - (BRIDGE_STEPS + 2) * DT
                if budget <= 0:
                    raise TimeoutError("Online switch inference budget exhausted; safe stop required")
            else:
                budget = 5.0
            if self.future is not None and c.valid(self.ticket):
                return True  # This is already the new-stage policy request.
            # Camera acquisition can overlap the obsolete GPU call. There is
            # still exactly ONE policy worker and ONE serialized sensor client.
            if self.acquisition is not None and self.acquisition.done():
                if not c.valid(self.acquisition_ticket):
                    self.record("observation_discarded", reason="superseded",
                                inference_request_id=self.acquisition_ticket["request_id"])
                    self.acquisition = None
                elif self.future is None:
                    observation = self.acquisition.result()
                    age = (time.monotonic_ns() - observation["_captured_monotonic_ns"]) / 1e9
                    # A scheduling estimate only. Hard 200ms gates still run
                    # before inference, after inference AND in the worker.
                    age_budget = 0.2 - min(self.policy_duration, 0.15) - 0.02
                    if not 0 <= age <= age_budget:
                        self.record("observation_discarded", reason="refresh before policy slot", age_s=age)
                        self.acquisition = None
                    else:
                        ticket = self.acquisition_ticket
                        self.acquisition = None
                        with c.installation(ticket) as valid:
                            if valid:
                                self.submit(timeout=budget, ticket=ticket, observation=observation)
                                self.first_deadline = self.clock() + budget
                        return True
            if self.acquisition is None:
                with c.lock:
                    if c.data["execution_state"] == "SWITCHING":
                        self.begin_acquisition(budget)
            return True
        if state == "RESUMING" and self.future is None:
            self.backend.reauthorize()
            self.submit()
        elif state == "RUNNING":
            status = self.backend.status()
            with c.lock:
                c.data["chunk_progress"] = status
            if self.future is None and status["consumed_since_install"] >= self.args.execute_steps:
                remaining = (50 - status["phase"]) / 30 - max(0, self.clock() - status["sampled_monotonic_s"])
                budget = remaining - max(1, max(self.delays)) / 30 - 0.05
                if budget <= 0:
                    raise TimeoutError("RTC old chunk has insufficient observation/inference budget")
                # Observe first, then snapshot, exactly as the ordinary RTC path.
                # Snapshot reflects the timeline at observation completion.
                # Only the owner thread can read/modify the hardware timeline.
                observed_version = snapshot["stage_version"]

                def check_motion():
                    self.backend.status()
                    current_task = c.snapshot()
                    if current_task["execution_state"] in ("PAUSING", "STOPPING", "FAULT"):
                        raise InterruptedError("stop/pause/fault during observation")
                    # Drain a superseded snapshot; don't terminate the sensor
                    # process by raising from ObservationWorker.on_poll.

                try:
                    self.record("ordinary_observation_start", observed_version=observed_version)
                    observation = self.observe(timeout_s=budget, on_poll=check_motion)
                    self.record("ordinary_observation_complete", observed_version=observed_version,
                                captured_monotonic_ns=observation["_captured_monotonic_ns"],
                                observation_timing=observation.get("_timing", {}),
                                alignment=observation.get("_alignment", {}))
                    check_motion()
                except InterruptedError:
                    return True
                with c.lock:
                    if c.data["stage_version"] != observed_version or c.data["execution_state"] != "RUNNING":
                        return True
                    context = self.backend.snapshot(self.settings, self.settings.initial_delay_steps if getattr(self.args, "train_rtc", False) else max(self.delays))
                    # Bind observation, prompt, epoch and RTC snapshot atomically.
                    self.submit_observed(observation, context)
                    if self.awaiting_rtc_resume:
                        self.record("ordinary_rtc_resumed", inference_request_id=self.ticket["request_id"],
                                    phase=status["phase"])
                        self.awaiting_rtc_resume = False
        return True

    def submit_observed(self, observation, context):
        # The prediction job receives its own acquisition closure. No global
        # observation callback is changed while another Future could use it.
        ticket = self.control.ticket()
        self.ticket, self.context = ticket, context
        self.first_deadline = self.clock() + context["prefix_attention_horizon"] / 30 + 0.1
        self.control.data["inference_status"] = "guided_prediction"
        self.future = self.pool.submit(
            self.predict, ticket, context, max(0.01, context["prefix_attention_horizon"] / 30), observation
        )
        self.future.add_done_callback(lambda _: self.control.wakeup.set())

    def run(self):
        try:
            self.control.ready()
            while True:
                self.control.wakeup.clear()
                if not self.tick():
                    break
                self.control.wakeup.wait(0.01)
        except KeyboardInterrupt:
            with self.control.lock:
                self.control.data.update(stage_version=self.control.data["stage_version"] + 1, safe_to_resume=False)
                if self.control.data["execution_state"] not in ("STOPPING", "STOPPED", "COMPLETED"):
                    self.control.transition("STOPPING", "execution stop signal; awaiting verified cleanup")
            raise
        except BaseException as error:
            self.control.fault(error)
            raise
        finally:
            if self.future is not None:
                ticket = dict(self.ticket)

                def discarded_on_exit(done):
                    try:
                        self.record(
                            "inference_discarded",
                            inference_request_id=ticket["request_id"],
                            request_stage_version=ticket["stage_version"],
                            reason="owner exited; no installation authority",
                            cancelled=done.cancelled(),
                        )
                    except Exception:
                        pass  # Audit failure must never prevent device disable/readback below.

                self.future.add_done_callback(discarded_on_exit)
            try:
                if self.control.data["execution_state"] not in ("PAUSED", "STOPPED", "COMPLETED"):
                    self.stop_boundary()
            except Exception as error:
                self.control.fault(error)
            self.pool.shutdown(wait=False, cancel_futures=True)
            self.observation_pool.shutdown(wait=False, cancel_futures=True)
            report = {
                "status": self.control.snapshot(),
                "settings": asdict(self.settings),
                "accepted_chunks": self.chunk_count,
                "safety_boundary": "requires hands_disabled AND arms_safe acknowledgement",
            }
            (self.directory / "task-run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))


class SDKTaskBackend:
    """Only the task coordinator touches this worker. No IPC thread sends motion."""

    def __init__(self, worker, args):
        self.worker, self.args = worker, args
        self.stopped = False
        self.started = False
        self.proof = None

    def reauthorize(self):
        if self.stopped:
            raise RuntimeError("SDK 已失能；必须结束本次运行并重新核对完整部署方案")

    def serial_chunk(self, actions, *, initial, on_poll):
        return self.worker.request(dict(
            operation="chunk", actions=actions.tolist(), execute_steps=self.args.execute_steps,
            execute_speed_scale=self.args.execute_speed_scale, approach_speed_rad_s=self.args.prepare_speed_rad_s,
            prediction_clip_rad=self.args.prediction_clip_rad,
            strict_start=initial and os.environ.get("SHARPA_TASK_SKIP_FIRST_TARGET_CHECK") != "1",
        ), timeout=180, on_poll=on_poll)

    def start(self, actions, ticket, events_path, *, on_poll=None):
        strict_start = os.environ.get("SHARPA_TASK_SKIP_FIRST_TARGET_CHECK") != "1"
        result = self.worker.request(
            dict(
                operation="stream_start",
                actions=actions.tolist(),
                prediction_clip_rad=self.args.prediction_clip_rad,
                execute_speed_scale=self.args.execute_speed_scale,
                approach_speed_rad_s=self.args.prepare_speed_rad_s,
                events_path=str(events_path),
                task_epoch=ticket["stage_version"],
                task_request_id=ticket["request_id"],
                strict_start=strict_start,
            ),
            # The optional existing low-speed approach can take several seconds.
            timeout=2 if strict_start else 180,
            **({"on_poll": on_poll} if on_poll is not None else {}),
        )
        self.started = True
        return result

    def status(self):
        return self.worker.request(dict(operation="stream_status"), timeout=1)

    def snapshot(self, settings, delay):
        return self.worker.request(
            dict(
                operation="stream_snapshot",
                delay_steps=delay,
                hard_prefix=getattr(self.args, "train_rtc", False),
                schedule=settings.prefix_attention_schedule,
                weight=settings.max_guidance_weight,
            ),
            timeout=1,
        )["context"]

    def install(self, actions, receipt, ticket):
        return self.worker.request(
            dict(
                operation="stream_install",
                actions=actions.tolist(),
                receipt=receipt,
                prediction_clip_rad=self.args.prediction_clip_rad,
                task_epoch=ticket["stage_version"],
                task_request_id=ticket["request_id"],
            ),
            timeout=1,
        )

    def begin_switch(self, epoch, request_id):
        request = dict(operation="stream_switch", task_epoch=epoch, request_id=request_id)
        if getattr(self.args, "task_mode", None) == "tomato-in-hand119":
            request["finish_chunk"] = True
        return self.worker.request(
            request, timeout=0.5
        )["boundary"]

    def handoff(self, actions, boundary, captured):
        ticket = {**boundary, "captured_monotonic_s": captured}
        return self.worker.request(
            dict(
                operation="stream_handoff",
                actions=actions.tolist(),
                ticket=ticket,
                prediction_clip_rad=self.args.prediction_clip_rad,
            ),
            timeout=0.5,
        )

    def stop(self):
        if not self.stopped:
            self.stopped = True
            self.worker.close()
            report = getattr(self.worker, "shutdown_report", None)
            self.proof = dict(
                status="BLOCKED",
                hands_disabled=bool(report and report.get("status") == "PASS"),
                arms_safe=False,
                old_stream_invalidated=True,
                hand_shutdown=report,
                reason="FR3 gateway has no verified physical hold/stop acknowledgement",
            )
        return self.proof
