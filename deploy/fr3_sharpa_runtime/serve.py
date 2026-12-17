"""Serve/check/smoke-test the selected 58D checkpoint, serving absolute joint targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import config
from .timing import TimedPolicy, timed_server_class


def main() -> None:
    parser = argparse.ArgumentParser(epilog="Shell launcher options: --model {full,lora,full-delta,lora-delta,vlm-lora-delta}, --list-models")
    parser.add_argument("--port", type=int, default=config.POLICY_PORT)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check-only", action="store_true", help="Check metadata/statistics without loading weights")
    modes.add_argument("--smoke-only", action="store_true", help="Load GPU model, infer dummy observations and exit; no hardware")
    parser.add_argument("--report", type=Path, help="Save checkpoint/smoke validation as JSON")
    parser.add_argument("--enable-rtc", action="store_true", help="Warm and enable Sharpa 58D JAX soft-prefix guidance")
    parser.add_argument("--enable-paper-rtc", action="store_true", help="Enable Paper RTC with time-indexed short references")
    parser.add_argument("--enable-train-rtc", action="store_true", help="Use trained hard-prefix conditioning (requires training record)")
    parser.add_argument("--enable-train-paper-rtc", action="store_true", help="Paper noise/normalization with trained hard-prefix conditioning")
    args = parser.parse_args()
    if args.enable_train_paper_rtc:
        if args.enable_rtc or args.enable_train_rtc or args.enable_paper_rtc:
            parser.error("Use --enable-train-paper-rtc alone")
        args.enable_train_rtc = args.enable_paper_rtc = True
    if args.enable_train_rtc:
        if args.enable_rtc or (args.enable_paper_rtc and not args.enable_train_paper_rtc):
            parser.error("Train RTC excludes soft/Paper RTC")
        args.enable_rtc = True
    if args.enable_paper_rtc:
        args.enable_rtc = True
    if args.enable_rtc and not config.MODEL_PROFILE.supports_rtc:
        parser.error("Selected model profile does not support RTC")
    from .model_loader import checkpoint_contract, build_config

    metadata = checkpoint_contract()
    recap = None
    if config.MODEL_PROFILE.name == "lora-delta":
        from .recap import RecapPrompt, positive_enabled
        from .task_stages import IN_HAND_PROMPTS
        recap = RecapPrompt(positive_enabled(), IN_HAND_PROMPTS["pickup"])
        metadata["recap_positive"] = recap.positive
    if args.enable_train_rtc and not metadata.get("train_rtc"):
        parser.error("Train RTC requires a matching training JSON with rtc_max_delay > 0")
    if args.enable_rtc and metadata.get("train_rtc") and not args.enable_train_rtc:
        parser.error("Trained RTC checkpoint requires --enable-train-rtc")
    if args.enable_paper_rtc and not metadata["paper_algorithm"]:
        parser.error("Paper RTC requires a complete matching Paper delta checkpoint")
    if args.enable_rtc and metadata["paper_algorithm"] and not args.enable_paper_rtc:
        parser.error("Paper checkpoints require --enable-paper-rtc; ordinary RTC does not support their time-indexed statistics")
    if args.enable_train_rtc and bool(metadata["paper_algorithm"]) != args.enable_train_paper_rtc:
        parser.error("Select --enable-train-paper-rtc for trained Paper, --enable-train-rtc for ordinary trained weights")
    if args.enable_rtc:
        from openpi_client import rtc
        metadata.update(rtc_supported=True, rtc_warmed_up=False, rtc_action_dim=58,
                        rtc_protocol_version=rtc.PROTOCOL_VERSION, rtc_algorithm="trained_prefix_conditioning" if args.enable_train_rtc else "soft_prefix_guidance")
        if args.enable_paper_rtc:
            from .rtc_stream import PAPER_RTC_ADAPTER
            metadata.update(rtc_input_adapter=PAPER_RTC_ADAPTER, rtc_short_prefix_warmed_up=False)
    if (metadata.get("tomato_model") or {}).get("online_roi_required"):
        import os
        from .interaction_crop import InteractionCropper, locator_identity
        _, locator_sha = locator_identity(os.environ.get("SHARPA_CROP_LOCATOR", ""))
        from .interaction_crop import crop_capabilities, resolve_roi_profile
        metadata["interaction_crop"] = crop_capabilities(
            metadata["tomato_model"], locator_sha, roi_profile=resolve_roi_profile(config.NORM_STATS)
        )
    if args.check_only:
        print(json.dumps(metadata, indent=2))
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(metadata, indent=2) + "\n")
        return
    from openpi.policies import policy_config
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    from openpi.shared import normalize
    import jax

    if not any(device.platform == "gpu" for device in jax.devices()):
        raise RuntimeError("GPU required for model loading/smoke test")
    training = build_config()
    config.validate_training_contract(training)
    stats = normalize.load(config.NORM_STATS.parent)
    print(f"Loading {config.MODEL_PROFILE.name} 58D model ({config.MODEL_PROFILE.training_action_supervision} supervision; absolute output)", flush=True)
    from .rtc_stream import canonical_prefix
    policy_options = {}
    if recap:
        from openpi import transforms
        policy_options["repack_transforms"] = transforms.Group(inputs=[recap])
    if args.enable_train_rtc:
        from .train_rtc import TrainRTCPolicy
        policy_options["policy_class"] = TrainRTCPolicy
    if args.enable_train_paper_rtc:
        from .train_paper_rtc import TrainPaperRTCPolicy
        policy_options["policy_class"] = TrainPaperRTCPolicy
    elif args.enable_paper_rtc:
        from .paper_rtc import PaperRTCPolicy
        policy_options["policy_class"] = PaperRTCPolicy
    from .task_stages import ACTION_PROMPTS, IN_HAND_PROMPTS
    if (metadata.get("tomato_model") or {}).get("task_profile") == "tomato-in-hand119":
        ACTION_PROMPTS = IN_HAND_PROMPTS
    default_prompt = ACTION_PROMPTS["pickup"] if metadata.get("tomato_model") else config.DEFAULT_PROMPT
    policy = policy_config.create_trained_policy(
        training, config.CHECKPOINT, norm_stats=stats, default_prompt=None if recap else default_prompt,
        rtc_action_repack=canonical_prefix if args.enable_rtc else None, **policy_options)
    observation = {"observation/state": np.zeros(58, dtype=np.float32), "prompt": default_prompt}
    for key in ("observation/image", "observation/left_wrist_image", "observation/right_wrist_image"):
        shape = (224, 224, 3)
        if (metadata.get("tomato_model") or {}).get("online_roi_required"):
            shape = (400, 640, 3) if key == "observation/image" else (480, 640, 3)
        observation[key] = np.zeros(shape, dtype=np.uint8)
    if (metadata.get("tomato_model") or {}).get("online_roi_required"):
        from .interaction_crop import InteractionCropper, attach_cropper
        cropper = InteractionCropper.from_environment(config.NORM_STATS)
        attach_cropper(policy, cropper)
        metadata["interaction_crop"] = crop_capabilities(
            metadata["tomato_model"], cropper.locator_sha256, roi_profile=cropper.roi_profile
        )
    if recap:
        # Exercise the missing-prompt path before checking explicit stage prompts.
        observation.pop("prompt")
    result = policy.infer(observation)
    from .protocol import as_finite_action_chunk
    actions = as_finite_action_chunk(result["actions"])
    if metadata.get("tomato_model"):
        prompt_checks = {}
        for label, prompt in ACTION_PROMPTS.items():
            sample = policy.infer({**observation, "prompt": prompt})
            actual = as_finite_action_chunk(sample["actions"])
            prompt_checks[label] = {"prompt": recap.format(prompt) if recap else prompt, "shape": list(actual.shape),
                                    "finite": bool(np.isfinite(actual).all()),
                                    "infer_ms": sample["policy_timing"]["infer_ms"]}
        metadata["tomato_prompt_smoke"] = prompt_checks
    if args.enable_rtc:
        import hashlib
        context = rtc.validate_context({
            "protocol_version": rtc.PROTOCOL_VERSION, "token": "sharpa-rtc-warmup",
            "source_number": 1, "source_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
            "previous_actions": actions, "inference_delay_steps": min(5, metadata["train_rtc"]["max_delay"]) if args.enable_train_rtc else 5,
            "prefix_attention_horizon": 25, "prefix_attention_schedule": "exp", "max_guidance_weight": 5.0})
        for _ in range(2):
            guided = policy.infer(observation, rtc_context=context)
            as_finite_action_chunk(guided["actions"])
            rtc.validate_receipt(guided.get("rtc"), context)
        if args.enable_train_rtc:
            maximum = metadata["train_rtc"]["max_delay"]
            for delay in range(maximum + 1):
                trained_context = rtc.validate_context({**context.to_dict(),
                    "token": f"train-rtc-warmup-{delay}", "inference_delay_steps": delay,
                    "prefix_attention_horizon": max(1, delay)})
                trained_result = policy.infer(observation, rtc_context=trained_context)
                actual = as_finite_action_chunk(trained_result["actions"])
                np.testing.assert_allclose(actual[:delay], actions[:delay], rtol=1e-5, atol=1e-5)
                rtc.validate_receipt(trained_result.get("rtc"), trained_context)
            metadata["rtc_warmed_prefix_lengths"] = list(range(maximum + 1))
            label = "Train Paper RTC" if args.enable_train_paper_rtc else "Train RTC"
            print(f"{label} Warmup OK: committed delays 0..{maximum}", flush=True)
        if args.enable_paper_rtc:
            for length in (35, 1):
                short_context = rtc.validate_context({**context.to_dict(),
                    "token": f"paper-rtc-warmup-{length}", "previous_actions": actions[:length],
                    "inference_delay_steps": min(5, length, metadata["train_rtc"]["max_delay"]) if args.enable_train_rtc else min(5, length), "prefix_attention_horizon": min(25, length)})
                short_result = policy.infer(observation, rtc_context=short_context)
                as_finite_action_chunk(short_result["actions"])
                rtc.validate_receipt(short_result.get("rtc"), short_context)
            metadata.update(rtc_short_prefix_warmed_up=True, rtc_smoke_prefix_lengths=[50, 35, 1])
            print("Paper RTC short-prefix Warmup OK: K=50/35/1 -> actions=(50, 58)", flush=True)
        metadata.update(rtc_warmed_up=True, rtc_smoke_action_shape=[50, 58],
                        rtc_warm_infer_ms=guided["policy_timing"]["infer_ms"])
        print(f"RTC guided Warmup OK: 58D, {metadata['rtc_warm_infer_ms']:.1f} ms warmed model sampling", flush=True)
    metadata.update(warmed_up=True, smoke_action_shape=list(actions.shape), smoke_finite=True)
    print(f"Warmup OK: actions=(50, 58), {config.MODEL_PROFILE.name}, absolute, 30 Hz", flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(metadata, indent=2) + "\n")
    if args.smoke_only:
        return
    timed_server_class(WebsocketPolicyServer)(TimedPolicy(policy), host="127.0.0.1", port=args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    main()
