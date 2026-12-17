"""Unit tests for fourth-view ROI resize alignment and ROI profile resolution."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from deploy.fr3_sharpa_runtime import interaction_crop
from deploy.fr3_sharpa_runtime import tomato_model


class _StubLocator:
    def __init__(self, detections: list[dict]):
        self._detections = detections
        self.last_timing = {}

    def predict(self, images):
        return [[dict(d) for d in self._detections] for _ in images]


def _make_obs(image: np.ndarray, stamp_ns: int = 1_000_000_000) -> dict:
    return {
        "observation/image": image,
        "observation/state": np.zeros(58, dtype=np.float32),
        "_crop_context": {"source_monotonic_ns": stamp_ns, "session": "s1"},
    }


def test_upscale_uses_inter_cubic_and_downscale_uses_inter_area():
    # High-contrast diagonal grid so INTER_CUBIC vs INTER_AREA output differs measurably.
    rng = np.random.default_rng(7)
    image = rng.integers(0, 255, size=(400, 640, 3), dtype=np.uint8)
    # Remove tomato-red pixels so the tight box comes purely from the right-hand box.
    image[:, :, 0] = np.minimum(image[:, :, 0], 100)

    # Case 1: small hand box -> crop side = 180 (< 224) -> must use INTER_CUBIC.
    cropper_small = interaction_crop.InteractionCropper(
        _StubLocator([{"label": 1, "score": 0.95, "box": [260.0, 150.0, 340.0, 230.0]}]),
        state_scale=np.ones(58, dtype=np.float32),
        roi_profile="in_hand119_right_truss_v1",
    )
    out_small = cropper_small.apply(_make_obs(image))
    x1, y1, x2, y2 = cropper_small.last["crop_box"]
    assert x2 - x1 < 224
    expected_cubic = cv2.resize(image[y1:y2, x1:x2], (224, 224), interpolation=cv2.INTER_CUBIC)
    assert np.array_equal(out_small["observation/interaction_image"], expected_cubic)

    # Case 2: right hand + nearby truss object -> crop side >= 224 -> must use INTER_AREA.
    cropper_large = interaction_crop.InteractionCropper(
        _StubLocator([
            {"label": 1, "score": 0.95, "box": [260.0, 90.0, 350.0, 175.0]},
            {"label": 3, "score": 0.95, "box": [260.0, 185.0, 350.0, 295.0]},
        ]),
        state_scale=np.ones(58, dtype=np.float32),
        roi_profile="in_hand119_right_truss_v1",
    )
    out_large = cropper_large.apply(_make_obs(image))
    x1, y1, x2, y2 = cropper_large.last["crop_box"]
    assert x2 - x1 >= 224
    expected_area = cv2.resize(image[y1:y2, x1:x2], (224, 224), interpolation=cv2.INTER_AREA)
    assert np.array_equal(out_large["observation/interaction_image"], expected_area)


def test_resolve_roi_profile_prevents_silent_fallback_to_old100(tmp_path: Path):
    stats = tmp_path / "norm_stats.json"
    stats.write_text('{"norm_stats": {}}')

    # Unknown new four-view stats with task_mode='none' must default to in_hand119_right_truss_v1.
    assert interaction_crop.resolve_roi_profile(stats, task_mode="none") == "in_hand119_right_truss_v1"
    assert interaction_crop.resolve_roi_profile(stats, task_mode="tomato-in-hand119") == "in_hand119_right_truss_v1"
    # Explicit legacy seven-stage mode still selects old100_r11.
    assert interaction_crop.resolve_roi_profile(stats, task_mode="tomato-b") == "old100_r11"

    # Legacy R11 stats hash selects old100_r11 when task_mode='none'.
    with mock.patch.object(hashlib, "sha256") as fake_sha:
        fake_sha.return_value.hexdigest.return_value = tomato_model.R11_STATS_SHA256
        assert interaction_crop.resolve_roi_profile(stats, task_mode="none") == "old100_r11"

    # Known 119 / 204 / 209 stats hashes always select in_hand119_right_truss_v1.
    for digest in tomato_model.IN_HAND_STATS_SHA256_SET:
        with mock.patch.object(hashlib, "sha256") as fake_sha:
            fake_sha.return_value.hexdigest.return_value = digest
            assert interaction_crop.resolve_roi_profile(stats, task_mode="none") == "in_hand119_right_truss_v1"


def test_crop_capabilities_matches_resolved_profile():
    r11_model = tomato_model.identify(
        tomato_model.R11_STATS_SHA256,
        tomato_model.R11_MANIFEST_SHA256,
        tomato_model.METADATA_SHA256,
    )
    assert r11_model["roi_profile"] == "old100_r11"
    cap_r11 = interaction_crop.crop_capabilities(r11_model, "abc")
    assert cap_r11["roi_revision"] == interaction_crop.InteractionCropper.revision
    assert "roi_profile" not in cap_r11

    in_hand_model = {
        "image_keys": list(tomato_model.FOUR_IMAGE_KEYS),
        "task_profile": "none",
    }
    cap_new = interaction_crop.crop_capabilities(in_hand_model, "abc", roi_profile="in_hand119_right_truss_v1")
    assert cap_new["roi_profile"] == "in_hand119_right_truss_v1"
    assert cap_new["roi_revision"] == "in_hand119_right_truss_causal_v1"
