"""Offline checks for the server-only RECAP condition."""
import json

import pytest

from deploy.fr3_sharpa_runtime.model_profiles import MODEL_PROFILES
from deploy.fr3_sharpa_runtime.recap import RecapPrompt, positive_enabled
from deploy.fr3_sharpa_runtime.task_stages import IN_HAND_STAGES, IN_HAND_PROMPTS


def test_profile_isolated():
    profile = MODEL_PROFILES["lora-delta"]
    assert profile.extra_delta_transform and profile.supports_rtc
    assert (profile.vlm_rank, profile.expert_rank) == (16, 32)
    assert (profile.paligemma_variant, profile.action_expert_variant) == ("gemma_2b_lora", "gemma_300m_lora")
    for attr in ("default_port", "env_prefix", "trace_subdir", "config_name"):
        assert len({getattr(p, attr) for p in MODEL_PROFILES.values()}) == len(MODEL_PROFILES)


@pytest.mark.parametrize("enabled", [True, False])
def test_stage_and_fallback(enabled, capsys):
    transform = RecapPrompt(enabled, IN_HAND_PROMPTS["pickup"])
    for stage in IN_HAND_STAGES:
        raw = stage.prompt + "  \n"
        observation = {"prompt": raw}
        expected = stage.prompt + " Advantage: positive." if enabled else raw
        assert transform(observation)["prompt"] == expected
        assert observation["prompt"] == raw
        assert json.loads(capsys.readouterr().out) == {"model_prompt": expected}
    assert transform({})["prompt"] == transform({"prompt": IN_HAND_PROMPTS["pickup"]})["prompt"]
    for bad in ("", None, "Advantage: positive.", stage.prompt + " Advantage: negative."):
        with pytest.raises(ValueError):
            transform({"prompt": bad})


def test_switch(monkeypatch):
    key = "SHARPA_LORA_DELTA_RECAP_POSITIVE"
    monkeypatch.delenv(key, raising=False)
    assert positive_enabled()
    monkeypatch.setenv(key, "0")
    assert not positive_enabled()
    monkeypatch.setenv(key, "invalid")
    with pytest.raises(ValueError):
        positive_enabled()
