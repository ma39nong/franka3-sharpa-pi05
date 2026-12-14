"""Server-side conditioning for the five-stage RECAP policy."""
from dataclasses import dataclass
import json
import os


def positive_enabled():
    value = os.environ.get("SHARPA_LORA_DELTA_RECAP_POSITIVE", "1")
    if value not in ("0", "1"):
        raise ValueError("SHARPA_LORA_DELTA_RECAP_POSITIVE must be 0 or 1")
    return value == "1"


@dataclass(frozen=True)
class RecapPrompt:
    positive: bool
    default_prompt: str

    def format(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip() or "Advantage:" in prompt:
            raise ValueError("Expected original stage instruction without Advantage:")
        return prompt.rstrip() + " Advantage: positive." if self.positive else prompt

    def __call__(self, observation):
        prompt = self.format(observation.get("prompt", self.default_prompt))
        print(json.dumps({"model_prompt": prompt}), flush=True)
        return {**observation, "prompt": prompt}
