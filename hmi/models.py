"""Models evaluated in the paper (Section 4.2)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    path: str            # Hugging Face id, local checkpoint, or OpenRouter id if ``api``
    api: bool = False


_SIZES = ("0.5B", "1.5B", "3B", "7B", "14B", "32B")

QWEN_INSTRUCT = [f"qwen-2.5-{s.lower()}-instruct" for s in _SIZES]
QWEN_CODER = [f"qwen-2.5-coder-{s.lower()}-instruct" for s in _SIZES]
LLAMA = ["llama-3.1-8b-instruct", "llama-3.1-70b-instruct", "llama-4-scout", "llama-4-maverick"]

MODELS: dict[str, Model] = {
    **{f"qwen-2.5-{s.lower()}-instruct": Model(f"Qwen/Qwen2.5-{s}-Instruct") for s in _SIZES},
    **{f"qwen-2.5-coder-{s.lower()}-instruct": Model(f"Qwen/Qwen2.5-Coder-{s}-Instruct") for s in _SIZES},
    "llama-3.1-8b-instruct": Model("meta-llama/Llama-3.1-8B-Instruct"),
    # Queried through OpenRouter (set OPENROUTER_API_KEY).
    "llama-3.1-70b-instruct": Model("meta-llama/llama-3.1-70b-instruct", api=True),
    "llama-4-scout": Model("meta-llama/llama-4-scout", api=True),
    "llama-4-maverick": Model("meta-llama/llama-4-maverick", api=True),
    # Base models that SFT and PPO start from (Section 3.2, Appendix E).
    "qwen-2.5-7b": Model("Qwen/Qwen2.5-7B"),
    "qwen-2.5-coder-7b": Model("Qwen/Qwen2.5-Coder-7B"),
    "llama-3.1-8b": Model("meta-llama/Llama-3.1-8B"),
}


def resolve(name: str, model_path: str | None = None) -> Model:
    """Look up a paper model, or describe a custom one (e.g. a merged SFT/PPO checkpoint)."""
    if model_path:
        return Model(model_path)
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}. Pass --model-path, or use one of: {', '.join(MODELS)}")
    return MODELS[name]
