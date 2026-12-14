"""OpenAI client shared by the rewriting pipeline."""
from __future__ import annotations

from functools import lru_cache

from openai import OpenAI

# Model used to write, judge and reword tasks and to write unit tests (Appendix G).
REWRITE_MODEL = "gpt-5-2025-08-07"
# Model used to label logic change types (Appendix I).
CLASSIFY_MODEL = "gpt-5-mini-2025-08-07"


@lru_cache(maxsize=1)
def _client() -> OpenAI:
    return OpenAI(timeout=600, max_retries=3)  # reads OPENAI_API_KEY


def chat(messages: list[dict], model: str = REWRITE_MODEL) -> str:
    content = _client().chat.completions.create(model=model, messages=messages).choices[0].message.content
    if not content:
        raise ValueError(f"{model} returned an empty response")
    return content


def system_user(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
