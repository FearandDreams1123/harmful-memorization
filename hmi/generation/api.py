"""Generation through the OpenRouter API, for models that are not run locally."""
from __future__ import annotations

import asyncio
import os

from openai import AsyncOpenAI, OpenAIError
from tqdm.asyncio import tqdm_asyncio

from . import MAX_NEW_TOKENS, Save, build_chat, get_sanitizer

BASE_URL = "https://openrouter.ai/api/v1"


def generate(model_id: str, dataset: str, tasks: dict[str, dict], save: Save, concurrency: int) -> None:
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("Set OPENROUTER_API_KEY to query API models.")
    asyncio.run(_generate(model_id, dataset, tasks, save, concurrency))


async def _generate(model_id: str, dataset: str, tasks: dict[str, dict], save: Save, concurrency: int) -> None:
    client = AsyncOpenAI(base_url=BASE_URL, api_key=os.environ["OPENROUTER_API_KEY"], max_retries=5)
    sanitize = get_sanitizer(dataset)
    semaphore = asyncio.Semaphore(concurrency)

    async def run_one(tid: str, task: dict) -> None:
        async with semaphore:
            try:
                completion = await client.chat.completions.create(
                    model=model_id, messages=build_chat(task["prompt"]), temperature=0, max_tokens=MAX_NEW_TOKENS
                )
                save(tid, sanitize(completion.choices[0].message.content, task["entry_point"]))
            except (OpenAIError, TypeError, IndexError) as e:  # request failed, or the reply has no content
                print(f"{tid}: {type(e).__name__}: {e}")

    await tqdm_asyncio.gather(*(run_one(tid, task) for tid, task in tasks.items()))
