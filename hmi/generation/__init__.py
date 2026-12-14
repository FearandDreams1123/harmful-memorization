"""Greedy solution generation for candidate models (Pass@1)."""
from __future__ import annotations

from collections.abc import Callable

from ..models import Model

Save = Callable[[str, str], None]  # called with (task_id, sanitized code) as soon as a solution is ready

# Prompt template shared by inference, SFT and PPO (Appendix F).
INSTRUCTION_PREFIX = (
    "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
)
RESPONSE_PREFIX = (
    "Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:"
)
MAX_NEW_TOKENS = 1080


def build_chat(problem: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": f"{INSTRUCTION_PREFIX}\n```\n{problem.strip()}\n```\n"},
        {"role": "assistant", "content": f"{RESPONSE_PREFIX}\n```python\n"},
    ]


def generate(
    model: Model, dataset: str, tasks: dict[str, dict], save: Save, batch_size: int = 1, tensor_parallel: int = 1
) -> None:
    """Generate one solution per task. ``save`` is not called for tasks whose API request failed."""
    if model.api:
        from .api import generate as run

        run(model.path, dataset, tasks, save, concurrency=batch_size)
    else:
        from .local import generate as run

        run(model.path, dataset, tasks, save, batch_size, tensor_parallel)


def get_sanitizer(dataset: str):
    """``sanitize(code, entrypoint)`` of the benchmark's official package."""
    if dataset == "mbppplus":
        from evalplus.sanitize import sanitize
    elif dataset == "bigcodebench":
        from bigcodebench.sanitize import sanitize
    else:
        raise ValueError(f"Unknown dataset {dataset!r}")
    return sanitize
