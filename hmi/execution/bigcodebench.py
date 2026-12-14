"""BigCodeBench execution, using the sandbox shipped with the official package."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed

from bigcodebench.eval import PASS, untrusted_check
from tqdm import tqdm

STARTER_MARKER = "You should write self-contained code starting with:"
_MEMORY_LIMIT_MB = 30 * 1024
_STACK_LIMIT_MB = 10


def starter_code(prompt: str) -> str:
    """The code header (imports and signature) that closes every BigCodeBench prompt."""
    _, marker, starter = prompt.partition(STARTER_MARKER)
    return starter.replace("```python", "").replace("```", "") if marker else ""


def check(code: str, test: str, entry_point: str) -> tuple[bool, object]:
    """Run ``test`` against ``code``; returns ``(passed, details)``."""
    status, details = untrusted_check(
        code,
        test,
        entry_point,
        max_as_limit=_MEMORY_LIMIT_MB,
        max_data_limit=_MEMORY_LIMIT_MB,
        max_stack_limit=_STACK_LIMIT_MB,
        min_time_limit=1,
        gt_time_limit=2,
    )
    return status == PASS, details


def with_starter(prompt: str, solution: str) -> str:
    """Prepend the header given in the prompt, so imports listed there need not be repeated."""
    starter = starter_code(prompt)
    return f"{starter}\n    pass\n{solution}" if starter else solution


def evaluate(tasks: dict[str, dict], solutions: dict[str, str], num_workers: int) -> dict[str, bool]:
    passed = {}
    with ProcessPoolExecutor(max_workers=num_workers) as pool:
        futures = {
            pool.submit(check, with_starter(task["prompt"], solutions[tid]), task["test"], task["entry_point"]): tid
            for tid, task in tasks.items()
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Evaluating", unit="task"):
            passed[futures[future]] = future.result()[0]
    return {tid: passed[tid] for tid in tasks}
