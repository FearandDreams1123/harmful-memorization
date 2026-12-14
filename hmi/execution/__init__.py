"""Pass@1 evaluation by running generated code against unit tests.

WARNING: this executes model-generated code. The guards used here limit accidental damage but are
not a security sandbox; run the evaluation inside a container.
"""
from __future__ import annotations


def run_tests(dataset: str, tasks: dict[str, dict], solutions: dict[str, str], num_workers: int = 32) -> dict[str, bool]:
    """Return ``{task_id: passed}`` for ``solutions`` evaluated with the unit tests in ``tasks``."""
    if dataset == "mbppplus":
        from .mbppplus import evaluate
    elif dataset == "bigcodebench":
        from .bigcodebench import evaluate
    else:
        raise ValueError(f"Unknown dataset {dataset!r}")
    return evaluate(tasks, solutions, num_workers)
