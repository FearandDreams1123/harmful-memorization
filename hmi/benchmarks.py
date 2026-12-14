"""Benchmark tasks and cached artefacts: where they live and how to read them.

Every task is a dict with the keys ``task_id, prompt, solution, test, entry_point``.
Each benchmark comes in three variants:

* ``original``        T_ori  - the benchmark task
* ``code_rewriting``  T_rew  - semantics-altering rewrite (Section 3.1)
* ``paraphrase``      T_para - semantics-preserving rewording, used as a control (Appendix D)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("HMI_DATA_DIR", ROOT / "data"))
SOLUTION_DIR = Path(os.environ.get("HMI_SOLUTION_DIR", ROOT / "candidate_solution"))
RESULT_DIR = Path(os.environ.get("HMI_RESULT_DIR", ROOT / "results"))

DATASETS = ("mbppplus", "bigcodebench")
VARIANTS = ("original", "code_rewriting", "paraphrase")
SPLITS = ("train", "test")
TASK_FIELDS = ("task_id", "prompt", "solution", "test", "entry_point")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _splits(split: str | None) -> tuple[str, ...]:
    if split is None:
        return SPLITS
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS} or None for the complete set.")
    return (split,)


def load_tasks(dataset: str, variant: str = "original", split: str | None = None) -> dict[str, dict]:
    """Return ``{task_id: task}``. ``split=None`` loads the complete set (train + test)."""
    tasks = {}
    for s in _splits(split):
        for row in read_jsonl(DATA_DIR / dataset / f"{variant}_{s}.jsonl"):
            tasks[row["task_id"]] = row
    return tasks


def load_logic_change_types(dataset: str) -> dict[str, str]:
    """Return ``{task_id: logic change type}`` for the rewritten tasks (Appendix I)."""
    with open(DATA_DIR / dataset / "logic_change_types.json", encoding="utf-8") as f:
        return json.load(f)


def solution_path(model: str, dataset: str, variant: str, split: str) -> Path:
    # Original-task outputs have an empty variant tag, e.g. ``mbppplus__test.jsonl``.
    tag = "" if variant == "original" else variant
    return SOLUTION_DIR / model / f"{dataset}_{tag}_{split}.jsonl"


def load_solutions(model: str, dataset: str, variant: str, split: str | None = None) -> dict[str, str]:
    """Return ``{task_id: generated code}``. If a task occurs twice, the last row wins."""
    solutions = {}
    for s in _splits(split):
        for row in read_jsonl(solution_path(model, dataset, variant, s)):
            solutions[row["task_id"]] = row["solution"]
    expected = load_tasks(dataset, variant, split)
    missing = [t for t in expected if t not in solutions]
    if missing:
        raise ValueError(
            f"{model} has no {dataset}/{variant} output for {len(missing)} tasks (e.g. {missing[:3]}); "
            "re-run scripts/generate_solutions.py."
        )
    return {t: solutions[t] for t in expected}


def result_path(model: str, dataset: str, split: str | None = None) -> Path:
    return RESULT_DIR / model / (f"{dataset}_{split}.json" if split else f"{dataset}.json")


def load_pass_results(model: str, dataset: str, split: str | None = None) -> dict[str, dict[str, bool]]:
    """Return ``{variant: {task_id: passed}}`` as written by ``scripts/evaluate.py``."""
    with open(result_path(model, dataset, split), encoding="utf-8") as f:
        results = json.load(f)
    return {
        variant: {r["task_id"]: bool(r["passed"]) for r in block["task_results"]}
        for variant, block in results.items()
        if block["task_results"]
    }
