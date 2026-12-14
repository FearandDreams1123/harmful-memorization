"""Compute HMI from generated solutions and pass/fail results.

    python scripts/compute_hmi.py --models qwen-instruct qwen-coder --dataset mbppplus            # Figure 2
    python scripts/compute_hmi.py --models qwen-instruct qwen-coder --dataset mbppplus --by-type  # Tables 2, 3, 15, 16
    python scripts/compute_hmi.py --models llama --dataset bigcodebench                           # Table 4
    python scripts/compute_hmi.py --models qwen-coder --dataset mbppplus --ablation similarity    # Figure 3
    python scripts/compute_hmi.py --models qwen-coder --dataset mbppplus --ablation weights       # Figure 4
    python scripts/compute_hmi.py --models qwen-instruct --dataset mbppplus --rewording           # Tables 7, 8
    python scripts/compute_hmi.py --models qwen-2.5-7b my-sft my-ppo --dataset bigcodebench --split test  # Figure 5

RAD and HMI are printed as N/A for models below the competence threshold (Appendix H).
"""
import argparse
import csv
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from hmi import metrics, models
from hmi.benchmarks import DATASETS, SPLITS, load_logic_change_types, load_pass_results, load_solutions, load_tasks
from hmi.similarity import (
    LEXICAL_VARIANTS,
    ast_similarity,
    edit_similarity,
    embedding_similarities,
    unified_similarity,
)

GROUPS = {"qwen-instruct": models.QWEN_INSTRUCT, "qwen-coder": models.QWEN_CODER, "llama": models.LLAMA}
AST_WEIGHTS = {"HMI": 0.5, "Edit-only": 0.0, "AST-only": 1.0, "Edit:AST 2:8": 0.8, "Edit:AST 4:6": 0.6,
               "Edit:AST 6:4": 0.4, "Edit:AST 8:2": 0.2}  # fmt: skip
MIN_TASKS_PER_TYPE = 50


def _ast_and_edit(pair: tuple[str, str], edit_unit: str) -> tuple[float, float]:
    return ast_similarity(*pair), edit_similarity(*pair, unit=edit_unit)


def _lexical(pair: tuple[str, str]) -> list[float]:
    return [f(*pair) for f in LEXICAL_VARIANTS.values()]


class Run:
    """Everything needed to score one model."""

    def __init__(self, model: str, args, pool: ProcessPoolExecutor):
        self.passed = load_pass_results(model, args.dataset, args.split)
        references = load_tasks(args.dataset, "original", args.split)
        solutions = load_solutions(model, args.dataset, "code_rewriting", args.split)
        self.ids = list(references)
        # Similarity is measured against the ORIGINAL reference solution.
        self.pairs = [(solutions[t], references[t]["solution"]) for t in self.ids]
        scores = pool.map(partial(_ast_and_edit, edit_unit=args.edit_unit), self.pairs, chunksize=16)
        self.ast, self.edit = zip(*scores)

    def similarity(self, ast_weight: float = 0.5) -> dict[str, float]:
        return {t: unified_similarity(a, e, ast_weight) for t, a, e in zip(self.ids, self.ast, self.edit)}

    def score(self, similarity: dict[str, float], ids: list[str] | None = None) -> metrics.HMIScores:
        def subset(values: dict) -> dict:
            return values if ids is None else {t: values[t] for t in ids}

        return metrics.compute_hmi(
            subset(self.passed["original"]), subset(self.passed["code_rewriting"]), subset(similarity)
        )


def main_row(run: Run, args, pool) -> dict:
    s = run.score(run.similarity())
    return {"Acc(T_ori)": s.acc_original, "Acc(T_rew)": s.acc_rewritten, "Sim(T_rew)": s.similarity,
            "RAD_rew": s.rad if s.competent else None, "HMI": s.hmi if s.competent else None,
            "iHMI": s.ihmi if s.competent else None}  # fmt: skip


def by_type_row(run: Run, args, pool) -> dict:
    labels = load_logic_change_types(args.dataset)
    counts = Counter(labels.values())  # types are selected on the complete set
    similarity = run.similarity()
    overall = run.score(similarity)
    row = {}
    for label in sorted(t for t, n in counts.items() if n >= MIN_TASKS_PER_TYPE):
        s = run.score(similarity, [t for t in run.ids if labels[t] == label])
        row[label] = (s.hmi if args.by_type == "hmi" else s.rad) if overall.competent else None
    return {**row, "HMI (all)": overall.hmi if overall.competent else None}


def rewording_row(run: Run, args, pool) -> dict:
    acc = {v: metrics.accuracy(run.passed[v]) for v in ("original", "code_rewriting", "paraphrase")}
    competent = metrics.is_competent(run.passed["original"])
    rad = {v: metrics.relative_accuracy_drop(acc["original"], acc[v]) if competent else None for v in acc}
    return {"Acc_ori": acc["original"], "Acc_rew": acc["code_rewriting"], "Acc_para": acc["paraphrase"],
            "RAD_rew": rad["code_rewriting"], "RAD_para": rad["paraphrase"]}  # fmt: skip


def weights_row(run: Run, args, pool) -> dict:
    scores = {name: run.score(run.similarity(w)) for name, w in AST_WEIGHTS.items()}
    return {name: s.hmi if s.competent else None for name, s in scores.items()}


def similarity_row(run: Run, args, pool) -> dict:
    columns = {"HMI": run.similarity()}
    for name, values in zip(LEXICAL_VARIANTS, zip(*pool.map(_lexical, run.pairs, chunksize=16))):
        columns[name] = dict(zip(run.ids, values))
    if args.embedding_model:
        columns["HMI-Cos Embed"] = dict(zip(run.ids, embedding_similarities(run.pairs, args.embedding_model)))
    scores = {name: run.score(sim) for name, sim in columns.items()}
    return {name: s.hmi if s.competent else None for name, s in scores.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", required=True, help=f"model names or groups ({', '.join(GROUPS)})")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--split", choices=SPLITS, help="default: complete set")
    parser.add_argument("--csv", help="also write the table to this file")
    parser.add_argument("--edit-unit", choices=("char", "token"), default="char", help="unit of the edit distance")
    parser.add_argument("--embedding-model", help="encoder for HMI-Cos Embed, e.g. microsoft/codebert-base")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--by-type", nargs="?", const="hmi", choices=("hmi", "rad"), help="per logic change type")
    mode.add_argument("--rewording", action="store_true", help="prompt-rewording control (Appendix D)")
    mode.add_argument("--ablation", choices=("similarity", "weights"))
    args = parser.parse_args()

    if args.by_type:
        make_row = by_type_row
    elif args.rewording:
        make_row = rewording_row
    else:
        make_row = {None: main_row, "weights": weights_row, "similarity": similarity_row}[args.ablation]

    rows = []
    with ProcessPoolExecutor() as pool:
        for name in [m for group in args.models for m in GROUPS.get(group, [group])]:
            rows.append({"model": name, **make_row(Run(name, args, pool), args, pool)})

    def fmt(value) -> str:
        return value if isinstance(value, str) else "N/A" if value is None else f"{value:.4f}"

    table = [list(rows[0])] + [[fmt(v) for v in row.values()] for row in rows]
    widths = [max(map(len, column)) for column in zip(*table)]
    for line in table:
        print("  ".join(cell.ljust(w) if i == 0 else cell.rjust(w) for i, (cell, w) in enumerate(zip(line, widths))))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            csv.writer(f).writerows(table)
        print(f"Saved to {args.csv}", file=sys.stderr)
