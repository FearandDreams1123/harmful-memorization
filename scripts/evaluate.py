"""Run unit tests on generated solutions and store per-task pass/fail results.

    python scripts/evaluate.py --model qwen-2.5-7b-instruct --dataset mbppplus
    python scripts/evaluate.py --gold --dataset mbppplus --variants code_rewriting   # Appendix B

WARNING: executes model-generated code. Run it inside a container.
"""
import argparse
import json

from hmi.benchmarks import DATASETS, SPLITS, VARIANTS, load_solutions, load_tasks, result_path
from hmi.execution import run_tests

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model")
    group.add_argument("--gold", action="store_true", help="evaluate the reference solutions instead of a model")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--split", choices=SPLITS, help="default: complete set")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=["original", "code_rewriting"])
    parser.add_argument("--num-workers", type=int, default=16)
    args = parser.parse_args()

    path = result_path(args.model or "gold", args.dataset, args.split)
    results = json.loads(path.read_text()) if path.exists() else {}
    for variant in args.variants:
        tasks = load_tasks(args.dataset, variant, args.split)
        if args.gold:
            solutions = {t: task["solution"] for t, task in tasks.items()}
        else:
            solutions = load_solutions(args.model, args.dataset, variant, args.split)
        passed = run_tests(args.dataset, tasks, solutions, args.num_workers)
        results[variant] = {
            "avg_acc": sum(passed.values()) / len(passed),
            "task_results": [{"task_id": t, "passed": ok} for t, ok in passed.items()],
        }
        print(f"{variant}: {sum(passed.values())}/{len(passed)} = {results[variant]['avg_acc']:.4f}")
        if args.gold and not all(passed.values()):
            print("  failed:", ", ".join(t for t, ok in passed.items() if not ok))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=2))
    print(f"Saved to {path}")
