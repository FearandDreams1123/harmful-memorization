"""Generate greedy solutions (Pass@1) of a candidate model.

    python scripts/generate_solutions.py --model qwen-2.5-7b-instruct --dataset mbppplus
    python scripts/generate_solutions.py --model my-sft --model-path ckpt/my-sft --dataset bigcodebench --split test

Writes candidate_solution/<model>/<dataset>_<variant>_<split>.jsonl. Solutions are saved as they are
generated and tasks already in the file are skipped, so an interrupted run can be resumed.
"""
import argparse

from hmi.benchmarks import DATASETS, SPLITS, VARIANTS, append_jsonl, load_tasks, read_jsonl, solution_path
from hmi.generation import generate
from hmi.models import resolve

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="name from hmi/models.py, or any name with --model-path")
    parser.add_argument("--model-path", help="Hugging Face id or local checkpoint, e.g. a merged SFT/PPO model")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--split", choices=SPLITS, help="default: complete set")
    parser.add_argument("--variant", choices=VARIANTS, default="original")
    parser.add_argument("--batch-size", type=int, default=1, help="batch size, or concurrent requests for API models")
    parser.add_argument("--tensor-parallel", type=int, default=1, help="number of GPUs per model")
    parser.add_argument("--limit", type=int, help="only process the first N tasks of each split")
    args = parser.parse_args()

    model = resolve(args.model, args.model_path)
    todo, paths = {}, {}
    for split in [args.split] if args.split else SPLITS:
        path = solution_path(args.model, args.dataset, args.variant, split)
        done = {r["task_id"] for r in read_jsonl(path)} if path.exists() else set()
        for tid, task in list(load_tasks(args.dataset, args.variant, split).items())[: args.limit]:
            if tid not in done:
                todo[tid], paths[tid] = task, path
    if not todo:
        print("All solutions already exist.")
        raise SystemExit(0)

    n_saved = 0

    def save(tid: str, code: str) -> None:
        global n_saved
        append_jsonl(paths[tid], {"task_id": tid, "solution": code})
        n_saved += 1

    generate(model, args.dataset, todo, save, args.batch_size, args.tensor_parallel)
    print(f"Saved {n_saved} solutions to {solution_path(args.model, args.dataset, args.variant, '*')}")
    if n_saved < len(todo):
        raise SystemExit(f"{len(todo) - n_saved} requests failed; re-run this command to retry them.")
