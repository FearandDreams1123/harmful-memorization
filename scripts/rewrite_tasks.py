"""Generate rewritten (code_rewriting) or reworded (paraphrase) tasks with GPT-5.

    python scripts/rewrite_tasks.py --dataset mbppplus --split test --variant code_rewriting --out data_new

Needs OPENAI_API_KEY. Tasks already present in the output file are skipped, so a run can be resumed.
"""
import argparse
import multiprocessing as mp
import queue
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from hmi.benchmarks import DATASETS, SPLITS, load_tasks, read_jsonl, write_jsonl
from hmi.rewriting.pipeline import reword, rewrite


def _child(variant: str, dataset: str, task: dict, use_judge: bool, out) -> None:
    try:
        new = reword(dataset, task) if variant == "paraphrase" else rewrite(dataset, task, use_judge)
        out.put((new, None))
    except Exception as e:
        out.put((None, f"{type(e).__name__}: {e}"))


def run(variant: str, dataset: str, task: dict, use_judge: bool, time_limit: float) -> tuple[dict | None, str | None]:
    """Process one task in a child process, because generated code may hang."""
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    process = ctx.Process(target=_child, args=(variant, dataset, task, use_judge, out))
    process.start()
    try:
        return out.get(timeout=time_limit)
    except queue.Empty:
        return None, f"timed out after {time_limit:.0f}s"
    finally:
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--variant", choices=("code_rewriting", "paraphrase"), default="code_rewriting")
    parser.add_argument("--out", type=Path, required=True, help="output directory; data/ holds the released tasks")
    parser.add_argument("--limit", type=int, help="only process the first N tasks")
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--time-limit", type=float, default=1200, help="seconds per task")
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    args = parser.parse_args()

    tasks = load_tasks(args.dataset, "original", args.split)
    if args.limit:
        tasks = dict(list(tasks.items())[: args.limit])
    path = args.out / args.dataset / f"{args.variant}_{args.split}.jsonl"
    done = {row["task_id"]: row for row in read_jsonl(path)} if path.exists() else {}
    todo = [task for tid, task in tasks.items() if tid not in done]
    print(f"{len(done)} tasks done, {len(todo)} to generate")

    failures = {}
    with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
        futures = {
            pool.submit(run, args.variant, args.dataset, task, not args.no_judge, args.time_limit): task["task_id"]
            for task in todo
        }
        for future in as_completed(futures):
            tid = futures[future]
            new, error = future.result()
            if error:
                failures[tid] = error
                print(f"{tid}: {error}")
            else:
                done[tid] = new
                write_jsonl(path, [done[t] for t in tasks if t in done])  # keep benchmark order
    print(f"{path}: {len(done)} tasks, {len(failures)} failed" + (" (re-run to retry them)" if failures else ""))
