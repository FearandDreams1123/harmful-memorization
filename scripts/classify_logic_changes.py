"""Label each rewritten task with one of the nine logic change types (Table 1, Appendix I).

Needs OPENAI_API_KEY. The labels used in the paper ship as data/<dataset>/logic_change_types.json.
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hmi.benchmarks import DATASETS, load_tasks
from hmi.rewriting.logic_types import classify

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--out", type=Path, required=True, help="output JSON file")
    parser.add_argument("--num-workers", type=int, default=16)
    args = parser.parse_args()

    original, rewritten = load_tasks(args.dataset), load_tasks(args.dataset, "code_rewriting")
    with ThreadPoolExecutor(args.num_workers) as pool:
        labels = dict(
            zip(original, pool.map(lambda t: classify(original[t]["solution"], rewritten[t]["solution"]), original))
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(labels, indent=1))
    for label, count in Counter(labels.values()).most_common():
        print(f"{label:24}{count:6}{count / len(labels):8.1%}")
