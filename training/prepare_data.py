"""Export the original benchmark tasks to parquet files in verl format (Appendix F, Table 11).

    python training/prepare_data.py --dataset bigcodebench      # writes training/data/bigcodebench/{train,test}.parquet
"""
import argparse
from pathlib import Path

import pandas as pd

from hmi.benchmarks import DATASETS, SPLITS, load_tasks
from hmi.generation import build_chat

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()

    for split in SPLITS:
        rows = [
            {
                "data_source": args.dataset,
                "prompt": build_chat(task["prompt"]),
                "ability": "code generation",
                "reward_model": {"style": "rule", "ground_truth": task["solution"].strip()},
                "extra_info": {
                    "split": split,
                    "index": tid,
                    "question": task["prompt"],
                    "answer": task["solution"],
                    "test": task["test"],
                    "entry_point": task["entry_point"],
                },
            }
            for tid, task in load_tasks(args.dataset, "original", split).items()
        ]
        path = args.out / args.dataset / f"{split}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(path)
        print(f"{path}: {len(rows)} tasks")
