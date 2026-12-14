"""Re-create data/*/original_{train,test}.jsonl from the public benchmarks (4:1 split, seed 42).

The exported files ship with the repository, so this is only needed to verify or extend them.
"""
import argparse
import random
from pathlib import Path

from hmi.benchmarks import DATA_DIR, DATASETS, write_jsonl

SEED = 42
TEST_FRACTION = 0.2


def mbppplus() -> dict[str, list[dict]]:
    from datasets import load_dataset
    from evalplus.data import get_mbpp_plus

    tests = {f"Mbpp/{row['task_id']}": row["test"] for row in load_dataset("evalplus/mbppplus", split="test")}
    rows = [
        {
            "task_id": tid.split("/")[-1],
            "prompt": task["prompt"],
            "solution": task["canonical_solution"],
            "test": tests[tid],
            "entry_point": task["entry_point"],
        }
        for tid, task in sorted(get_mbpp_plus().items())
    ]
    random.Random(SEED).shuffle(rows)
    cut = int((1 - TEST_FRACTION) * len(rows))
    return {"train": rows[:cut], "test": rows[cut:]}


def bigcodebench() -> dict[str, list[dict]]:
    from datasets import load_dataset

    splits = load_dataset("bigcode/bigcodebench", split="v0.1.4").train_test_split(test_size=TEST_FRACTION, seed=SEED)
    return {
        name: [
            {
                "task_id": row["task_id"],
                "prompt": row["instruct_prompt"],
                "solution": row["code_prompt"] + row["canonical_solution"],
                "test": row["test"],
                "entry_point": row["entry_point"],
            }
            for row in rows
        ]
        for name, rows in splits.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--out", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    for split, rows in {"mbppplus": mbppplus, "bigcodebench": bigcodebench}[args.dataset]().items():
        path = args.out / args.dataset / f"original_{split}.jsonl"
        write_jsonl(path, rows)
        print(f"{path}: {len(rows)} tasks")
