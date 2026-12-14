from collections import Counter

import pytest

from hmi.benchmarks import DATASETS, TASK_FIELDS, VARIANTS, load_logic_change_types, load_tasks

SIZES = {"mbppplus": (302, 76), "bigcodebench": (912, 228)}
TABLE_1 = {
    "mbppplus": [52, 58, 86, 68, 10, 36, 12, 36, 20],
    "bigcodebench": [393, 385, 185, 50, 50, 37, 20, 18, 2],
}
TYPES = [
    "Component_Swap", "Data_Transformation", "Constraint_Change", "Logic_Reversal", "Workflow_Modification",
    "Constant_Swap", "Operation_Order_Swap", "Operator_Change", "Other",
]  # fmt: skip


@pytest.mark.parametrize("dataset", DATASETS)
def test_splits_and_fields(dataset):
    for variant in VARIANTS:
        train, test = load_tasks(dataset, variant, "train"), load_tasks(dataset, variant, "test")
        assert (len(train), len(test)) == SIZES[dataset]
        assert not train.keys() & test.keys()
        assert train.keys() == load_tasks(dataset, "original", "train").keys()
        assert test.keys() == load_tasks(dataset, "original", "test").keys()
        assert all(isinstance(task[f], str) and task[f].strip() for task in train.values() for f in TASK_FIELDS)


@pytest.mark.parametrize("dataset", DATASETS)
def test_rewording_only_changes_the_prompt(dataset):
    original, reworded = load_tasks(dataset), load_tasks(dataset, "paraphrase")
    assert all(original[t][f] == reworded[t][f] for t in original for f in ("solution", "test", "entry_point"))


@pytest.mark.parametrize("dataset", DATASETS)
def test_logic_change_types_match_table_1(dataset):
    labels = load_logic_change_types(dataset)
    counts = Counter(labels.values())
    assert labels.keys() == load_tasks(dataset).keys()
    assert [counts[t] for t in TYPES] == TABLE_1[dataset]
