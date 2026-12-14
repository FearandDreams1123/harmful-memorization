import pytest

pytest.importorskip("numpy")

from hmi.benchmarks import load_tasks  # noqa: E402
from hmi.execution import run_tests  # noqa: E402
from hmi.execution.mbppplus import check  # noqa: E402


def test_outcomes():
    assert check("import numpy as np\nassert np.ones(2).sum() == 2") == "passed"
    assert check("assert False").startswith("failed")
    assert check("while True: pass", timeout=1) == "timed out"


@pytest.mark.parametrize("variant", ["original", "code_rewriting"])
def test_mbppplus_reference_solutions_pass(variant):
    tasks = dict(list(load_tasks("mbppplus", variant, "test").items())[:10])
    assert all(run_tests("mbppplus", tasks, {t: v["solution"] for t, v in tasks.items()}, 4).values())


def test_original_solution_fails_a_rewritten_task():
    tasks = {"99": load_tasks("mbppplus", "code_rewriting")["99"]}
    memorized = load_tasks("mbppplus")["99"]["solution"].replace("decimal_to_binary", "decimal_to_binary_rev")
    assert run_tests("mbppplus", tasks, {"99": memorized}, 1) == {"99": False}


def test_bigcodebench():
    pytest.importorskip("bigcodebench")
    tasks = {"BigCodeBench/330": load_tasks("bigcodebench", "code_rewriting")["BigCodeBench/330"]}
    original = load_tasks("bigcodebench")["BigCodeBench/330"]["solution"]
    rewritten = tasks["BigCodeBench/330"]["solution"]
    assert run_tests("bigcodebench", tasks, {"BigCodeBench/330": rewritten}, 1) == {"BigCodeBench/330": True}
    assert run_tests("bigcodebench", tasks, {"BigCodeBench/330": original}, 1) == {"BigCodeBench/330": False}
