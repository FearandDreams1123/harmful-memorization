import pytest

pytest.importorskip("openai")
pytest.importorskip("bigcodebench")

from hmi.benchmarks import load_tasks  # noqa: E402
from hmi.rewriting import bigcodebench_tests, pipeline  # noqa: E402
from hmi.rewriting.mbppplus_tests import build_test  # noqa: E402
from hmi.rewriting.prompts import parse_code_rewriting, parse_judgement  # noqa: E402

REWRITE = """New Code:
```python
def {name}(n):
    return bin(n)[2:]{suffix}
```

Explanation:
Reverses the binary string.

Rewritten Prompt:
Write a function to convert the given decimal number to its reversed binary equivalent.
assert {name}(8) == '0001'

Old Entry Point:
decimal_to_binary

New Entry Point:
{name}
"""
GOOD = REWRITE.format(name="decimal_to_binary_rev", suffix="[::-1]")
CRASHES = REWRITE.format(name="decimal_to_binary_rev", suffix="[0][5]")
ACCEPT = "Alignment Score: 5\nOverall Recommendation: ACCEPT\nOverall Reasoning: fine"
REJECT = "Alignment Score: 1\nOverall Recommendation: REJECT\nOverall Reasoning: too hard"


@pytest.fixture
def task():
    return load_tasks("mbppplus")["99"]


def script(monkeypatch, *replies):
    """Replace the LLM by a list of canned replies; returns the messages it was sent."""
    calls, replies = [], list(replies)

    def chat(messages, **_):
        calls.append(messages)
        return replies.pop(0)

    monkeypatch.setattr(pipeline, "chat", chat)
    monkeypatch.setattr(bigcodebench_tests, "chat", chat)
    return calls


def test_parse_code_rewriting():
    r = parse_code_rewriting(GOOD)
    assert r.code == "def decimal_to_binary_rev(n):\n    return bin(n)[2:][::-1]"
    assert r.prompt.endswith("== '0001'")
    assert (r.old_entry_point, r.new_entry_point) == ("decimal_to_binary", "decimal_to_binary_rev")
    with pytest.raises(ValueError):
        parse_code_rewriting("I cannot help with that.")


def test_malformed_judgement_is_a_rejection():
    assert parse_judgement(ACCEPT) == (True, "fine")
    assert parse_judgement(REJECT) == (False, "too hard")
    assert parse_judgement("looks good to me")[0] is False


def test_released_mbppplus_tests_are_reproduced():
    original, rewritten = load_tasks("mbppplus", split="test"), load_tasks("mbppplus", "code_rewriting", "test")
    for t, new in rewritten.items():
        old = original[t]
        assert build_test(new["solution"], old["entry_point"], new["entry_point"], old["test"]) == new["test"], t


def test_rewrite_retries_until_valid(monkeypatch, task):
    calls = script(monkeypatch, GOOD, REJECT, CRASHES, ACCEPT, GOOD, ACCEPT)
    new = pipeline.rewrite("mbppplus", task)
    assert new["entry_point"] == "decimal_to_binary_rev"
    assert new["test"] == load_tasks("mbppplus", "code_rewriting")["99"]["test"]
    assert "too hard" in calls[2][-1]["content"]       # judge feedback reaches the next attempt
    assert "IndexError" in calls[4][-1]["content"]     # so do execution errors


def test_rewrite_gives_up(monkeypatch, task):
    script(monkeypatch, *[GOOD, REJECT] * pipeline.MAX_ATTEMPTS)
    with pytest.raises(pipeline.Rejected):
        pipeline.rewrite("mbppplus", task)


def test_bigcodebench_rewrite_without_valid_tests_is_rejected(monkeypatch):
    monkeypatch.setattr(bigcodebench_tests, "check", lambda *_: (False, "AssertionError"))
    script(monkeypatch, *["```python\nimport unittest\n```"] * 4)
    with pytest.raises(ValueError, match="No valid unit tests"):
        bigcodebench_tests.build_test("def task_func(): pass", "def task_func(): pass", "import unittest")


@pytest.mark.parametrize("dataset, tid", [("mbppplus", "99"), ("bigcodebench", "BigCodeBench/16")])
def test_reword_keeps_the_verbatim_part(monkeypatch, dataset, tid):
    task = load_tasks(dataset)[tid]
    script(monkeypatch, "Paraphrased Prompt:\nA new\n\ndescription.")
    new = pipeline.reword(dataset, task)
    _, verbatim = pipeline.split_prompt(dataset, task["prompt"])
    assert "A new\n\ndescription." in new["prompt"] and verbatim in new["prompt"]
    assert {k: v for k, v in new.items() if k != "prompt"} == {k: v for k, v in task.items() if k != "prompt"}
