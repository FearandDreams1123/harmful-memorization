import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("openai")
pytest.importorskip("evalplus")

from hmi import benchmarks  # noqa: E402
from hmi.generation import api  # noqa: E402

SCRIPT = str(Path(__file__).parent.parent / "scripts" / "generate_solutions.py")


def test_failed_requests_are_reported_and_retried(monkeypatch, tmp_path):
    requests, failing = [], {"fail": True}

    async def create(model, messages, **_):
        requests.append(messages)
        if failing["fail"] and len(requests) == 2:
            raise api.OpenAIError("rate limit")
        reply = SimpleNamespace(message=SimpleNamespace(content="```python\ndef f():\n    return 1\n```"))
        return SimpleNamespace(choices=[reply])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(api, "AsyncOpenAI", lambda **_: client)
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused")
    monkeypatch.setattr(benchmarks, "SOLUTION_DIR", tmp_path)
    argv = ["generate_solutions.py", "--model", "llama-4-scout", "--dataset", "mbppplus", "--split", "test", "--limit", "3"]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit, match="1 requests failed"):
        runpy.run_path(SCRIPT, run_name="__main__")
    path = benchmarks.solution_path("llama-4-scout", "mbppplus", "original", "test")
    assert len(path.read_text().splitlines()) == 2

    failing["fail"] = False
    runpy.run_path(SCRIPT, run_name="__main__")  # only the missing task is requested again
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(requests) == 4
    assert {r["task_id"] for r in rows} == set(list(benchmarks.load_tasks("mbppplus", split="test"))[:3])
    assert all("return 1" in r["solution"] for r in rows)
