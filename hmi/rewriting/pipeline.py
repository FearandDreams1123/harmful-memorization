"""Construct rewritten (T_rew) and reworded (T_para) versions of a benchmark task."""
from __future__ import annotations

import ast

from openai import OpenAIError

from ..execution.bigcodebench import STARTER_MARKER
from ..execution.mbppplus import check as run_program
from . import bigcodebench_tests, mbppplus_tests
from .llm import chat
from .manual_tasks import MANUAL_REWRITES
from .prompts import (
    Rewrite,
    code_rewriting_messages,
    judge_messages,
    parse_code_rewriting,
    parse_judgement,
    parse_rewording,
    retry_messages,
    rewording_messages,
)

MAX_ATTEMPTS = 5


class Rejected(Exception):
    """The rewrite failed validation; the message is fed back to the model."""


def split_prompt(dataset: str, prompt: str) -> tuple[str, str]:
    """Split a prompt into its natural-language description and the part that must stay verbatim.

    The second part is the starter code (BigCodeBench) or the example assertion (MBPP+).
    """
    if dataset == "bigcodebench":
        description, marker, starter = prompt.partition(STARTER_MARKER)
        return description.strip(), f"{marker}{starter}"
    body = prompt.strip().removeprefix('"""').removesuffix('"""').strip()
    description, marker, assertion = body.partition("\nassert ")
    return description.strip(), f"{marker}{assertion}".strip()


def reword(dataset: str, task: dict) -> dict:
    """Reword the description; keep semantics, reference solution, signature and unit tests (Appendix D)."""
    description, verbatim = split_prompt(dataset, task["prompt"])
    prompt = f"{parse_rewording(chat(rewording_messages(description)))}\n{verbatim}"
    if dataset == "mbppplus":
        prompt = f'"""\n{prompt}\n"""\n'
    return {**task, "prompt": prompt}


def rewrite(dataset: str, task: dict, use_judge: bool = True) -> dict:
    """Change one core logic element of the reference solution and regenerate prompt and tests (Section 3.1).

    A rewrite is accepted when the LLM judge confirms prompt-solution consistency and comparable difficulty, and the
    rewritten solution passes its rewritten unit tests. Otherwise the reason is returned to the model, for at most
    ``MAX_ATTEMPTS`` attempts; ``Rejected`` is raised if none succeeds.
    """
    if dataset == "mbppplus" and task["task_id"] in MANUAL_REWRITES:
        return _validate(dataset, task, MANUAL_REWRITES[task["task_id"]])

    # BigCodeBench starter code is re-attached after rewriting; MBPP+ prompts are rewritten as a whole.
    source = split_prompt(dataset, task["prompt"])[0] if dataset == "bigcodebench" else task["prompt"]
    messages = code_rewriting_messages(dataset, source, task["solution"])
    feedback: list[dict] = []
    reason = ""
    for _ in range(MAX_ATTEMPTS):
        response = chat(messages + feedback)
        try:
            candidate = parse_code_rewriting(response)
            if use_judge:
                _judge(source, task["solution"], candidate)
            return _validate(dataset, task, candidate)
        except OpenAIError:
            raise
        except Exception as e:  # malformed response, rejection, or any error raised by the generated code
            reason = f"{type(e).__name__}: {e}"
            feedback = retry_messages(response, reason)
    raise Rejected(f"no valid rewrite after {MAX_ATTEMPTS} attempts; last reason: {reason}")


def _judge(original_prompt: str, original_code: str, rewrite: Rewrite) -> None:
    accepted, reasoning = parse_judgement(
        chat(judge_messages(original_prompt, original_code, rewrite.prompt, rewrite.code))
    )
    if not accepted:
        raise Rejected(f"Judge evaluation failed: {reasoning}")


def _validate(dataset: str, task: dict, rewrite: Rewrite) -> dict:
    """Build the rewritten unit tests and check that the rewritten solution passes them."""
    prompt = rewrite.prompt
    if dataset == "mbppplus":
        test = mbppplus_tests.build_test(rewrite.code, task["entry_point"], rewrite.new_entry_point, task["test"])
        outcome = run_program(f"{rewrite.code}\n{test}")
        if outcome != "passed":
            raise Rejected(f"The rewritten solution does not pass its unit tests: {outcome}")
    else:
        test = bigcodebench_tests.build_test(rewrite.code, task["solution"], task["test"])
        prompt = f"{prompt}\n\n{STARTER_MARKER}\n\n```\n{_header(rewrite.code)}\n```"
    return {
        "task_id": task["task_id"],
        "prompt": prompt,
        "solution": rewrite.code,
        "test": test,
        "entry_point": rewrite.new_entry_point,
    }


def _header(code: str) -> str:
    """Everything before the body of the first top-level function: imports, constants and its signature."""
    function = next((n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)), None)
    if function is None:
        raise Rejected("The rewritten solution defines no top-level function.")
    return "\n".join(code.splitlines()[: function.body[0].lineno - 1]).strip()
