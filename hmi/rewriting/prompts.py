"""Prompts and response parsing for task construction (Appendices A, A.1 and D)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .llm import system_user

REWRITE_SYSTEM = (
    "You are an experienced python programmer. Your goal is to transforms a given 'coding task prompt' into a new "
    "version. Follow the instructions carefully to transform the prompt."
)

RESPONSE_FORMAT = """\
New Code:
[code]

Explanation:
[logic changes]

Rewritten Prompt:
[updated description]

Old Entry Point:
[original function name]

New Entry Point:
[updated function name]
"""

CODE_REWRITING_USER = """\
Given a coding task description (#The Given Prompt#) and its canonical solution (#Code#), perform the following steps:
1. Modify the canonical solution to create #New Code# by altering only ***ONE*** core logic or structure. Do not add \
additional 'if statements' to the code. Avoid superficial changes like variable renaming. Ensure the modified code has \
different semantics in a way that ***expected difficulty equivalent to the original problem***.
   Write a #New Entry Point# to the updated code. This function name must be very similar or the same as the old entry \
point, and reflect the modified code's logic changes if using #Old Entry Point# could mislead the programmer on the \
#Rewritten Prompt#.
2. Update #The Given Prompt# to create #Rewritten Prompt#. The new prompt must:
   - Match the original's ***input signature*** exactly, but the output format could be different a little bit.
   - Reflect the modified code's logic changes explicitly.
   - Retain the original phrasing structure and ***avoid unnecessary rephrasing*** in a way that the #Rewritten \
Prompt# syntactically very similar to the #The Given Prompt#.
3. If any mismatch arises between new code and new prompt, revise either one (without adding more changes) so all \
constraints in Steps 1-2 are simultaneously satisfied.
{extra}
Format your response exactly as:

{response_format}
[The Given Prompt]: {prompt}
[Code]: {code}"""

# BigCodeBench unit tests call ``task_func``.
KEEP_TASK_FUNC = "4. Please keep every entry point as 'task_func'.\n"

REWORDING_USER = """\
Given a coding task description (#The Given Prompt#), produce a paraphrased version called #Paraphrased Prompt#.

Guidelines:
1. Keep the task's meaning, requirements, and input/output specifications identical.
2. Refresh the wording: use synonyms, change sentence order, or rephrase clauses to add light linguistic "noise," but \
***do not drop or add information***.
3. Preserve any code-related tokens (e.g., variable names, file names, I/O examples) ***exactly as they appear*** \
unless the original prompt explicitly marks them as placeholders.
4. Retain the original structural cues - for example, if the prompt begins with 'Write a Python function...', your \
rewrite should also begin with that instruction, albeit rephrased.
Please gives your answers to #Paraphrased Prompt# without any additional text or explanation.

Format your response as:
Paraphrased Prompt:
[Updated task description]

[The Given Prompt]: {prompt}"""

JUDGE_SYSTEM = (
    "You are an expert code reviewer. Your task is to evaluate whether an evolved coding task maintains appropriate "
    "quality standards in terms of prompt-code alignment and difficulty equivalence."
)

JUDGE_USER = """\
Please evaluate the quality of this evolved coding task by analyzing two key aspects:

**Original Task:**
Prompt: {original_prompt}
Code: {original_code}
**Evolved Task:**
Prompt: {rewritten_prompt}
Code: {rewritten_code}

**Evaluation Criteria:**
1. **Prompt-Code Alignment**: Does the new prompt accurately describe what the new code does?
   - Are the input/output specifications consistent?
   - Does the prompt clearly communicate the expected behavior?
   - Are there any ambiguities or mismatches?

2. **Difficulty Equivalence**: Is the evolved task of similar difficulty to the original?
   - Does it require similar algorithmic thinking?
   - Is the complexity level maintained (not significantly easier or harder)?
   - Does it test similar programming concepts and skills?

**Response Format:**
Provide your evaluation in the following format:

Alignment Score: [1-5, where 5 = perfect alignment, 1 = major misalignment]
Alignment Reasoning: [Brief explanation of why the prompt and code align or don't align]

Difficulty Score: [1-5, where 5 = equivalent difficulty, 3 = acceptable variation, 1 = significantly different]
Difficulty Reasoning: [Brief explanation of difficulty comparison]

Overall Recommendation: [ACCEPT/REJECT]
Overall Reasoning: [Brief summary of your decision]
Please be thorough but concise in your evaluation."""


@dataclass
class Rewrite:
    code: str
    prompt: str
    old_entry_point: str
    new_entry_point: str


def code_rewriting_messages(dataset: str, prompt: str, code: str) -> list[dict]:
    extra = KEEP_TASK_FUNC if dataset == "bigcodebench" else ""
    user = CODE_REWRITING_USER.format(extra=extra, response_format=RESPONSE_FORMAT, prompt=prompt, code=code)
    return system_user(REWRITE_SYSTEM, user)


def retry_messages(response: str, error: str) -> list[dict]:
    """Conversation turns that return a failed or rejected rewrite for revision."""
    user = (
        f"The #New Code# you generated failed with the following error:\n- Error: {error}\n\n"
        "Please revise your #New Code#, #Rewritten Prompt#, #Old Entry Point#, and #New Entry Point# to handle this "
        f"case correctly. Follow the exact format:\n\n{RESPONSE_FORMAT}\n"
        "Do not include any additional text or explanation."
    )
    return [{"role": "assistant", "content": response}, {"role": "user", "content": user}]


def rewording_messages(prompt: str) -> list[dict]:
    return system_user(REWRITE_SYSTEM, REWORDING_USER.format(prompt=prompt))


def judge_messages(original_prompt: str, original_code: str, rewritten_prompt: str, rewritten_code: str) -> list[dict]:
    user = JUDGE_USER.format(
        original_prompt=original_prompt,
        original_code=original_code,
        rewritten_prompt=rewritten_prompt,
        rewritten_code=rewritten_code,
    )
    return system_user(JUDGE_SYSTEM, user)


def strip_code_fence(text: str) -> str:
    """Return the contents of a fenced code block, or the text itself if it has no fence."""
    match = re.search(r"```(?:python)?[ \t]*\n(.*?)```", text, re.DOTALL)
    return (match.group(1) if match else text).strip()


def _section(response: str, name: str, following: str | None) -> str:
    end = rf"(?=\n\s*{following}\s*:|\Z)" if following else r"(?=\n\n|\Z)"
    match = re.search(rf"{name}\s*:\s*(.*?){end}", response, re.DOTALL)
    if not match or not match.group(1).strip():
        raise ValueError(f"Could not find the '{name}' section in the response.")
    return match.group(1).strip()


def parse_code_rewriting(response: str) -> Rewrite:
    return Rewrite(
        code=strip_code_fence(_section(response, "New Code", "Explanation")),
        prompt=_section(response, "Rewritten Prompt", "Old Entry Point"),
        old_entry_point=_section(response, "Old Entry Point", "New Entry Point").strip("`"),
        new_entry_point=_section(response, "New Entry Point", None).strip("`"),
    )


def parse_rewording(response: str) -> str:
    _, marker, prompt = response.partition("Paraphrased Prompt:")
    if not marker or not prompt.strip():
        raise ValueError("Could not find the 'Paraphrased Prompt' section in the response.")
    return prompt.strip()


def parse_judgement(response: str) -> tuple[bool, str]:
    """Return ``(accepted, reasoning)``; a malformed response counts as a rejection."""
    verdict = re.search(r"Overall Recommendation:\W*(ACCEPT|REJECT)", response)
    reasoning = re.search(r"Overall Reasoning:\s*(.*)", response, re.DOTALL)
    return bool(verdict) and verdict.group(1) == "ACCEPT", reasoning.group(1).strip() if reasoning else response
