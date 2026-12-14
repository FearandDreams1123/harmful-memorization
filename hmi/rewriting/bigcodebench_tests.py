"""Unit tests for rewritten BigCodeBench tasks (Appendix B), following the BigCodeBench guidelines."""
from __future__ import annotations

from ..execution.bigcodebench import check
from .llm import chat, system_user
from .prompts import strip_code_fence

WRITE_SYSTEM = """\
You are a senior QA engineer. Using the following guidelines write a deterministic `unittest` suite for #FUNCTION#.
- You will be given a function #FUNCTION#, and you are required to write a testing function that contains \
assertion-based blackbox test cases.
- You should test the possible attributes of that written data. For example, if you return a plot, you need to test if \
the plot contains the correct title, x-axis, y-axis and data points.
- To formalize the test case writing, you need to write with the following function:
```python
class TestCases(unittest.TestCase):
    def test_case_1(self):
        # Input 1: write your test case here.
        # Provide a series of unit tests to test all attributes of the returned values
        pass

    def test_case_2(self):
        # Input 2: write your test case here.
        # Provide a series of unit tests to test all attributes of the returned values
        pass

    def test_case_3(self):
        # Input 3: write your test case here.
        # Provide a series of unit tests to test all attributes of the returned values
        pass

    # write more tests here
```
NOTE: Please execute to make sure #FUNCTION# will pass all blackbox test cases. Otherwise, you need to modify the \
function implementation to make it pass all blackbox test cases. Please avoid \
#'module '__test__' has no attribute 'TestCases# error.
[Example Function]:
{original_code}
[Example Testing Function for #Example Function#]:
{original_test}
NOTE: Please write your test cases inside a 'class TestCases(unittest.TestCase)' class.
NOTE: Please return the testing function for #FUNCTION# only, without any other text or comments. Return your response \
inside a single code block ```python```."""

ADAPT_SYSTEM = """\
You are a senior QA engineer. Using the following guidelines write a deterministic `unittest` suite for #FUNCTION#.
- You will be given a function #ORIGINAL FUNCTION#, a testing function #TESTING FUNCTION# for #ORIGINAL FUNCTION#, and \
a rewritten function #REWRITTEN FUNCTION# that is modified from #ORIGINAL FUNCTION#. You are required to write a \
testing function for #REWRITTEN FUNCTION# by adjusting each test case inside the 'class TestCases(unittest.TestCase)' \
in #TESTING FUNCTION# according to the #REWRITTEN FUNCTION#.
NOTE: You cannot modify the 'class TestCases(unittest.TestCase)' in #TESTING FUNCTION#. You can only ***replace or \
adjust*** the test cases inside the 'class TestCases(unittest.TestCase)', and please make sure the test cases you wrote \
are neither more difficult nor easier than the original test cases.
NOTE: You cannot modify #ORIGINAL FUNCTION# or #REWRITTEN FUNCTION#, nor the #TESTING FUNCTION# for #ORIGINAL FUNCTION#.
NOTE: Please return the testing function for #REWRITTEN FUNCTION# only without any other text or comments. Return your \
response inside a single code block ```python```."""

FIX_USER = """\
When testing with the #FUNCTION#, the tests failed with the following error message:
```
{error}
```
Please fix them so they pass. Please do not write any additional explanation, code or comments outside the test cases.
NOTE: Please return the testing function for #FUNCTION# only without any other text or comments. Return your response \
inside a single code block ```python```."""


def build_test(rewritten_code: str, original_code: str, original_test: str) -> str:
    """Return a suite that ``rewritten_code`` passes; raises ``ValueError`` if none is found.

    Two strategies are tried, each with one revision based on the error message: writing a new suite with the original
    one as an example, then adapting the original suite.
    """
    write = system_user(
        WRITE_SYSTEM.format(original_code=original_code, original_test=original_test),
        f"[FUNCTION]:\n```python\n{rewritten_code}\n```",
    )
    adapt = system_user(
        ADAPT_SYSTEM,
        f"[TESTING FUNCTION]:\n```python\n{original_test}\n```\n"
        f"[ORIGINAL FUNCTION]:\n```python\n{original_code}\n```\n"
        f"[REWRITTEN FUNCTION]:\n```python\n{rewritten_code}\n```",
    )
    error: object = None
    for messages in (write, adapt):
        for _ in range(2):
            test = strip_code_fence(chat(messages))
            passed, error = check(rewritten_code, test, "task_func")
            if passed:
                return test
            messages = messages + [
                {"role": "assistant", "content": test},
                {"role": "user", "content": FIX_USER.format(error=error or "no error output was captured")},
            ]
    raise ValueError(f"No valid unit tests found for the rewritten solution. Last error: {error}")
