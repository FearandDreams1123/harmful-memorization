"""Unit tests for rewritten MBPP+ tasks (Appendix B).

The official test inputs are reused; expected outputs are recomputed with the rewritten reference solution.
"""
from __future__ import annotations

import ast
import re
import textwrap

INPUTS = re.compile(r"\binputs\s*=\s*(\[[\s\S]*?)\n(?:results|for)\b")
RESULTS = re.compile(r"\bresults\s*=\s*\[[\s\S]*?]\s*(?=\n\S|\Z)")


def build_test(code: str, old_entry_point: str, new_entry_point: str, original_test: str) -> str:
    """Adapt ``original_test`` to the rewritten solution ``code``. Raises if ``code`` fails on an official input."""
    tree = ast.parse(original_test)
    if any(isinstance(node, ast.FunctionDef) and node.name == "ref_func" for node in tree.body):
        # Some tests compute expected outputs by calling an embedded reference implementation.
        test = _replace_ref_func(tree, code.replace(new_entry_point, "ref_func"))
    else:
        test = _replace_results(original_test, code, new_entry_point)
    return test.replace(old_entry_point, new_entry_point)


def _replace_ref_func(tree: ast.Module, ref_func: str) -> str:
    replacement = ast.parse(textwrap.dedent(ref_func)).body
    new_imports = {ast.dump(n) for n in replacement if isinstance(n, (ast.Import, ast.ImportFrom))}
    body: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)) and ast.dump(node) in new_imports:
            continue
        if isinstance(node, ast.FunctionDef) and node.name == "ref_func":
            body.extend(replacement)
        else:
            body.append(node)
    tree.body = body
    return ast.unparse(tree)


def _replace_results(test: str, code: str, entry_point: str) -> str:
    match = INPUTS.search(test)
    if not match:
        raise ValueError("'inputs =' assignment not found in the test code.")
    namespace: dict = {}
    exec(code, namespace)
    function = namespace[entry_point]
    results = []
    for args in _parse_inputs(match.group(1)):
        try:
            results.append(function(*args) if isinstance(args, (list, tuple)) else function(args))
        except Exception as e:
            raise ValueError(f"{type(e).__name__} on input {args!r}: {e}") from e
    literal = f"results = [{', '.join(map(repr, results))}]"
    if RESULTS.search(test):
        return RESULTS.sub(lambda _: literal, test, count=1)
    end = match.end(1)
    return f"{test[:end]}\n{literal}{test[end:]}"


def _parse_inputs(source: str) -> list:
    try:
        return ast.literal_eval(source)
    except (ValueError, SyntaxError):
        # ``literal_eval`` rejects inf and nan, which some official inputs contain.
        return eval(source, {"__builtins__": {}, "inf": float("inf"), "nan": float("nan")})
