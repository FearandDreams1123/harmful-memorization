"""PPO reward: 1 if the generated solution passes all unit tests, else 0 (Table 13)."""
from hmi.generation import get_sanitizer


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    question, test, entry_point = extra_info["question"], extra_info["test"], extra_info["entry_point"]
    sanitize = get_sanitizer(data_source)
    if data_source == "bigcodebench":
        from hmi.execution.bigcodebench import check, with_starter

        # As at inference time, the prompt contributes the starter code to the sanitized solution.
        solution = sanitize(question + solution_str, entry_point)
        return float(check(with_starter(question, solution), test, entry_point)[0])
    from hmi.execution.mbppplus import check

    return float(check(f"{sanitize(solution_str, entry_point)}\n{test}", timeout=10) == "passed")
