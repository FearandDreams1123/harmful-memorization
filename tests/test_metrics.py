import pytest

from hmi.metrics import compute_hmi, is_competent, relative_accuracy_drop
from hmi.similarity import (
    ast_similarity,
    edit_similarity,
    jaccard_similarity,
    minhash_similarity,
    ngram_overlap,
    unified_similarity,
)

FIRST = "def first_digit(n):\n    return int(str(n)[0])"
LAST = "def last_digit(n):\n    return int(str(n)[-1])"


def results(n_solved: int, n_total: int) -> dict[str, bool]:
    return {str(i): i < n_solved for i in range(n_total)}


def test_relative_accuracy_drop():
    assert relative_accuracy_drop(0.5, 0.4) == pytest.approx(0.2)
    assert relative_accuracy_drop(0.5, 0.6) == 0  # rewriting did not hurt


def test_hmi_and_ihmi():
    original = {"a": True, "b": True, "c": False, "d": False}
    rewritten = {"a": True, "b": False, "c": False, "d": False}
    s = compute_hmi(original, rewritten, {"a": 0.8, "b": 0.6, "c": 0.4, "d": 0.2})
    assert s.similarity == pytest.approx(0.5)      # mean over all rewritten tasks
    assert s.rad == pytest.approx(0.5)
    assert s.hmi == pytest.approx(0.25)
    assert s.ihmi == pytest.approx(0.6 / 2)        # only "b" regressed; two tasks were solved originally


def test_hmi_rejects_mismatched_tasks():
    with pytest.raises(ValueError):
        compute_hmi({"a": True}, {"b": True}, {"a": 0.5})


@pytest.mark.parametrize(
    "n_solved, n_total, competent",
    [
        (50, 378, True),
        (49, 378, False),    # fewer than 50 solved tasks
        (114, 1140, True),
        (113, 1140, False),  # below 10% accuracy, as Qwen-2.5-0.5B-Instruct on BigCodeBench
    ],
)
def test_competence_threshold(n_solved, n_total, competent):
    assert is_competent(results(n_solved, n_total)) is competent


def test_similarity_range():
    for f in (ast_similarity, edit_similarity, jaccard_similarity, minhash_similarity):
        assert f(FIRST, FIRST) == pytest.approx(1.0)
        assert 0 < f(LAST, FIRST) < 1
    assert ngram_overlap(FIRST, FIRST, 3) == 1
    assert unified_similarity(0.2, 0.6) == pytest.approx(0.4)


def test_unparsable_code():
    broken = "def f(:"
    assert ast_similarity(broken, FIRST) == 0  # continuous-eval returns -1
    assert 0 <= edit_similarity(broken, FIRST) <= 1
    assert edit_similarity("", FIRST) == 0


def test_edit_similarity_ignores_comments_and_formatting():
    assert edit_similarity("def first_digit(n):  # comment\n\n\n    return int( str(n)[0] )", FIRST) == 1


def test_minhash_approximates_jaccard():
    assert minhash_similarity(LAST, FIRST, num_perm=1024) == pytest.approx(jaccard_similarity(LAST, FIRST), abs=0.06)
