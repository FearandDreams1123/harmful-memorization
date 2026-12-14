"""Relative accuracy drop, HMI and iHMI (Section 3.1.1, Appendix H)."""
from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

# Competence threshold (Appendix H): RAD and HMI are "N/A" unless both conditions hold.
MIN_ACCURACY = 0.10
MIN_SOLVED = 50


def accuracy(passed: dict[str, bool]) -> float:
    """Pass@1 over a task set."""
    return sum(passed.values()) / len(passed)


def relative_accuracy_drop(acc_original: float, acc_variant: float) -> float:
    """Eq. 5 (and Eq. 8 for the rewording control): ``max(0, 1 - Acc(T_variant) / Acc(T_ori))``."""
    return max(0.0, 1 - acc_variant / acc_original) if acc_original else 0.0


def is_competent(passed_original: dict[str, bool]) -> bool:
    return accuracy(passed_original) >= MIN_ACCURACY and sum(passed_original.values()) >= MIN_SOLVED


@dataclass
class HMIScores:
    n_tasks: int
    acc_original: float
    acc_rewritten: float
    similarity: float            # Sim(T_rew), Eq. 4
    competent: bool              # False -> report RAD, HMI and iHMI as N/A
    rad: float                   # Eq. 5
    hmi: float                   # Eq. 6
    ihmi: float                  # Eq. 7


def compute_hmi(
    passed_original: dict[str, bool],
    passed_rewritten: dict[str, bool],
    similarity: dict[str, float],
) -> HMIScores:
    """Corpus-level HMI and instance-level iHMI. All three arguments are keyed by task id."""
    if not (passed_original.keys() == passed_rewritten.keys() == similarity.keys()):
        raise ValueError("Original results, rewritten results and similarities must cover the same tasks.")
    acc_ori, acc_rew = accuracy(passed_original), accuracy(passed_rewritten)
    rad = relative_accuracy_drop(acc_ori, acc_rew)
    sim = mean(similarity.values())
    solved = [t for t, ok in passed_original.items() if ok]
    return HMIScores(
        n_tasks=len(similarity),
        acc_original=acc_ori,
        acc_rewritten=acc_rew,
        similarity=sim,
        competent=is_competent(passed_original),
        rad=rad,
        hmi=sim * rad,
        # Drop_k = 1 iff a task solved in its original form is failed after rewriting.
        ihmi=mean(similarity[t] * (not passed_rewritten[t]) for t in solved) if solved else 0.0,
    )
