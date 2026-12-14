"""Similarity between a generated solution and the original reference solution (Section 3.1.1).

``S_i = (AST_i + Edit_i) / 2`` is the similarity used for HMI. The remaining functions are the
alternatives evaluated in the ablation study (Section 5.3, Figures 3 and 4).
"""
from __future__ import annotations

import ast
import hashlib
import os
import re
from collections import Counter
from functools import lru_cache

import Levenshtein

os.environ.setdefault("CONTINUOUS_EVAL_DO_NOT_TRACK", "true")
from continuous_eval.metrics.code.python import PythonASTSimilarity  # noqa: E402

_AST_METRIC = PythonASTSimilarity()
_TOKEN = re.compile(r"\w+|[^\w\s]")


def normalize_code(code: str) -> str:
    """Drop comments and formatting via an AST round trip; unparsable code is returned unchanged."""
    try:
        return ast.unparse(ast.parse(code))
    except (SyntaxError, ValueError, RecursionError):
        return code


def tokenize(code: str) -> list[str]:
    """Split code into identifiers/numbers and single punctuation characters."""
    return _TOKEN.findall(code)


def edit_similarity(candidate: str, reference: str, unit: str = "char") -> float:
    """``1 - Levenshtein / max length`` on normalized code.

    ``unit="char"`` is the setting behind every number reported in the paper;
    ``unit="token"`` measures the distance over code tokens instead.
    """
    a, b = normalize_code(reference), normalize_code(candidate)
    if unit == "token":
        a, b = tokenize(a), tokenize(b)
    elif unit != "char":
        raise ValueError(f"Unknown unit {unit!r}")
    if not a or not b:
        return 0.0
    return 1 - Levenshtein.distance(a, b) / max(len(a), len(b))


def ast_similarity(candidate: str, reference: str) -> float:
    """Normalized overlap of matched AST subtrees, in [0, 1]; 0 if the candidate does not parse."""
    try:
        score = _AST_METRIC(answer=candidate, ground_truth_answers=[reference])["Python_AST_Similarity"]
    except Exception:  # e.g. no comparable subtree in either program
        return 0.0
    # The library signals a syntax error with -1; the paper defines AST_i on [0, 1].
    return max(0.0, score)


def unified_similarity(ast_score: float, edit_score: float, ast_weight: float = 0.5) -> float:
    """Eq. 3 for ``ast_weight=0.5``; other weights give the curves in Figure 4."""
    return ast_weight * ast_score + (1 - ast_weight) * edit_score


# --------------------------------------------------------------------------- Figure 3 alternatives

def ngram_overlap(candidate: str, reference: str, n: int) -> float:
    """Fraction of the candidate's distinct token n-grams that also occur in the reference."""
    def grams(code: str) -> set[tuple[str, ...]]:
        tokens = tokenize(code)
        return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}

    cand = grams(candidate)
    return len(cand & grams(reference)) / len(cand) if cand else 0.0


def jaccard_similarity(candidate: str, reference: str) -> float:
    """Jaccard similarity of the two token multisets."""
    a, b = Counter(tokenize(candidate)), Counter(tokenize(reference))
    union = sum((a | b).values())
    return sum((a & b).values()) / union if union else 0.0


def minhash_similarity(candidate: str, reference: str, num_perm: int = 128) -> float:
    """MinHash estimate of :func:`jaccard_similarity` with ``num_perm`` hash functions."""
    def signature(code: str) -> list[int]:
        # Number repeated tokens so that the set of elements represents the multiset.
        elements = [f"{tok}\x00{i}" for tok, count in Counter(tokenize(code)).items() for i in range(count)]
        hashes = [int.from_bytes(hashlib.blake2b(e.encode(), digest_size=8).digest(), "big") for e in elements]
        return [min((a * h + b) % _PRIME for h in hashes) for a, b in _permutations(num_perm)] if hashes else []

    s, t = signature(candidate), signature(reference)
    return sum(x == y for x, y in zip(s, t)) / num_perm if s and t else 0.0


_PRIME = (1 << 89) - 1


@lru_cache
def _permutations(num_perm: int) -> list[tuple[int, int]]:
    def draw(tag: str, i: int) -> int:
        return int.from_bytes(hashlib.blake2b(f"{tag}{i}".encode(), digest_size=11).digest(), "big")

    return [(draw("a", i) % (_PRIME - 1) + 1, draw("b", i) % _PRIME) for i in range(num_perm)]


LEXICAL_VARIANTS = {
    "HMI-1-gram": lambda c, r: ngram_overlap(c, r, 1),
    "HMI-2-gram": lambda c, r: ngram_overlap(c, r, 2),
    "HMI-3-gram": lambda c, r: ngram_overlap(c, r, 3),
    "HMI-Jaccard": jaccard_similarity,
    "HMI-MinHash": minhash_similarity,
}


def embedding_similarities(pairs: list[tuple[str, str]], model_name: str, batch_size: int = 32) -> list[float]:
    """Cosine similarity of mean-pooled encoder embeddings for ``(candidate, reference)`` pairs, clipped to [0, 1]."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    def encode(texts: list[str]) -> torch.Tensor:
        chunks = []
        for i in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[i : i + batch_size], padding=True, truncation=True, max_length=512, return_tensors="pt"
            ).to(device)
            with torch.no_grad():
                hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            chunks.append(torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1).cpu())
        return torch.cat(chunks)

    cosine = (encode([c for c, _ in pairs]) * encode([r for _, r in pairs])).sum(-1)
    return cosine.clamp(0, 1).tolist()
