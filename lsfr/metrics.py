"""Evaluation of candidate sets.

A question has one set of gold documents G. Its first-pass state is

  complete  G is inside C0
  partial   some but not all of G is inside C0
  zero      none of G is inside C0

Metrics, per question:

  EM@50    1 if G is inside C0
  EM@70    1 if G is inside C0 ∪ C1
  PR@20    share of the gold documents missing from C0 that C1 recovers;
           defined only for partial and zero questions

Aggregates are means over questions; PR@20 is averaged over the questions
where it is defined and never zero-filled.
"""

from __future__ import annotations

import numpy as np

from .config import K0, K1

STATES = ("complete", "partial", "zero")


class CandidateError(ValueError):
    """A candidate set breaks the K0 + K1 budget."""


def check_candidates(c0, c1, k0: int = K0, k1: int = K1) -> None:
    """C0 and C1 hold exactly ``k0`` and ``k1`` distinct, disjoint documents."""
    c0, c1 = [int(x) for x in c0], [int(x) for x in c1]
    if len(c0) != k0 or len(set(c0)) != k0:
        raise CandidateError(f"C0 must hold {k0} distinct documents, got {len(set(c0))}")
    if len(c1) != k1 or len(set(c1)) != k1:
        raise CandidateError(f"C1 must hold {k1} distinct documents, got {len(set(c1))}")
    if set(c0) & set(c1):
        raise CandidateError("C1 repeats documents of C0")


def state_of(gold, c0) -> str:
    gold, c0 = {int(x) for x in gold}, {int(x) for x in c0}
    if not gold:
        raise ValueError("question without gold documents")
    missing = gold - c0
    if not missing:
        return "complete"
    return "partial" if gold & c0 else "zero"


def question_metrics(gold, c0, c1) -> dict:
    gold = {int(x) for x in gold}
    c0s, c1s = {int(x) for x in c0}, {int(x) for x in c1}
    missing = gold - c0s
    return {"state": state_of(gold, c0s),
            "n_missing": len(missing),
            "em50": int(gold <= c0s),
            "em70": int(gold <= (c0s | c1s)),
            "pr20": (len(missing & c1s) / len(missing)) if missing else None}


def aggregate(per_question: dict[str, dict]) -> dict:
    def mean(values):
        values = [v for v in values if v is not None]
        return float(np.mean(values)) if values else None

    by_state = {s: [m for m in per_question.values() if m["state"] == s]
                for s in STATES}
    out = {"n": len(per_question)}
    out.update({f"n_{s}": len(by_state[s]) for s in STATES})
    out["em50"] = mean(m["em50"] for m in per_question.values())
    out["em70"] = mean(m["em70"] for m in per_question.values())
    out["pr20"] = mean(m["pr20"] for m in per_question.values())
    out["pr20_partial"] = mean(m["pr20"] for m in by_state["partial"])
    out["pr20_zero"] = mean(m["pr20"] for m in by_state["zero"])
    return out


def evaluate(candidates: dict[str, dict], gold: dict[str, list[int]],
             k0: int = K0, k1: int = K1) -> tuple[dict, dict]:
    """Score ``qid -> {"c0": [...], "c1": [...]}``.

    Returns ``(aggregate, per_question)``.
    """
    per = {}
    for qid, rec in candidates.items():
        check_candidates(rec["c0"], rec["c1"], k0, k1)
        per[qid] = question_metrics(gold[qid], rec["c0"], rec["c1"])
    return aggregate(per), per
