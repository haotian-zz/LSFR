"""Scoring of reading windows and answers. The only downstream module that
reads gold documents or gold answers.

Per question, for a window of K documents after reranking (K = 5, 10, 20):

  em{K}      1 if every gold document is in the window
  recall{K}  share of the gold documents in the window
  ndcg20, mrr20   over the 20-document window
  state      first-pass state of the candidate set's own C0 (``lsfr.metrics``)

and for the reader's answer on its window:

  answer_em, answer_f1   SQuAD-style: lower-case, drop punctuation and the
             articles a/an/the, collapse whitespace; exact match and token F1,
             each the maximum over the gold answers. A yes/no answer scores F1
             only on an exact match.

The gold answers are those of ``lsfr.data.prepare.load_answers``: the dataset's
answer, followed by the official aliases where the dataset ships them inside
the question file (MuSiQue). HotpotQA and 2WikiMultihopQA are scored against the
single answer string.

Aggregates are means over questions, overall and by first-pass state
(``em10`` on the complete questions is how often a complete C0 stays complete
in the window). A question without a prediction is left out of the answer means
and counted in ``n_missing_predictions``; it is never scored as zero.

A system with several seeds is contrasted through its per-question mean over
seeds, with the component bootstrap of ``lsfr.bootstrap``.
"""

from __future__ import annotations

import collections
import math
import re
import string

import numpy as np

from lsfr import bootstrap
from lsfr.metrics import STATES, state_of

from .rerank import window

K_EVAL = (5, 10, 20)           # window sizes of the retrieval metrics
RANK_DEPTH = 20                # depth of NDCG and MRR
ANSWER_KEYS = ("answer_em", "answer_f1")


def retrieval_keys(k_eval=K_EVAL) -> tuple[str, ...]:
    ks = sorted(set(k_eval) | {RANK_DEPTH})
    return tuple(f"{m}{k}" for k in ks for m in ("em", "recall")) + (
        f"ndcg{RANK_DEPTH}", f"mrr{RANK_DEPTH}")


RETRIEVAL_KEYS = retrieval_keys()


# ---- answers ------------------------------------------------------------------
def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def answer_em(pred: str, golds: list[str]) -> float:
    p = normalize_answer(pred)
    return float(max(p == normalize_answer(g) for g in golds))


def answer_f1(pred: str, golds: list[str]) -> float:
    def f1(p, g):
        pt, gt = normalize_answer(p).split(), normalize_answer(g).split()
        if normalize_answer(p) in ("yes", "no", "noanswer") or \
                normalize_answer(g) in ("yes", "no", "noanswer"):
            if normalize_answer(p) != normalize_answer(g):
                return 0.0
        common = collections.Counter(pt) & collections.Counter(gt)
        ns = sum(common.values())
        if ns == 0:
            return 0.0
        pr, rc = ns / len(pt), ns / len(gt)
        return 2 * pr * rc / (pr + rc)
    return float(max(f1(pred, g) for g in golds))


def hops(qid: str) -> str | None:
    """Hop count encoded in a MuSiQue question id (``2hop``, ``3hop``, ``4hop``)."""
    m = re.match(r"(\d)hop", qid)
    return f"{m.group(1)}hop" if m else None


# ---- windows ------------------------------------------------------------------
def window_metrics(gold, ranked: dict[int, list[int]]) -> dict:
    """Metrics of one question; ``ranked`` maps K to the window of K documents."""
    gold = {int(d) for d in gold}
    out = {}
    for k, docs in ranked.items():
        s = set(docs)
        out[f"em{k}"] = int(gold <= s)
        out[f"recall{k}"] = len(gold & s) / len(gold)
    top = ranked[RANK_DEPTH]
    dcg = sum(1 / math.log2(r + 1) for r, d in enumerate(top, 1) if d in gold)
    idcg = sum(1 / math.log2(r + 1) for r in range(1, min(len(gold), RANK_DEPTH) + 1))
    out[f"ndcg{RANK_DEPTH}"] = dcg / idcg
    out[f"mrr{RANK_DEPTH}"] = next(
        (1 / r for r, d in enumerate(top, 1) if d in gold), 0.0)
    return out


def score_windows(candidates: dict, scores: dict, gold: dict, rule: str,
                  k_eval=K_EVAL) -> dict[str, dict]:
    """``qid -> metrics`` of the windows of one candidate set under ``rule``."""
    ks = sorted(set(k_eval) | {RANK_DEPTH})
    per = {}
    for q, (c0, c1) in sorted(candidates.items()):
        ranked = {k: window(c0, c1, scores[q], rule, k) for k in ks}
        m = window_metrics(gold[q], ranked)
        m["state"] = state_of(gold[q], c0)
        per[q] = m
    return per


def score_answers(prompts: list[dict], answers: list[dict],
                  golds: dict[str, list[str]]) -> tuple[dict[str, dict], int]:
    """``qid -> {answer_em, answer_f1}`` and the number of unanswered prompts."""
    preds = {r["pid"]: r["pred"] for r in answers}
    per, missing = {}, 0
    for p in prompts:
        if p["pid"] not in preds:
            missing += 1
            continue
        pred, g = preds[p["pid"]], golds[p["qid"]]
        per[p["qid"]] = {"answer_em": answer_em(pred, g),
                         "answer_f1": answer_f1(pred, g)}
    return per, missing


def summarize(per: dict[str, dict], keys) -> dict:
    """Means over all questions and inside each first-pass state."""
    def means(rows):
        out = {"n": len(rows)}
        for k in keys:
            v = [m[k] for m in rows if m.get(k) is not None]
            out[k] = float(np.mean(v)) if v else None
        return out

    out = means(list(per.values()))
    out["by_state"] = {s: means([m for m in per.values() if m["state"] == s])
                       for s in STATES}
    by_hop: dict[str, list] = {}
    for q, m in per.items():
        if hops(q):
            by_hop.setdefault(hops(q), []).append(m)
    if by_hop:
        out["by_hop"] = {h: means(rows) for h, rows in sorted(by_hop.items())}
    return out


def score_run(dataset: str, candidates: dict, scores: dict, rule: str, *,
              prompts: list[dict] | None = None, answers: list[dict] | None = None,
              qids=None, k_eval=K_EVAL) -> tuple[dict, dict]:
    """Score one candidate set: ``(aggregate, per_question)``.

    ``qids`` restricts the scoring to a subset, e.g. the 200 timing questions.
    """
    from lsfr.data.prepare import load_answers, load_gold

    if qids is not None:
        keep = set(qids)
        candidates = {q: c for q, c in candidates.items() if q in keep}
    per = score_windows(candidates, scores, load_gold(dataset), rule, k_eval)
    keys = retrieval_keys(k_eval)
    missing = None
    if prompts is not None and answers is not None:
        prompts = [p for p in prompts if p["qid"] in per]
        ans, missing = score_answers(prompts, answers, load_answers(dataset))
        for q, v in ans.items():
            per[q].update(v)
        keys += ANSWER_KEYS
    agg = summarize(per, keys)
    agg.update({"dataset": dataset, "rule": rule, "n_missing_predictions": missing})
    return agg, per


# ---- contrasts ----------------------------------------------------------------
def contrast(dataset: str, a_paths: list, b_paths: list, metric: str = "answer_f1",
             *, by_state: bool = False, family_size: int | None = None,
             n_resamples: int = bootstrap.BOOTSTRAP_RESAMPLES,
             seed: int = bootstrap.BOOTSTRAP_SEED) -> dict:
    """System A minus system B on ``metric`` from their per-question files.

    Several files on one side are seeds of one system and are averaged per
    question. ``by_state`` adds one contrast per first-pass state of B's C0,
    each resampling only the components of that state.
    """
    kw = dict(family_size=family_size, n_resamples=n_resamples, seed=seed)
    out = {"all": bootstrap.contrast_files(dataset, a_paths, b_paths, metric, **kw)}
    if by_state:
        for s in STATES:
            out[s] = bootstrap.contrast_files(dataset, a_paths, b_paths, metric,
                                              state=s, **kw)
    return out
