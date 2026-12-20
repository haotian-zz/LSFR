"""Rerank a candidate set and cut the reading window.

The reranker is the frozen ``bge-reranker-base`` of ``lsfr.rules.CrossEncoder``
in half precision. It scores each ``(question, "title: document text")`` pair
once, truncating the document side at 512 tokens. A document's score does not
depend on the system that retrieved it: candidate files given together are
scored as one union per question, and ``reuse`` copies the scores of an earlier
file so that only documents never scored before are scored.

Two rules turn the scores into a window of ``k`` documents:

  protected  the ``k - 2`` best documents of C0 and the 2 best of C1, ordered
             by score. Documents of the second pass displace at most two
             first-pass documents. This is the rule of the paper's tables.
  pure       the ``k`` best of C0 and C1 together.

Ties go to the document that comes first in the candidate list (C0 before C1,
each in retrieval order). A candidate set without C1 is ranked by score under
either rule. This module never reads gold labels or answers.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from lsfr.config import dataset_dir
from lsfr.data.corpus import Corpus
from lsfr.rules import CrossEncoder, pair_text
from lsfr.utils import read_jsonl

RULES = ("protected", "pure")
PROTECTED_SLOTS = 2        # window places kept for C1 under the protected rule
K_WINDOW = 10              # documents the reader sees


def load_candidates(path, c0_only: bool = False) -> dict[str, tuple[list, list]]:
    """``qid -> (c0, c1)`` from a ``candidates.jsonl`` written by ``lsfr.run``.

    ``c0_only`` drops C1 (the "first 50 documents" row). A row with ``docs``
    instead of ``c0``/``c1`` is a pool without a second pass, such as the
    documents an agent kept; repeated documents keep their first position.
    """
    out = {}
    for r in read_jsonl(path):
        if "c0" in r:
            c0 = [int(d) for d in r["c0"]]
            c1 = [] if c0_only else [int(d) for d in r.get("c1", [])]
        else:
            c0, c1 = list(dict.fromkeys(int(d) for d in r["docs"])), []
        out[r["qid"]] = (c0, c1)
    return out


def load_scores(path) -> dict[str, dict[int, float]]:
    """``qid -> {doc_idx: logit}`` from a score file."""
    return {r["qid"]: dict(zip(r["docs"], r["logits"])) for r in read_jsonl(path)}


def load_corpus(dataset: str) -> Corpus:
    return Corpus(dataset_dir(dataset) / "corpus")


def passages(corpus: Corpus, docs) -> list[str]:
    """The reranker's text of each document: its title, a colon and its text."""
    return [pair_text(corpus.title(int(d)), corpus.doc_text(int(d))) for d in docs]


def score_candidates(dataset: str, candidate_sets: list[dict], out, *,
                     questions: dict[str, str] | None = None,
                     device: str | None = None, reuse=None,
                     scorer: CrossEncoder | None = None,
                     progress_every: int = 500) -> dict:
    """Write one logit per distinct ``(qid, document)`` of the candidate sets.

    ``out`` holds one row per question: ``qid``, ``docs`` (sorted) and
    ``logits``. Rows already in ``out`` are kept, so an interrupted run
    resumes. All candidate sets must cover the same questions.
    """
    from lsfr.data.prepare import load_questions
    from lsfr.utils import default_device

    out = Path(out)
    covered = {frozenset(c) for c in candidate_sets}
    if len(covered) != 1:
        raise ValueError("the candidate files cover different questions")
    qids = sorted(candidate_sets[0])
    questions = questions or load_questions(dataset)
    corpus = load_corpus(dataset)
    have = {r["qid"]: r for r in read_jsonl(out)} if out.exists() else {}
    prior = load_scores(reuse) if reuse is not None and Path(reuse).exists() else {}
    if scorer is None:
        device = device or default_device()
        half = str(device).startswith("cuda")
        if not half:
            print("[rerank] no GPU: scoring in float32; the paper used half "
                  "precision", flush=True)
        scorer = CrossEncoder(device, half=half).load()
    out.parent.mkdir(parents=True, exist_ok=True)
    n_new = n_reused = 0
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f:
        for i, q in enumerate(qids):
            docs = sorted({int(d) for c in candidate_sets for d in c[q][0] + c[q][1]})
            if q in have:
                if set(have[q]["docs"]) != set(docs):
                    raise RuntimeError(f"{q}: {out} holds scores of another "
                                       f"document set")
                continue
            known = prior.get(q, {})
            todo = [d for d in docs if d not in known]
            logits = scorer.score(questions[q], passages(corpus, todo)) if todo else []
            got = {**{d: known[d] for d in docs if d in known},
                   **{d: float(x) for d, x in zip(todo, logits)}}
            f.write(json.dumps({"qid": q, "docs": docs,
                                "logits": [float(got[d]) for d in docs]}) + "\n")
            n_new += len(todo)
            n_reused += len(docs) - len(todo)
            if progress_every and (i + 1) % progress_every == 0:
                f.flush()
                print(f"[rerank] {dataset}: {i + 1}/{len(qids)} questions, "
                      f"{n_new / (time.time() - t0):.0f} pairs/s", flush=True)
    return {"n_questions": len(qids), "n_new_pairs": n_new,
            "n_reused_pairs": n_reused, "out": str(out)}


# ---- the window ---------------------------------------------------------------
def _order(docs: list[int], scores: dict[int, float], pos: dict[int, int]) -> list[int]:
    return sorted(docs, key=lambda d: (-scores[int(d)], pos[int(d)]))


def window(c0, c1, scores: dict[int, float], rule: str = "protected",
           k: int = K_WINDOW) -> list[int]:
    """The ``k`` documents one question hands to the reader, best first."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    cand = [int(d) for d in c0] + [int(d) for d in c1]
    pos = {d: i for i, d in enumerate(cand)}
    if rule == "pure" or not c1:
        return _order(cand, scores, pos)[:k]
    n1 = min(PROTECTED_SLOTS, len(c1), k)
    a = _order([int(d) for d in c0], scores, pos)[:k - n1]
    b = _order([int(d) for d in c1], scores, pos)[:n1]
    return _order(a + b, scores, pos)


def windows(candidates: dict, scores: dict, rule: str = "protected",
            k: int = K_WINDOW) -> dict[str, list[int]]:
    """``qid -> window`` for every question of one candidate set."""
    return {q: window(c0, c1, scores[q], rule, k)
            for q, (c0, c1) in sorted(candidates.items())}
