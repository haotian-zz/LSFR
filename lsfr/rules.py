"""Sentence selection rules.

``selector`` is the method of the paper. The others are the training-free
alternatives of the ablation (Table 2): the leading sentence of the top
documents, cosine similarity to the question, MMR, and an off-the-shelf
cross-encoder. Every rule returns global sentence rows in selection order. A
pool with fewer sentences than requested yields all of them; sentences are
never repeated to fill the quota.
"""

from __future__ import annotations

import numpy as np

from .config import L_FEEDBACK, RERANKER_MODEL, RERANKER_REVISION
from .data.corpus import Corpus
from .pool import Pool, rank_pool

MMR_LAMBDA = 0.7
LEAD_DOCS = 3
RERANKER_MAX_LEN = 512


def by_score(scores: np.ndarray, pool: Pool, k: int = L_FEEDBACK) -> np.ndarray:
    """Rows of the ``k`` best-scored pool sentences."""
    if len(scores) != len(pool):
        raise ValueError(f"{len(scores)} scores for a pool of {len(pool)}")
    return pool.rows[rank_pool(scores, pool)[:min(k, len(pool))]]


def cosine(q_vec: np.ndarray, pool: Pool, vecs: np.ndarray,
           k: int = L_FEEDBACK) -> np.ndarray:
    """Sentences most similar to the question in the retrieval space."""
    return by_score(vecs @ np.asarray(q_vec, dtype=vecs.dtype), pool, k)


def mmr(q_vec: np.ndarray, pool: Pool, vecs: np.ndarray, k: int = L_FEEDBACK,
        lam: float = MMR_LAMBDA) -> np.ndarray:
    """Maximal marginal relevance over the pool sentences."""
    rel = vecs @ np.asarray(q_vec, dtype=vecs.dtype)
    k = min(k, len(pool))
    if k == 0:
        return np.zeros(0, dtype=np.int64)
    chosen = [int(rank_pool(rel, pool)[0])]
    while len(chosen) < k:
        redundancy = np.max(vecs @ vecs[chosen].T, axis=1)
        score = lam * rel - (1.0 - lam) * redundancy
        score[chosen] = -np.inf
        chosen.append(int(rank_pool(score, pool)[0]))
    return pool.rows[np.array(chosen, dtype=np.int64)]


def lead(corpus: Corpus, c0, n_docs: int = LEAD_DOCS) -> np.ndarray:
    """The first sentence of each of the top ``n_docs`` first-pass documents."""
    out = []
    for d in list(c0)[:n_docs]:
        rows = corpus.doc_rows(int(d))
        if len(rows) == 0:
            raise ValueError(f"document {d} has no sentences")
        out.append(int(rows[np.argmin(corpus.sentence_idx[rows])]))
    return np.asarray(out, dtype=np.int64)


class CrossEncoder:
    """Frozen ``bge-reranker-base`` scoring ``(question, "title: text")`` pairs.

    Only the second text is truncated. Half precision, no fine-tuning.
    """

    def __init__(self, device: str = "cuda", batch_size: int = 128,
                 half: bool = True):
        self.device, self.batch_size, self.half = device, batch_size, half
        self.tok = self.model = None

    def load(self) -> "CrossEncoder":
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(
            RERANKER_MODEL, revision=RERANKER_REVISION)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            RERANKER_MODEL, revision=RERANKER_REVISION,
            torch_dtype=torch.float16 if self.half else torch.float32,
        ).to(self.device).eval()
        return self

    def score(self, question: str, passages: list[str]) -> np.ndarray:
        """Raw logits, one per passage, in input order."""
        import torch

        out = np.empty(len(passages), dtype=np.float32)
        order = sorted(range(len(passages)), key=lambda i: -len(passages[i]))
        for a in range(0, len(order), self.batch_size):
            idx = order[a:a + self.batch_size]
            enc = self.tok([question] * len(idx), [passages[i] for i in idx],
                           padding=True, truncation="only_second",
                           max_length=RERANKER_MAX_LEN,
                           return_tensors="pt").to(self.device)
            with torch.inference_mode():
                out[np.asarray(idx)] = (
                    self.model(**enc).logits.view(-1).float().cpu().numpy())
        return out


def pair_text(title: str, text: str) -> str:
    return f"{title}: {text}"


def cross_encoder(scorer: CrossEncoder, corpus: Corpus, question: str, pool: Pool,
                  k: int = L_FEEDBACK) -> np.ndarray:
    """Pool sentences ranked by the off-the-shelf cross-encoder."""
    texts = [pair_text(corpus.title(int(pool.docs[int(rank)])), corpus.sentence(int(r)))
             for r, rank in zip(pool.rows, pool.doc_rank)]
    return by_score(scorer.score(question, texts), pool, k)
