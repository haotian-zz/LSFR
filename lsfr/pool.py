"""The selector pool: every sentence of the top documents of C0."""

from __future__ import annotations

import numpy as np

from .config import K_DOC
from .data.corpus import Corpus


class Pool:
    """Sentences of the first ``k_doc`` documents of a ranking.

    Ordered by document rank, then by sentence position. ``rows`` are global
    sentence rows, ``doc_rank`` the rank of the document each sentence comes
    from and ``sent_idx`` its position inside that document.
    """

    def __init__(self, corpus: Corpus, docs, k_doc: int = K_DOC):
        self.docs = np.asarray(docs, dtype=np.int64)[:k_doc]
        rows, ranks = [], []
        for rank, d in enumerate(self.docs.tolist()):
            r = corpus.doc_rows(int(d))
            rows.append(r)
            ranks.extend([rank] * len(r))
        self.rows = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
        self.doc_rank = np.array(ranks, dtype=np.int32)
        self.sent_idx = corpus.sentence_idx[self.rows].astype(np.int32)

    def __len__(self) -> int:
        return len(self.rows)


def rank_pool(scores: np.ndarray, pool: Pool) -> np.ndarray:
    """Pool positions by descending score.

    Ties go to the better-ranked document, then to the earlier sentence.
    """
    return np.lexsort((pool.rows, pool.sent_idx, pool.doc_rank,
                       -np.asarray(scores, dtype=np.float64)))
