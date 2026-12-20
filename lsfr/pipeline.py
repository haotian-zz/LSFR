"""Two-pass retrieval.

``Retriever`` bundles what both passes share for one dataset: the corpus, the
frozen encoder, the sentence index and exact search. ``LSFR`` runs the method:

  1. encode the question and retrieve C0, the top 50 documents;
  2. pool the sentences of the top 16 documents of C0 and pick 3 of them;
  3. pack the question with those sentences and encode the result;
  4. optionally pass the vector through the calibrator;
  5. retrieve C1, the top 20 documents outside C0.

``one_pass`` is the control that spends the same 70 documents in one search.
No function in this module can reach gold labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from . import rules
from .calibrator import Calibrator
from .config import (DATASETS, K0, K1, K_DOC, K_TOTAL, L_FEEDBACK, dataset_dir,
                     index_dir)
from .data.corpus import Corpus
from .encoders import Encoder
from .index import ExactSearcher, SentenceIndex
from .packer import pack
from .pool import Pool
from .selector import score_pool
from .utils import default_device
from .windows import WindowBuilder

RULES = ("selector", "cosine", "mmr", "lead", "cross_encoder")


class Retriever:
    def __init__(self, dataset: str, encoder: str = "bge", device: str | None = None):
        assert dataset in DATASETS, dataset
        self.dataset = dataset
        self.device = device or default_device()
        self.corpus = Corpus(dataset_dir(dataset) / "corpus")
        self.encoder = Encoder(encoder, self.device).load()
        self.index = SentenceIndex(index_dir(dataset, encoder), device=self.device)
        if self.index.n != self.corpus.n_sentences:
            raise RuntimeError(
                f"the index holds {self.index.n} sentences but the corpus has "
                f"{self.corpus.n_sentences}; rebuild the index")
        self.searcher = ExactSearcher(self.index, self.corpus.doc_of_sentence,
                                      self.corpus.n_docs)

    def encode_question(self, question: str) -> np.ndarray:
        return self.encoder.encode_question(question)

    def search(self, vec: np.ndarray, k: int, exclude=None):
        """Top ``k`` documents for one query vector: ``(doc_idx, scores)`` lists."""
        ex = [np.asarray(exclude, dtype=np.int64)] if exclude is not None else None
        (docs, scores), = self.searcher.topk_docs(vec[None, :], k, exclude=ex)
        return [int(d) for d in docs], [float(s) for s in scores]

    def feedback_vector(self, question: str, rows):
        """Pack the question with the sentences at ``rows`` and encode it."""
        sentences = [self.corpus.sentence(int(r)) for r in rows]
        packed = pack(self.encoder.tokenizer, self.encoder.instruction + question,
                      sentences)
        z0 = self.encoder.encode_ids([packed.input_ids]).numpy()[0]
        return np.ascontiguousarray(z0, dtype=np.float32), packed


def one_pass(retriever: Retriever, question: str, k0: int = K0, k1: int = K1) -> dict:
    """One search for ``k0 + k1`` documents, reported as (C0, C1) for scoring."""
    docs, _ = retriever.search(retriever.encode_question(question), k0 + k1)
    return {"c0": docs[:k0], "c1": docs[k0:]}


@dataclass
class LSFR:
    """Lightweight selective feedback retrieval for one dataset.

    ``rule`` chooses how the feedback sentences are selected; ``"selector"``
    needs ``selector`` and ``selector_tokenizer``, ``"cross_encoder"`` needs
    ``cross_encoder``. ``calibrator=None`` sends the packed query to the second
    pass unchanged.
    """

    retriever: Retriever
    selector: torch.nn.Module | None = None
    selector_tokenizer: object | None = None
    calibrator: Calibrator | None = None
    cross_encoder: rules.CrossEncoder | None = None
    rule: str = "selector"
    n_feedback: int = L_FEEDBACK
    k_doc: int = K_DOC
    k0: int = K0
    k1: int = K1
    _builder: WindowBuilder | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}")
        if self.rule == "selector":
            if self.selector is None or self.selector_tokenizer is None:
                raise ValueError("the selector rule needs a selector and its tokenizer")
            self._builder = WindowBuilder(self.selector_tokenizer, self.retriever.corpus)
        if self.rule == "cross_encoder" and self.cross_encoder is None:
            raise ValueError("the cross_encoder rule needs a CrossEncoder")

    # ---- the pieces ----------------------------------------------------------
    def select(self, question: str, q_vec: np.ndarray, c0: list[int]) -> np.ndarray:
        """Global rows of the feedback sentences, in selection order."""
        rt = self.retriever
        if self.rule == "lead":
            return rules.lead(rt.corpus, c0, self.n_feedback)
        pool = Pool(rt.corpus, c0, self.k_doc)
        if len(pool) == 0:
            return np.zeros(0, dtype=np.int64)
        if self.rule == "selector":
            logits = score_pool(self.selector, self._builder, question, pool, rt.device)
            return rules.by_score(logits, pool, self.n_feedback)
        if self.rule == "cross_encoder":
            return rules.cross_encoder(self.cross_encoder, rt.corpus, question, pool,
                                       self.n_feedback)
        vecs = rt.index.gather(pool.rows)
        if self.rule == "cosine":
            return rules.cosine(q_vec, pool, vecs, self.n_feedback)
        return rules.mmr(q_vec, pool, vecs, self.n_feedback)

    def calibrate(self, z0: np.ndarray) -> np.ndarray:
        if self.calibrator is None:
            return z0
        with torch.no_grad():
            z = self.calibrator(torch.from_numpy(z0[None, :]).to(self.retriever.device))
        return np.ascontiguousarray(z.cpu().numpy()[0], dtype=np.float32)

    # ---- the method ----------------------------------------------------------
    def retrieve(self, question: str) -> dict:
        rt = self.retriever
        q_vec = rt.encode_question(question)
        c0, _ = rt.search(q_vec, self.k0)
        rows = self.select(question, q_vec, c0)
        z0, packed = rt.feedback_vector(question, rows)
        c1, _ = rt.search(self.calibrate(z0), self.k1, exclude=c0)
        return {"c0": c0, "c1": c1,
                "feedback_rows": [int(r) for r in rows],
                "feedback_tokens": len(packed.input_ids),
                "feedback_sha256": packed.input_ids_sha256}


assert K_TOTAL == K0 + K1
