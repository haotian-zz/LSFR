"""First-pass candidates of the training questions.

C0, the top 50 documents of the question under a frozen encoder, is computed
once for the train and validation questions of a dataset. Labels, selector
training and calibrator training all start from this cache:

  data/<dataset>/train/<encoder>/c0.parquet            qid, split, docs, scores
  data/<dataset>/train/<encoder>/question_vectors.npy  one row per parquet row

Padding changes the last bits of a vector, so the questions are batched the
way they were for the released weights: BGE in batches of 32 over the sorted
ids of each split, MPNet in batches of 384 over all questions by decreasing
length. This module never reads gold labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .. import config
from ..config import EMB_DIM, K0
from ..data.prepare import load_questions
from ..encoders import Encoder
from ..pipeline import Retriever

SPLITS = ("train", "validation")
C0_SCHEMA = pa.schema([("qid", pa.string()), ("split", pa.string()),
                       ("docs", pa.list_(pa.int64())),
                       ("scores", pa.list_(pa.float32()))])
_QUESTION_BATCH = {"bge": 32, "mpnet": 384}
_SEARCH_BATCH = 512


# ---- locations --------------------------------------------------------------
def train_dir(dataset: str, encoder: str) -> Path:
    """Training caches of one (dataset, encoder) pair."""
    return config.dataset_dir(dataset) / "train" / encoder


def seed_dir(dataset: str, encoder: str, seed: int) -> Path:
    """Training caches that depend on the seed."""
    return train_dir(dataset, encoder) / f"seed{seed}"


def output_dir(encoder: str, dataset: str, seed: int) -> Path:
    """Trained weights, in the layout ``lsfr.checkpoints`` reads."""
    return config.OUT_DIR / "train" / encoder / dataset / f"seed{seed}"


# ---- the cache --------------------------------------------------------------
@dataclass
class FirstPass:
    """The cached first pass of the train and validation questions."""

    qids: dict[str, list[str]]       # split -> sorted question ids
    questions: dict[str, str]        # qid -> question text
    docs: dict[str, np.ndarray]      # qid -> C0, int64 [k0], best first
    scores: dict[str, np.ndarray]    # qid -> float32 [k0]
    vectors: np.ndarray              # question vectors, float32 [n, 768]
    row: dict[str, int]              # qid -> row of ``vectors``

    def vector(self, qid: str) -> np.ndarray:
        return np.ascontiguousarray(self.vectors[self.row[qid]], dtype=np.float32)


def question_vectors(encoder: Encoder, texts: dict[str, str],
                     qids: dict[str, list[str]], file_order: list[str]) -> np.ndarray:
    """Encode the questions; rows follow the train ids, then the validation ids."""
    order = [q for s in SPLITS for q in qids[s]]
    row = {q: i for i, q in enumerate(order)}
    size = _QUESTION_BATCH[encoder.key]
    if encoder.key == "mpnet":
        by_length = sorted(file_order, key=lambda q: -len(texts[q]))
        batches = [by_length[a:a + size] for a in range(0, len(by_length), size)]
    else:
        batches = [qids[s][a:a + size] for s in SPLITS
                   for a in range(0, len(qids[s]), size)]
    out = np.empty((len(order), EMB_DIM), dtype=np.float32)
    for batch in batches:
        vecs = encoder.encode_queries([texts[q] for q in batch])
        out[[row[q] for q in batch]] = vecs.numpy()
    return out


def build_first_pass(retriever: Retriever, k0: int = K0) -> Path:
    """Retrieve C0 for the train and validation questions. Skipped when cached."""
    dataset, encoder = retriever.dataset, retriever.encoder
    out = train_dir(dataset, encoder.key)
    path, vec_path = out / "c0.parquet", out / "question_vectors.npy"
    if path.exists() and vec_path.exists():
        print(f"[first-pass] {dataset}/{encoder.key}: cached", flush=True)
        return path
    by_split = {s: load_questions(dataset, s) for s in SPLITS}
    texts = {q: t for s in SPLITS for q, t in by_split[s].items()}
    qids = {s: sorted(by_split[s]) for s in SPLITS}
    file_order = [q for q in load_questions(dataset) if q in texts]
    print(f"[first-pass] {dataset}/{encoder.key}: encoding {len(texts)} questions",
          flush=True)
    vecs = question_vectors(encoder, texts, qids, file_order)

    order = [(s, q) for s in SPLITS for q in qids[s]]
    rows = []
    for a in range(0, len(order), _SEARCH_BATCH):
        found = retriever.searcher.topk_docs(vecs[a:a + _SEARCH_BATCH], k0)
        for (split, qid), (docs, scores) in zip(order[a:a + _SEARCH_BATCH], found):
            rows.append({"qid": qid, "split": split, "docs": docs.tolist(),
                         "scores": scores.tolist()})
        if (a // _SEARCH_BATCH) % 20 == 0:
            print(f"[first-pass] {dataset}/{encoder.key}: {len(rows)}/{len(order)}",
                  flush=True)

    out.mkdir(parents=True, exist_ok=True)
    tmp = vec_path.with_name("question_vectors.tmp.npy")
    np.save(tmp, vecs)
    tmp.replace(vec_path)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema=C0_SCHEMA), tmp)
    tmp.replace(path)
    return path


def load_first_pass(dataset: str, encoder: str) -> FirstPass:
    out = train_dir(dataset, encoder)
    if not (out / "c0.parquet").exists():
        raise FileNotFoundError(
            f"no first pass for {dataset}/{encoder}; run the first-pass stage")
    t = pq.read_table(out / "c0.parquet")
    qid, split = t["qid"].to_pylist(), t["split"].to_pylist()
    return FirstPass(
        qids={s: [q for q, sp in zip(qid, split) if sp == s] for s in SPLITS},
        questions={q: text for s in SPLITS
                   for q, text in load_questions(dataset, s).items()},
        docs={q: np.asarray(d, dtype=np.int64)
              for q, d in zip(qid, t["docs"].to_pylist())},
        scores={q: np.asarray(s, dtype=np.float32)
                for q, s in zip(qid, t["scores"].to_pylist())},
        vectors=np.load(out / "question_vectors.npy", mmap_mode="r"),
        row={q: i for i, q in enumerate(qid)})
