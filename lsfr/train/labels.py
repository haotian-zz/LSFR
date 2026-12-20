"""Probe labels for the sentence selector.

For every train question whose first pass misses gold documents, each sentence
s of the top 16 documents of C0 is tried as feedback on its own: the question
and s are encoded as one query, 20 documents outside C0 are retrieved, and

    y(q, s) = 1  iff  a gold document missing from C0 is among them.

The probe query is built the way it was for the released weights. BGE encodes
the text "<question> <sentence>" as a query (instruction once, cut at 384
tokens). MPNet uses the token-level packer of the second pass with that one
sentence. The labels do not depend on the training seed.

  data/<dataset>/train/<encoder>/labels/shard_XXXXX.parquet
      qid, sentence_row, doc_rank, sentence_idx, y, retrieved

This module is the first training stage that reads gold documents.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..config import FEEDBACK_MAX_LEN, K1, K_DOC, L_FEEDBACK
from ..data.prepare import load_gold
from ..metrics import state_of
from ..packer import pack
from ..pool import Pool
from .first_pass import FirstPass, train_dir

LABEL_SCHEMA = pa.schema([
    ("qid", pa.string()), ("sentence_row", pa.int64()), ("doc_rank", pa.int32()),
    ("sentence_idx", pa.int32()), ("y", pa.int8()),
    ("retrieved", pa.list_(pa.int64()))])
# Questions per shard. MPNet encodes a whole shard in length-sorted batches of
# 256, so its shard size also fixes the composition of those batches.
_SHARD_QUESTIONS = {"bge": 2_000, "mpnet": 512}
_MPNET_BATCH = 256


def first_pass_states(dataset: str, first_pass: FirstPass) -> dict[str, dict]:
    """Gold documents, those missing from C0 and the state, per question."""
    gold = load_gold(dataset)
    out = {}
    for qid, docs in first_pass.docs.items():
        c0 = set(docs.tolist())
        out[qid] = {"gold": gold[qid], "missing": sorted(set(gold[qid]) - c0),
                    "state": state_of(gold[qid], c0)}
    return out


def incomplete(states: dict[str, dict], qids: list[str]) -> list[str]:
    """The questions of ``qids`` whose first pass misses gold, sorted."""
    return sorted(q for q in qids if states[q]["missing"])


def _probe(retriever, shard: list[str], pools: list[Pool], first_pass: FirstPass,
           k1: int):
    """Second-pass results of every probe query, one list per question."""
    enc, corpus = retriever.encoder, retriever.corpus
    if enc.key == "mpnet":
        ids = [pack(enc.tokenizer, first_pass.questions[q],
                    [corpus.sentence(int(r))]).input_ids
               for q, pool in zip(shard, pools) for r in pool.rows]
        vecs = enc.encode_ids(ids, batch_size=_MPNET_BATCH).numpy()
        exclude = [first_pass.docs[q] for q, pool in zip(shard, pools)
                   for _ in pool.rows]
        found = retriever.searcher.topk_docs(vecs, k1, exclude=exclude)
        a = 0
        for pool in pools:
            yield found[a:a + len(pool)]
            a += len(pool)
        return
    for q, pool in zip(shard, pools):
        texts = [f"{first_pass.questions[q]} {corpus.sentence(int(r))}"
                 for r in pool.rows]
        vecs = enc.encode_queries(texts, max_length=FEEDBACK_MAX_LEN).numpy()
        yield retriever.searcher.topk_docs(
            vecs, k1, exclude=[first_pass.docs[q]] * len(pool))


def shard_rows(retriever, shard: list[str], first_pass: FirstPass,
               states: dict[str, dict], k_doc: int = K_DOC, k1: int = K1) -> list[dict]:
    """Label rows of a list of questions, in pool order."""
    pools = [Pool(retriever.corpus, first_pass.docs[q], k_doc) for q in shard]
    for q, pool in zip(shard, pools):
        if len(pool) < L_FEEDBACK:
            raise RuntimeError(f"{q}: the pool holds only {len(pool)} sentences")
    rows = []
    for q, pool, found in zip(shard, pools,
                              _probe(retriever, shard, pools, first_pass, k1)):
        missing = set(states[q]["missing"])
        for j, (docs, _scores) in enumerate(found):
            retrieved = [int(d) for d in docs]
            rows.append({"qid": q, "sentence_row": int(pool.rows[j]),
                         "doc_rank": int(pool.doc_rank[j]),
                         "sentence_idx": int(pool.sent_idx[j]),
                         "y": int(bool(missing & set(retrieved))),
                         "retrieved": retrieved})
    return rows


def build_labels(retriever, first_pass: FirstPass, states: dict[str, dict], *,
                 k_doc: int = K_DOC, k1: int = K1) -> Path:
    """Write the label shards. Finished shards are skipped on rerun."""
    dataset, key = retriever.dataset, retriever.encoder.key
    out = train_dir(dataset, key) / "labels"
    out.mkdir(parents=True, exist_ok=True)
    qids = incomplete(states, first_pass.qids["train"])
    size = _SHARD_QUESTIONS[key]
    shards = [qids[a:a + size] for a in range(0, len(qids), size)]
    for si, shard in enumerate(shards):
        path = out / f"shard_{si:05d}.parquet"
        if path.exists():
            continue
        rows = shard_rows(retriever, shard, first_pass, states, k_doc, k1)
        tmp = path.with_name(path.name + ".tmp")
        pq.write_table(pa.Table.from_pylist(rows, schema=LABEL_SCHEMA), tmp)
        tmp.replace(path)
        print(f"[labels] {dataset}/{key}: shard {si + 1}/{len(shards)}, "
              f"{len(rows)} sentences, {sum(r['y'] for r in rows)} positive",
              flush=True)
    return out


def load_labels(dataset: str, encoder: str) -> tuple[dict[str, dict], float]:
    """``qid -> {"y": float32 [J], "rows": int64 [J]}`` and the positive weight.

    The weight is (n - n_pos) / n_pos over all label rows.
    """
    paths = sorted((train_dir(dataset, encoder) / "labels").glob("shard_*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"no labels for {dataset}/{encoder}; run the labels stage")
    per: dict[str, dict] = {}
    n_rows = n_pos = 0
    for p in paths:
        t = pq.read_table(p, columns=["qid", "sentence_row", "y"])
        y = t["y"].to_numpy().astype(np.float32)
        rows = t["sentence_row"].to_numpy().astype(np.int64)
        qids = t["qid"].to_pylist()
        n_rows += len(y)
        n_pos += int(y.sum())
        a = 0
        while a < len(qids):
            b = a
            while b < len(qids) and qids[b] == qids[a]:
                b += 1
            assert qids[a] not in per
            per[qids[a]] = {"y": y[a:b], "rows": rows[a:b]}
            a = b
    if not 0 < n_pos < n_rows:
        raise RuntimeError(f"{n_pos} positive labels out of {n_rows}; both classes "
                           "are needed to train the teacher")
    return per, (n_rows - n_pos) / n_pos
