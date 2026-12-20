"""Sentence index and exact document search.

Every corpus sentence is embedded once. A document is scored by its best
sentence, so a query is compared with all sentence vectors and the scores are
reduced to one maximum per document. The search is exact (float32 inner
products, no approximate index); ties are broken by the smaller ``doc_idx``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import torch

from .config import EMB_DIM, index_dir
from .data.corpus import Corpus
from .encoders import Encoder
from .utils import read_json, sha256_file, write_json

SHARD_ROWS = 1_000_000
MANIFEST = "manifest.json"

# Batching used when the indexes of the paper were built. Padding changes the
# last bits of a vector, so the same batching is kept to rebuild them exactly.
_BATCHING = {"bge": {"batch_size": 256, "sort_by_length": False},
             "mpnet": {"batch_size": 384, "sort_by_length": True}}


def build_index(dataset: str, encoder: Encoder, corpus: Corpus,
                out: Path | None = None) -> dict:
    """Embed every sentence of the corpus. Finished shards are skipped on rerun."""
    out = Path(out or index_dir(dataset, encoder.key))
    out.mkdir(parents=True, exist_ok=True)
    cfg = _BATCHING[encoder.key]
    bs = cfg["batch_size"]
    n = corpus.n_sentences
    n_shards = (n + SHARD_ROWS - 1) // SHARD_ROWS
    shards = []
    for si in range(n_shards):
        path = out / f"part-{si:05d}.npy"
        meta = out / f"part-{si:05d}.json"
        if path.exists() and meta.exists():
            shards.append(read_json(meta))
            continue
        a, b = si * SHARD_ROWS, min((si + 1) * SHARD_ROWS, n)
        arr = np.empty((b - a, EMB_DIM), dtype=np.float32)
        texts = [corpus.sentence(r) for r in range(a, b)]
        order = list(range(b - a))
        if cfg["sort_by_length"]:
            order.sort(key=lambda i: -len(texts[i]))
        for i in range(0, b - a, bs):
            idx = order[i:i + bs]
            arr[idx] = encoder.encode_sentences([texts[j] for j in idx]).numpy()
            if (i // bs) % 400 == 0:
                print(f"[index] {dataset}/{encoder.key} shard {si + 1}/{n_shards}: "
                      f"{i + len(idx)}/{b - a}", flush=True)
        assert np.isfinite(arr).all()
        tmp = path.with_name(path.name + ".tmp.npy")
        np.save(tmp, arr)
        tmp.replace(path)
        rec = {"shard": si, "row_start": a, "row_end": b,
               "sha256": sha256_file(path)}
        write_json(meta, rec)
        shards.append(rec)
    manifest = {"dataset": dataset, "encoder": encoder.spec.model_id,
                "revision": encoder.spec.revision, "pooling": encoder.spec.pooling,
                "n_sentences": n, "dim": EMB_DIM, "dtype": "float32",
                "shard_rows": SHARD_ROWS, "n_shards": n_shards, "shards": shards}
    write_json(out / MANIFEST, manifest)
    return manifest


class SentenceIndex:
    """The sentence vectors of one corpus.

    The files stay memory-mapped on the host; ``shards`` copies them to the
    search device once, so a search never pays for moving the corpus.
    """

    def __init__(self, path: Path, device: str = "cpu"):
        path = Path(path)
        man = read_json(path / MANIFEST)
        self.n = int(man["n_sentences"])
        self.device = device
        self.shard_rows = int(man["shard_rows"])
        self.parts = [np.load(path / f"part-{si:05d}.npy", mmap_mode="r")
                      for si in range(man["n_shards"])]
        assert sum(len(p) for p in self.parts) == self.n
        self._device_shards = None

    def gather(self, rows) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        out = np.empty((len(rows), EMB_DIM), dtype=np.float32)
        shard = rows // self.shard_rows
        for s in np.unique(shard):
            sel = shard == s
            out[sel] = self.parts[int(s)][rows[sel] - int(s) * self.shard_rows]
        return out

    def shards(self):
        """``(first_row, tensor on the search device)`` for every shard."""
        if self._device_shards is None:
            with warnings.catch_warnings():
                # The parts are read-only memory maps; they are only copied to
                # the device here, never written through the tensor.
                warnings.filterwarnings("ignore", message=".*not writable.*")
                self._device_shards = [
                    (si * self.shard_rows,
                     torch.from_numpy(np.ascontiguousarray(part)).to(self.device))
                    for si, part in enumerate(self.parts)]
        return self._device_shards


class ExactSearcher:
    """Exact top-k documents by maximum sentence similarity."""

    def __init__(self, index: SentenceIndex, doc_of_sentence: np.ndarray,
                 n_docs: int, q_chunk: int = 256):
        self.index = index
        self.device = index.device
        self.n_docs = int(n_docs)
        self.q_chunk = q_chunk
        self.doc_of = torch.from_numpy(
            doc_of_sentence.astype(np.int64)).to(self.device)
        torch.backends.cuda.matmul.allow_tf32 = False

    def topk_docs(self, queries: np.ndarray, k: int, exclude=None):
        """Return, per query, ``(doc_idx int64 [k], score float32 [k])``.

        ``exclude`` optionally lists, per query, documents that may not be
        returned; the second pass uses it to search outside C0.
        """
        n_q = len(queries)
        results: list = [None] * n_q
        for a in range(0, n_q, self.q_chunk):
            qb = torch.from_numpy(np.ascontiguousarray(
                queries[a:a + self.q_chunk], dtype=np.float32)).to(self.device)
            nb = qb.shape[0]
            best = torch.full((nb, self.n_docs), float("-inf"), device=self.device)
            for row0, emb in self.index.shards():
                scores = qb @ emb.T
                idx = self.doc_of[row0:row0 + emb.shape[0]].unsqueeze(0).expand(nb, -1)
                best.scatter_reduce_(1, idx, scores, reduce="amax", include_self=True)
                del scores
            for j in range(nb):
                b = a + j
                row = best[j]
                if exclude is not None and len(exclude[b]) > 0:
                    row = row.clone()
                    row[torch.from_numpy(np.asarray(
                        exclude[b], dtype=np.int64)).to(self.device)] = float("-inf")
                kk = min(self.n_docs, max(4 * k, k))
                v, i = torch.topk(row, kk)
                v, i = v.cpu().numpy(), i.cpu().numpy()
                finite = np.isfinite(v)
                v, i = v[finite], i[finite]
                order = np.lexsort((i, -v))[:k]    # score descending, then doc_idx
                if len(order) < k:
                    raise RuntimeError(f"only {len(order)} of {k} documents available")
                results[b] = (i[order].astype(np.int64), v[order].astype(np.float32))
            del best, qb
        return results
