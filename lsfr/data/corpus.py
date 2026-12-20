"""Corpus construction and the on-disk sentence store.

The corpus of a dataset is the deduplicated union of every context paragraph of
its official train and dev questions. Paragraphs are deduplicated by the SHA-256
of their normalised text, and a document is identified by
``<dataset>:doc:<first 16 hex digits>``. ``doc_idx`` is the rank of that
identifier, so the numbering depends on the content only.

Normalisation: Unicode NFC. HotpotQA and 2WikiMultihopQA keep the sentences of
the release (each stripped, empty ones dropped, original sentence numbers kept).
MuSiQue paragraphs are split with spaCy ``en_core_web_sm`` 3.8.0.

Files written under ``<dataset>/corpus``:

  documents.parquet      doc_id, doc_idx, title, text_sha256, n_sentences
  sentences.text.bin     UTF-8 text of all sentences, in row order
  sentences_offsets.npy  int64 [n_sentences + 1] byte offsets into the blob
  sentence_idx.npy       int32 [n_sentences] sentence number inside its document
  doc_start.npy          int64 [n_docs + 1] first sentence row of each document
  occurrence_map.parquet (qid, context position) -> text_sha256

This module never reads gold labels.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..utils import sha256_file, sha256_text, write_json

SPACY_MODEL = "en_core_web_sm"
SPACY_MODEL_VERSION = "3.8.0"

DOCUMENTS_SCHEMA = pa.schema([
    ("doc_id", pa.string()), ("doc_idx", pa.int64()), ("title", pa.string()),
    ("text_sha256", pa.string()), ("n_sentences", pa.int32())])

OCCURRENCE_SCHEMA = pa.schema([
    ("qid", pa.string()), ("source_split", pa.string()),
    ("source_position", pa.int64()), ("text_sha256", pa.string())])

_NLP = None


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def native_sentences(sentences: list[str]) -> tuple[list[str], list[int]]:
    """NFC and strip each released sentence; drop empty ones, keep their numbers."""
    keep_text, keep_idx = [], []
    for i, s in enumerate(sentences):
        t = nfc(s).strip()
        if t:
            keep_text.append(t)
            keep_idx.append(i)
    return keep_text, keep_idx


def get_spacy():
    """The pinned sentence splitter. Another model version is another corpus."""
    global _NLP
    if _NLP is None:
        import spacy

        _NLP = spacy.load(SPACY_MODEL, disable=["ner"])
        meta = _NLP.meta
        if meta["version"] != SPACY_MODEL_VERSION:
            raise RuntimeError(
                f"{SPACY_MODEL}=={meta['version']} is installed, but the corpus "
                f"was built with {SPACY_MODEL_VERSION}")
    return _NLP


def canonical_doc_id(dataset: str, text_sha256: str) -> str:
    return f"{dataset}:doc:{text_sha256[:16]}"


def build_union_corpus(dataset: str, occurrences, out_dir: Path,
                       sentence_mode: str = "native") -> dict:
    """Deduplicate source occurrences and write the store.

    ``occurrences`` yields dicts with ``qid``, ``source_split``,
    ``source_position``, ``source_doc_id``, ``title`` and either ``sentences``
    (native mode) or ``text`` (spaCy mode). The representative occurrence of a
    document, which supplies its title, is the first one in the order
    (train before dev, qid, context position).
    """
    assert sentence_mode in ("native", "spacy")
    out_dir = Path(out_dir)
    by_hash: dict[str, dict] = {}
    occ_rows = []
    n_empty_dropped = 0
    split_rank = {"train": 0, "dev": 1}
    sent_cache: dict[str, tuple[list[str], list[int]]] = {}
    if sentence_mode == "spacy":
        # The document text is NFC(paragraph).strip(); the hash is over that
        # text and the sentences come from the pinned model on the same text.
        # A paragraph shared by many questions is parsed once.
        occurrences = list(occurrences)
        unique = sorted({nfc(o["text"]).strip() for o in occurrences})
        nlp = get_spacy()
        for text, doc in zip(unique, nlp.pipe(unique, batch_size=64)):
            keep_text, keep_idx = [], []
            for i, sent in enumerate(doc.sents):
                s = sent.text.strip()
                if s:
                    keep_text.append(s)
                    keep_idx.append(i)
            sent_cache[text] = (keep_text, keep_idx)
            if len(sent_cache) % 20000 == 0:
                print(f"[data] split {len(sent_cache)}/{len(unique)} paragraphs",
                      flush=True)
    for occ in occurrences:
        if sentence_mode == "native":
            sents, sidx = native_sentences(occ["sentences"])
            n_empty_dropped += len(occ["sentences"]) - len(sents)
            text = " ".join(sents)
        else:
            text = nfc(occ["text"]).strip()
            sents, sidx = sent_cache[text]
        h = sha256_text(text)
        key = (split_rank.get(occ["source_split"], 9), occ["qid"],
               occ["source_position"], occ["source_doc_id"])
        cur = by_hash.get(h)
        if cur is None or key < cur["rep_key"]:
            by_hash[h] = {"title": occ["title"], "sentences": sents,
                          "sentence_idx": sidx, "rep_key": key}
        occ_rows.append({"qid": occ["qid"], "source_split": occ["source_split"],
                         "source_position": occ["source_position"],
                         "text_sha256": h})
    prefixes: dict[str, str] = {}
    for h in by_hash:
        p = h[:16]
        if p in prefixes and prefixes[p] != h:
            raise RuntimeError(f"two documents share the identifier prefix {p}")
        prefixes[p] = h
    hashes = sorted(by_hash, key=lambda h: canonical_doc_id(dataset, h))
    docs = [{"doc_id": canonical_doc_id(dataset, h), "doc_idx": i,
             "title": by_hash[h]["title"], "text_sha256": h,
             "n_sentences": len(by_hash[h]["sentences"])}
            for i, h in enumerate(hashes)]
    manifest = _write_store(out_dir, docs,
                            [(by_hash[h]["sentences"], by_hash[h]["sentence_idx"])
                             for h in hashes])
    occ_path = out_dir / "occurrence_map.parquet"
    pq.write_table(pa.Table.from_pylist(occ_rows, schema=OCCURRENCE_SCHEMA),
                   occ_path)
    manifest.update({"dataset": dataset, "sentence_mode": sentence_mode,
                     "n_occurrences": len(occ_rows),
                     "n_empty_sentences_dropped": n_empty_dropped})
    write_json(out_dir / "corpus_manifest.json", manifest)
    return manifest


def _write_store(out_dir: Path, docs: list[dict], sent_lists) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(docs, schema=DOCUMENTS_SCHEMA),
                   out_dir / "documents.parquet")
    offsets = [0]
    sent_idx: list[int] = []
    doc_start = [0]
    pos = 0
    with open(out_dir / "sentences.text.bin", "wb") as blob:
        for sents, sidx in sent_lists:
            for s, si in zip(sents, sidx):
                enc = s.encode("utf-8")
                blob.write(enc)
                pos += len(enc)
                offsets.append(pos)
                sent_idx.append(si)
            doc_start.append(len(sent_idx))
    np.save(out_dir / "sentences_offsets.npy", np.array(offsets, dtype=np.int64))
    np.save(out_dir / "sentence_idx.npy", np.array(sent_idx, dtype=np.int32))
    np.save(out_dir / "doc_start.npy", np.array(doc_start, dtype=np.int64))
    return {"n_docs": len(docs), "n_sentences": len(sent_idx),
            "n_empty_docs": sum(1 for d in docs if d["n_sentences"] == 0),
            "sha256": corpus_digests(out_dir)}


def corpus_digests(cdir: Path) -> dict:
    """Content digests used to check a rebuilt corpus against the paper's."""
    cdir = Path(cdir)
    docs = pq.read_table(cdir / "documents.parquet",
                         columns=["text_sha256", "title"])
    return {
        "documents": sha256_text("\n".join(docs["text_sha256"].to_pylist())),
        "titles": sha256_text("\n".join(docs["title"].to_pylist())),
        "sentences_text": sha256_file(cdir / "sentences.text.bin"),
        "sentences_offsets": sha256_text(
            ",".join(map(str, np.load(cdir / "sentences_offsets.npy").tolist()))),
        "sentence_idx": sha256_text(
            ",".join(map(str, np.load(cdir / "sentence_idx.npy").tolist()))),
        "doc_start": sha256_text(
            ",".join(map(str, np.load(cdir / "doc_start.npy").tolist()))),
    }


class SentenceStore:
    """Memory-mapped access to sentence texts by global sentence row."""

    def __init__(self, cdir: Path):
        cdir = Path(cdir)
        self.offsets = np.load(cdir / "sentences_offsets.npy", mmap_mode="r")
        self.blob = np.memmap(cdir / "sentences.text.bin", dtype=np.uint8, mode="r")
        self.n = len(self.offsets) - 1

    def text(self, row: int) -> str:
        a, b = int(self.offsets[row]), int(self.offsets[row + 1])
        return bytes(self.blob[a:b]).decode("utf-8")


class Corpus:
    """Documents, sentences and titles of one dataset."""

    def __init__(self, cdir: Path):
        self.cdir = Path(cdir)
        docs = pq.read_table(self.cdir / "documents.parquet",
                             columns=["doc_id", "title", "text_sha256"])
        self._doc_id = docs["doc_id"].combine_chunks()
        self._title = docs["title"].combine_chunks()
        self._sha = docs["text_sha256"].combine_chunks()
        self.n_docs = docs.num_rows
        self.doc_start = np.load(self.cdir / "doc_start.npy")
        self.sentence_idx = np.load(self.cdir / "sentence_idx.npy")
        counts = np.diff(self.doc_start).astype(np.int64)
        self.doc_of_sentence = np.repeat(
            np.arange(self.n_docs, dtype=np.int32), counts)
        self.sentences = SentenceStore(self.cdir)
        self.n_sentences = self.sentences.n

    def title(self, doc_idx: int) -> str:
        return self._title[int(doc_idx)].as_py()

    def doc_id(self, doc_idx: int) -> str:
        return self._doc_id[int(doc_idx)].as_py()

    def text_sha256(self, doc_idx: int) -> str:
        return self._sha[int(doc_idx)].as_py()

    def doc_rows(self, doc_idx: int) -> np.ndarray:
        """Global sentence rows of a document, in sentence order."""
        a = int(self.doc_start[doc_idx])
        b = int(self.doc_start[doc_idx + 1])
        return np.arange(a, b, dtype=np.int64)

    def sentence(self, row: int) -> str:
        return self.sentences.text(int(row))

    def doc_text(self, doc_idx: int) -> str:
        return " ".join(self.sentence(r) for r in self.doc_rows(doc_idx))
