"""Build everything that depends only on the official dataset files.

``prepare(dataset)`` downloads the raw files, builds the union corpus, maps the
supporting facts to gold documents, assigns the splits and compares the result
with the digests of the corpus and splits used in the paper.

Outputs under ``data/<dataset>/``:

  corpus/            see lsfr.data.corpus
  questions.parquet  qid, question, split, component, answers
  gold.parquet       qid, doc_idx (one row per gold document)
  manifest.json      sizes and digests

Gold documents are written to their own file. Retrieval code never opens it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ..config import DATASETS, dataset_dir
from ..utils import read_json, write_json
from . import adapters, sources, splits
from .corpus import Corpus, build_union_corpus, corpus_digests

QUESTIONS_SCHEMA = pa.schema([
    ("qid", pa.string()), ("question", pa.string()), ("split", pa.string()),
    ("component", pa.string()), ("answers", pa.list_(pa.string()))])

GOLD_SCHEMA = pa.schema([("qid", pa.string()), ("doc_idx", pa.int64())])

EXPECTED_PATH = Path(__file__).with_name("expected.json")


def _occurrence_doc_map(corpus: Corpus) -> dict[tuple[str, int], int]:
    occ = pq.read_table(corpus.cdir / "occurrence_map.parquet")
    idx_of = {corpus.text_sha256(i): i for i in range(corpus.n_docs)}
    return {(q, int(p)): idx_of[h]
            for q, p, h in zip(occ["qid"].to_pylist(),
                               occ["source_position"].to_pylist(),
                               occ["text_sha256"].to_pylist())}


def _questions_and_gold(dataset: str, files: dict[str, list[Path]], corpus: Corpus):
    occ_map = _occurrence_doc_map(corpus)
    questions, gold = {}, {}
    if dataset == "musique":
        for q in adapters.musique_questions(files):
            if not q["answerable"]:
                continue
            if not q["gold_positions"]:
                raise RuntimeError(f"{q['qid']}: answerable without supporting paragraphs")
            questions[q["qid"]] = q
            gold[q["qid"]] = sorted({occ_map[(q["qid"], p)]
                                     for p in q["gold_positions"]})
    else:
        for q in adapters.hotpot_style_questions(files):
            positions = adapters.resolve_gold_positions(q)
            questions[q["qid"]] = q
            gold[q["qid"]] = sorted({occ_map[(q["qid"], p)] for p in positions})
    return questions, gold


def prepare(dataset: str, *, download: bool = True, check: bool = True) -> dict:
    spec = DATASETS[dataset]
    root = dataset_dir(dataset)
    cdir = root / "corpus"
    files = sources.fetch(dataset, download=download)
    if not (cdir / "corpus_manifest.json").exists():
        print(f"[data] building the {spec.name} corpus", flush=True)
        if dataset == "musique":
            occ = adapters.musique_occurrences(dataset, files)
        else:
            occ = adapters.hotpot_style_occurrences(dataset, files)
        build_union_corpus(dataset, occ, cdir, sentence_mode=spec.sentence_mode)
    corpus = Corpus(cdir)
    questions, gold = _questions_and_gold(dataset, files, corpus)
    source_split = {q: r["source_split"] for q, r in questions.items()}
    split_of, component_of = splits.assign_splits(gold, source_split, spec.split_rule)

    q_rows = [{"qid": q, "question": r["question"], "split": split_of[q],
               "component": component_of[q], "answers": r["answers"]}
              for q, r in questions.items()]
    g_rows = [{"qid": q, "doc_idx": d} for q in questions for d in gold[q]]
    pq.write_table(pa.Table.from_pylist(q_rows, schema=QUESTIONS_SCHEMA),
                   root / "questions.parquet")
    pq.write_table(pa.Table.from_pylist(g_rows, schema=GOLD_SCHEMA),
                   root / "gold.parquet")
    manifest = {"dataset": dataset, "n_docs": corpus.n_docs,
                "n_sentences": corpus.n_sentences,
                "corpus_sha256": corpus_digests(cdir),
                "splits": splits.split_digest(split_of),
                "n_excluded_train_questions":
                    sum(1 for s in split_of.values() if s == "excluded")}
    write_json(root / "manifest.json", manifest)
    if check:
        verify(dataset, manifest)
    print(f"[data] {spec.name}: {corpus.n_docs} documents, "
          f"{corpus.n_sentences} sentences, "
          + ", ".join(f"{k} {v['n']}" for k, v in manifest["splits"].items()),
          flush=True)
    return manifest


def verify(dataset: str, manifest: dict | None = None) -> None:
    """Compare a prepared dataset with the corpus and splits of the paper."""
    manifest = manifest or read_json(dataset_dir(dataset) / "manifest.json")
    expected = read_json(EXPECTED_PATH)[dataset]
    problems = []
    for key in ("n_docs", "n_sentences"):
        if manifest[key] != expected[key]:
            problems.append(f"{key}: {manifest[key]} != {expected[key]}")
    for key, want in expected["corpus_sha256"].items():
        if manifest["corpus_sha256"].get(key) != want:
            problems.append(f"corpus digest {key} differs")
    for part, want in expected["splits"].items():
        got = manifest["splits"][part]
        if got != want:
            problems.append(f"split {part}: {json.dumps(got)} != {json.dumps(want)}")
    if problems:
        raise RuntimeError(
            f"{dataset}: the prepared data differs from the paper's:\n  "
            + "\n  ".join(problems))


# ---- readers ----------------------------------------------------------------
def load_questions(dataset: str, split: str | None = None) -> dict[str, str]:
    """``qid -> question text``, optionally restricted to one split."""
    t = pq.read_table(dataset_dir(dataset) / "questions.parquet",
                      columns=["qid", "question", "split"])
    return {q: text for q, text, s in zip(t["qid"].to_pylist(),
                                          t["question"].to_pylist(),
                                          t["split"].to_pylist())
            if split is None or s == split}


def split_qids(dataset: str, split: str) -> list[str]:
    return sorted(load_questions(dataset, split))


def load_components(dataset: str) -> dict[str, str]:
    t = pq.read_table(dataset_dir(dataset) / "questions.parquet",
                      columns=["qid", "component"])
    return dict(zip(t["qid"].to_pylist(), t["component"].to_pylist()))


def load_answers(dataset: str) -> dict[str, list[str]]:
    t = pq.read_table(dataset_dir(dataset) / "questions.parquet",
                      columns=["qid", "answers"])
    return dict(zip(t["qid"].to_pylist(), t["answers"].to_pylist()))


def load_gold(dataset: str) -> dict[str, list[int]]:
    """``qid -> sorted gold doc_idx``. Only training labels and evaluation use it."""
    t = pq.read_table(dataset_dir(dataset) / "gold.parquet")
    out: dict[str, list[int]] = {}
    for q, d in zip(t["qid"].to_pylist(), t["doc_idx"].to_pylist()):
        out.setdefault(q, []).append(int(d))
    return {q: sorted(v) for q, v in out.items()}
