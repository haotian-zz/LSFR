"""Readers for the official dataset files.

HotpotQA and 2WikiMultihopQA share one layout: ``context`` is a list of
``[title, [sentence, ...]]`` paragraphs and ``supporting_facts`` is a list of
``[title, sentence_id]`` pairs. The Parquet files of HotpotQA store the same
fields column-wise and are read back into that layout. MuSiQue stores
``paragraphs`` with a flag on the supporting ones. Every context paragraph of
every question becomes one source occurrence of the corpus.

``files`` maps a source split to the list of its raw files.
"""

from __future__ import annotations

import json
from pathlib import Path

SOURCE_SPLITS = ("train", "dev")


# ---- HotpotQA / 2WikiMultihopQA ---------------------------------------------
def _hotpot_rows(path: Path):
    """Rows of one raw file in the layout of the official JSON release."""
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(batch_size=2000):
            for r in batch.to_pylist():
                ctx, sup = r["context"], r["supporting_facts"]
                yield {"_id": r["id"], "question": r["question"], "answer": r["answer"],
                       "context": [[t, list(sents)]
                                   for t, sents in zip(ctx["title"], ctx["sentences"])],
                       "supporting_facts": [[t, int(i)] for t, i in
                                            zip(sup["title"], sup["sent_id"])]}
        return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, list)
    yield from data


def _split_rows(files: dict[str, list[Path]], read):
    for split in SOURCE_SPLITS:
        for path in files[split]:
            for row in read(path):
                yield split, row


def hotpot_style_occurrences(dataset: str, files: dict[str, list[Path]]):
    for split, row in _split_rows(files, _hotpot_rows):
        qid = row["_id"]
        for pos, ctx in enumerate(row["context"]):
            title, sentences = ctx[0], ctx[1]
            assert isinstance(title, str) and isinstance(sentences, list)
            yield {"qid": qid, "source_split": split, "source_position": pos,
                   "source_doc_id": f"{dataset}:{split}:{qid}:c{pos}",
                   "title": title, "sentences": sentences}


def hotpot_style_questions(files: dict[str, list[Path]]):
    """Yield one record per question with its context layout and supporting facts."""
    for split, row in _split_rows(files, _hotpot_rows):
        yield {"qid": row["_id"], "question": row["question"],
               "source_split": split,
               "answers": [row["answer"]] if row.get("answer") is not None else [],
               "contexts": [(pos, c[0], len(c[1]))
                            for pos, c in enumerate(row["context"])],
               "supporting_facts": [(sf[0], int(sf[1]))
                                    for sf in row["supporting_facts"]]}


def resolve_gold_positions(q: dict) -> list[int]:
    """Map each supporting ``(title, sentence_id)`` to one context position.

    A title that occurs twice in the same context is disambiguated by the
    sentence id being in range for exactly one of the paragraphs. The official
    2WikiMultihopQA release contains sentence ids past the end of a paragraph;
    the document-level gold is unaffected as long as the title is unique, so
    those are accepted. A title that is absent or stays ambiguous raises.
    """
    by_title: dict[str, list[tuple[int, int]]] = {}
    for pos, title, n_sents in q["contexts"]:
        by_title.setdefault(title, []).append((pos, n_sents))
    positions = []
    for title, sent_id in q["supporting_facts"]:
        cands = by_title.get(title)
        if not cands:
            raise ValueError(f"{q['qid']}: supporting title {title!r} not in context")
        if len(cands) > 1:
            in_range = [c for c in cands if 0 <= sent_id < c[1]]
            if len(in_range) != 1:
                raise ValueError(f"{q['qid']}: ambiguous supporting title {title!r}")
            pos = in_range[0][0]
        else:
            pos = cands[0][0]
        positions.append(pos)
    return sorted(set(positions))


# ---- MuSiQue ----------------------------------------------------------------
def _jsonl_rows(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def musique_occurrences(dataset: str, files: dict[str, list[Path]]):
    for split, row in _split_rows(files, _jsonl_rows):
        qid = row["id"]
        for para in row["paragraphs"]:
            pos = int(para["idx"])
            yield {"qid": qid, "source_split": split, "source_position": pos,
                   "source_doc_id": f"{dataset}:{split}:{qid}:p{pos}",
                   "title": para["title"], "text": para["paragraph_text"]}


def musique_questions(files: dict[str, list[Path]]):
    for split, row in _split_rows(files, _jsonl_rows):
        answers = [row["answer"]] if row.get("answer") is not None else []
        answers += [a for a in row.get("answer_aliases", []) if a not in answers]
        yield {"qid": row["id"], "question": row["question"],
               "source_split": split, "answers": answers,
               "answerable": bool(row.get("answerable", True)),
               "gold_positions": sorted(int(p["idx"]) for p in row["paragraphs"]
                                        if p.get("is_supporting"))}
