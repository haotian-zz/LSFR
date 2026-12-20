"""Selector input windows.

Each pool document becomes one or more windows of at most 256 tokens:

    [CLS] question [SEP] title [SEP] [unused0] s1 [unused0] s2 ... [SEP]

The marker token ``[unused0]`` precedes every sentence, and the selector reads
its score at that position, so one forward pass scores all sentences of a
document. Rules:

* the question is cut to 62 tokens and the title to 32;
* token type 0 covers [CLS], the question and the first [SEP]; the rest is 1;
* windows are filled greedily with whole sentences; a document that needs more
  than one window repeats the question and the title in each;
* a sentence longer than a whole window opens a new window and is cut on the
  right. Only the selector sees the cut text; the feedback text is built from
  the original sentence.
"""

from __future__ import annotations

import numpy as np

from .config import WINDOW_MAX_LEN, WINDOW_Q_MAX, WINDOW_TITLE_MAX
from .data.corpus import Corpus
from .pool import Pool

MARKER_TOKEN = "[unused0]"


def build_doc_windows(q_ids: list[int], title_ids: list[int],
                      sent_ids: list[list[int]], cls_id: int, sep_id: int,
                      marker_id: int):
    """Windows of one (question, document) pair.

    Returns ``(input_ids, token_type_ids, marker_pos)`` where ``marker_pos``
    holds one ``(window, position)`` pair per sentence.
    """
    assert len(q_ids) <= WINDOW_Q_MAX and len(title_ids) <= WINDOW_TITLE_MAX
    header = [cls_id] + q_ids + [sep_id] + title_ids + [sep_id]
    header_tt = [0] * (2 + len(q_ids)) + [1] * (len(title_ids) + 1)
    budget = WINDOW_MAX_LEN - len(header) - 1      # room left before the final [SEP]
    assert budget >= 2, "the question and title leave no room for a sentence"

    windows_ids: list[list[int]] = []
    windows_tt: list[list[int]] = []
    marker_pos: list[tuple[int, int]] = []
    cur: list[int] = []
    cur_markers: list[int] = []

    def flush():
        if not cur:
            return
        w = len(windows_ids)
        ids = header + cur + [sep_id]
        assert len(ids) <= WINDOW_MAX_LEN
        windows_ids.append(ids)
        windows_tt.append(header_tt + [1] * (len(cur) + 1))
        for rel in cur_markers:
            marker_pos.append((w, len(header) + rel))
        cur.clear()
        cur_markers.clear()

    for ids in sent_ids:
        block = [marker_id] + list(ids)
        if len(block) > budget:
            flush()
            block = block[:budget]
        if cur and len(cur) + len(block) > budget:
            flush()
        cur_markers.append(len(cur))
        cur.extend(block)
    flush()

    assert len(marker_pos) == len(sent_ids), "a sentence lost its marker"
    return windows_ids, windows_tt, marker_pos


class WindowBuilder:
    """Tokenises questions, titles and sentences and assembles pool windows."""

    def __init__(self, tokenizer, corpus: Corpus, cache_size: int = 2_000_000):
        self.tok = tokenizer
        self.corpus = corpus
        self.cls_id = tokenizer.cls_token_id
        self.sep_id = tokenizer.sep_token_id
        self.pad_id = tokenizer.pad_token_id
        self.marker_id = tokenizer.convert_tokens_to_ids(MARKER_TOKEN)
        assert isinstance(self.marker_id, int) and self.marker_id >= 0
        assert self.marker_id != tokenizer.unk_token_id
        self._titles: dict[int, list[int]] = {}
        self._sents: dict[int, list[int]] = {}
        self._cache_size = cache_size

    def question_ids(self, question: str) -> list[int]:
        return self.tok.encode(question, add_special_tokens=False)[:WINDOW_Q_MAX]

    def title_ids(self, doc_idx: int) -> list[int]:
        v = self._titles.get(doc_idx)
        if v is None:
            v = self.tok.encode(self.corpus.title(doc_idx),
                                add_special_tokens=False)[:WINDOW_TITLE_MAX]
            self._titles[doc_idx] = v
        return v

    def sentence_ids(self, row: int) -> list[int]:
        v = self._sents.get(row)
        if v is None:
            if len(self._sents) >= self._cache_size:
                self._sents.clear()
            v = self.tok.encode(self.corpus.sentence(row), add_special_tokens=False)
            self._sents[row] = v
        return v

    def build(self, question: str, pool: Pool):
        """All windows of a pool.

        Returns ``(input_ids, token_type_ids, markers)``; ``markers[j]`` is the
        ``(window, position)`` of pool sentence ``j``.
        """
        q = self.question_ids(question)
        ids_all, tt_all, markers = [], [], []
        for rank, d in enumerate(pool.docs.tolist()):
            sel = pool.doc_rank == rank
            rows = pool.rows[sel]
            if len(rows) == 0:
                continue
            assert (pool.sent_idx[sel] == np.sort(pool.sent_idx[sel])).all()
            ids, tt, pos = build_doc_windows(
                q, self.title_ids(int(d)), [self.sentence_ids(int(r)) for r in rows],
                self.cls_id, self.sep_id, self.marker_id)
            base = len(ids_all)
            ids_all.extend(ids)
            tt_all.extend(tt)
            markers.extend((base + w, p) for w, p in pos)
        assert len(markers) == len(pool)
        return ids_all, tt_all, markers
