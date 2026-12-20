"""Unit tests of the pieces that need no pretrained model."""

from __future__ import annotations

import numpy as np
import pytest


# ---- packer -----------------------------------------------------------------
def test_proportional_deletions_sum_and_floor():
    from lsfr.packer import proportional_deletions

    assert proportional_deletions([10, 20, 30], 0) == [0, 0, 0]
    d = proportional_deletions([10, 20, 30], 12)
    assert sum(d) == 12 and d == [2, 4, 6]
    d = proportional_deletions([1, 50, 3], 40)
    assert sum(d) == 40 and d[0] == 0          # a one-token sentence is never emptied
    d = proportional_deletions([5, 5, 5], 2)   # ties go to the earlier sentence
    assert d == [1, 1, 0]


class _Tok:
    """Whitespace tokenizer with the three special ids the packer needs."""
    cls_token_id, sep_token_id, pad_token_id, unk_token_id = 101, 102, 0, 100

    def encode(self, text, add_special_tokens=False):
        return [1000 + (hash(w) % 5000) for w in text.split()]

    def convert_tokens_to_ids(self, token):
        return 1


def test_pack_keeps_question_and_budget():
    from lsfr.config import FEEDBACK_MAX_LEN
    from lsfr.packer import pack

    tok = _Tok()
    q = " ".join(f"q{i}" for i in range(20))
    sents = [" ".join(f"a{i}" for i in range(300)), " ".join(f"b{i}" for i in range(150)),
             "short one"]
    p = pack(tok, q, sents)
    assert len(p.input_ids) == FEEDBACK_MAX_LEN
    assert p.input_ids[0] == tok.cls_token_id and p.input_ids[-1] == tok.sep_token_id
    assert p.input_ids[1:21] == tok.encode(q)
    assert sum(p.sentence_tokens_kept) == FEEDBACK_MAX_LEN - 2 - 20
    assert min(p.sentence_tokens_kept) >= 1
    assert pack(tok, q, []).input_ids == [101] + tok.encode(q) + [102]


# ---- selector windows -------------------------------------------------------
def test_windows_markers_and_token_types():
    from lsfr.config import WINDOW_MAX_LEN
    from lsfr.windows import build_doc_windows

    q, title = list(range(200, 210)), list(range(300, 304))
    sents = [list(range(400, 400 + n)) for n in (30, 120, 150, 400, 5)]
    ids, tt, markers = build_doc_windows(q, title, sents, cls_id=1, sep_id=2, marker_id=9)
    assert len(markers) == len(sents)
    for w, p in markers:
        assert ids[w][p] == 9
    for w_ids, w_tt in zip(ids, tt):
        assert len(w_ids) == len(w_tt) <= WINDOW_MAX_LEN
        assert w_ids[:1 + len(q) + 1] == [1] + q + [2]
        assert w_tt[:len(q) + 2] == [0] * (len(q) + 2) and set(w_tt[len(q) + 2:]) == {1}
    assert len(ids) == 4                       # the 400-token sentence gets its own window


# ---- data: corpus, gold, splits ---------------------------------------------
def test_toy_dataset_roundtrip(toy_dataset):
    from lsfr.data import prepare
    from lsfr.data.corpus import Corpus

    corpus = Corpus(toy_dataset / "corpus")
    assert corpus.n_docs > 0 and corpus.n_sentences == 3 * corpus.n_docs
    assert corpus.doc_of_sentence[corpus.doc_rows(5)].tolist() == [5, 5, 5]
    gold = prepare.load_gold("toy")
    dev = prepare.split_qids("toy", "dev")
    assert len(dev) == 8 and all(len(gold[q]) == 2 for q in dev)
    q = prepare.load_questions("toy")
    assert set(q) == set(gold)
    # documents are ranked by their content hash
    ids = [corpus.doc_id(i) for i in range(corpus.n_docs)]
    assert ids == sorted(ids)


def test_splits_never_share_gold():
    from lsfr.data.splits import assign_splits, build_components

    gold = {"a": [1, 2], "b": [2, 3], "c": [9], "d": [3, 4], "e": [7], "f": [7, 8]}
    source = {"a": "train", "b": "train", "c": "train", "d": "dev", "e": "train",
              "f": "train"}
    comps = build_components(gold)
    assert comps["a"] == ["a", "b", "d"] and comps["e"] == ["e", "f"]
    for rule in ("hash_mod", "greedy_fill"):
        split_of, comp_of = assign_splits(gold, source, rule)
        assert split_of["d"] == "dev"
        assert split_of["a"] == split_of["b"] == "excluded"
        assert split_of["e"] == split_of["f"] and comp_of["f"] == "e"


# ---- exact search -----------------------------------------------------------
def test_exact_search_max_over_sentences(tmp_path):
    from lsfr.index import ExactSearcher, SentenceIndex
    from lsfr.utils import write_json

    rng = np.random.default_rng(0)
    emb = rng.standard_normal((30, 768)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    np.save(tmp_path / "part-00000.npy", emb)
    write_json(tmp_path / "manifest.json",
               {"n_sentences": 30, "shard_rows": 1_000_000, "n_shards": 1})
    doc_of = np.repeat(np.arange(10), 3).astype(np.int32)
    searcher = ExactSearcher(SentenceIndex(tmp_path, "cpu"), doc_of, 10)
    q = emb[[4, 17]]
    (d0, s0), (d1, s1) = searcher.topk_docs(q, 3)
    assert d0[0] == 1 and d1[0] == 5 and s0[0] == pytest.approx(1.0, abs=1e-5)
    brute = (emb @ q[0]).reshape(10, 3).max(axis=1)
    assert d0.tolist() == np.lexsort((np.arange(10), -brute))[:3].tolist()
    (d2, _), = searcher.topk_docs(q[:1], 3, exclude=[d0[:2]])
    assert not set(d2.tolist()) & set(d0[:2].tolist()) and d2[0] == d0[2]


# ---- metrics ----------------------------------------------------------------
def test_metrics_states_and_pr20():
    from lsfr.metrics import aggregate, question_metrics, state_of

    assert state_of([1, 2], [1, 2, 3]) == "complete"
    assert state_of([1, 2], [1, 3]) == "partial"
    assert state_of([1, 2], [3]) == "zero"
    m = question_metrics([1, 2, 5], c0=[1, 9], c1=[2, 7])
    assert m == {"state": "partial", "n_missing": 2, "em50": 0, "em70": 0, "pr20": 0.5}
    agg = aggregate({"a": question_metrics([1], [1], [2]),
                     "b": m, "c": question_metrics([4], [1], [4])})
    assert agg["n_complete"] == agg["n_partial"] == agg["n_zero"] == 1
    assert agg["em70"] == pytest.approx(2 / 3) and agg["pr20"] == pytest.approx(0.75)
    assert agg["pr20_zero"] == 1.0
