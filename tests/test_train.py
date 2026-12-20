"""Tests of the training code.

Everything but the last test runs without a pretrained model: encoders and
searchers are replaced by small stand-ins. The last test, marked ``models``,
trains every stage for one epoch on the toy dataset on a CPU.
"""

from __future__ import annotations

import hashlib
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch


# ---- stand-ins --------------------------------------------------------------
def _hash_vector(text: str) -> np.ndarray:
    seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
    v = np.random.default_rng(seed).normal(size=768).astype(np.float32)
    return v / np.linalg.norm(v)


class _Tok:
    """Whitespace tokenizer with the special ids the packer needs."""
    cls_token_id, sep_token_id, pad_token_id = 101, 102, 0

    def encode(self, text, add_special_tokens=False):
        return [1000 + int(hashlib.sha256(w.encode()).hexdigest()[:6], 16) % 5000
                for w in text.split()]


class _Encoder:
    """A frozen encoder whose vectors are a hash of the input; records its calls."""
    instruction = ""

    def __init__(self, key: str):
        self.key, self.tokenizer = key, _Tok()
        self.text_calls, self.id_calls = [], []

    def encode_queries(self, texts, max_length=64):
        self.text_calls.append((list(texts), max_length))
        return torch.from_numpy(np.stack([_hash_vector(t) for t in texts]))

    def encode_ids(self, input_ids, batch_size=128):
        self.id_calls.append(([list(x) for x in input_ids], batch_size))
        return torch.from_numpy(np.stack([_hash_vector(str(x)) for x in input_ids]))


class _Searcher:
    """Pseudo-random documents outside ``exclude``, a function of the query."""

    def __init__(self, n_docs: int):
        self.n_docs, self.calls = n_docs, 0

    def topk_docs(self, queries, k, exclude=None):
        self.calls += 1
        out = []
        for i, q in enumerate(queries):
            banned = set() if exclude is None else {int(d) for d in exclude[i]}
            seed = int.from_bytes(hashlib.sha256(np.asarray(q).tobytes()).digest()[:4],
                                  "big")
            order = np.random.default_rng(seed).permutation(self.n_docs).tolist()
            docs = [d for d in order if d not in banned][:k]
            out.append((np.array(docs, dtype=np.int64),
                        np.linspace(1.0, 0.0, k).astype(np.float32)))
        return out


def _random_index(tmp_path, n_docs: int, seed: int = 0):
    """A sentence index of random unit vectors with 1 to 4 sentences per document."""
    from lsfr.index import SentenceIndex
    from lsfr.utils import write_json

    rng = np.random.default_rng(seed)
    counts = rng.integers(1, 5, size=n_docs)
    doc_start = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    emb = rng.normal(size=(int(doc_start[-1]), 768)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    path = tmp_path / "index"
    path.mkdir()
    np.save(path / "part-00000.npy", emb)
    write_json(path / "manifest.json", {"n_sentences": len(emb),
                                        "shard_rows": 1_000_000, "n_shards": 1})
    corpus = SimpleNamespace(
        n_docs=n_docs, doc_start=doc_start,
        doc_rows=lambda d: np.arange(doc_start[d], doc_start[d + 1], dtype=np.int64))
    return SentenceIndex(path, device="cpu"), corpus, emb


def _synthetic_states(n_questions: int, n_docs: int, seed: int = 0):
    """Questions with a 50-document C0 and 2 or 3 gold documents, 1 or 2 missing."""
    rng = np.random.default_rng(seed)
    table, ids = {}, {}
    for i in range(n_questions):
        docs = rng.permutation(n_docs)[:54].tolist()
        c0, outside = docs[:50], docs[50:]
        n_missing = 1 + i % 2
        gold = sorted(c0[10:11 + i % 2] + outside[:n_missing])
        qid = f"q{i:03d}"
        ids[qid] = ["nat"]
        table[(qid, "nat")] = {"c0": c0, "gold": gold, "weight": 1.0,
                               "missing": sorted(set(gold) - set(c0))}
    return table, ids


# ---- first pass -------------------------------------------------------------
def test_question_batching_follows_the_encoder():
    from lsfr.train.first_pass import question_vectors

    rng = np.random.default_rng(0)
    names = [f"q{i:04d}" for i in rng.permutation(500)]
    texts = {q: "w " * int(rng.integers(3, 40)) + q for q in names}
    qids = {"train": sorted(names[:420]), "validation": sorted(names[420:])}
    order = qids["train"] + qids["validation"]

    bge = _Encoder("bge")
    out = question_vectors(bge, texts, qids, names)
    assert [len(t) for t, _ in bge.text_calls] == [32] * 13 + [4] + [32] * 2 + [16]
    assert bge.text_calls[0][0] == [texts[q] for q in qids["train"][:32]]
    assert bge.text_calls[14][0] == [texts[q] for q in qids["validation"][:32]]
    assert all(np.array_equal(out[i], _hash_vector(texts[q])) for i, q in enumerate(order))

    mpnet = _Encoder("mpnet")
    out = question_vectors(mpnet, texts, qids, names)
    assert [len(t) for t, _ in mpnet.text_calls] == [384, 116]
    by_length = sorted(names, key=lambda q: -len(texts[q]))    # stable in file order
    assert mpnet.text_calls[0][0] == [texts[q] for q in by_length[:384]]
    assert all(np.array_equal(out[i], _hash_vector(texts[q])) for i, q in enumerate(order))


def test_first_pass_cache_and_gold_isolation(toy_dataset, monkeypatch):
    import inspect

    from lsfr.data import prepare
    from lsfr.data.corpus import Corpus
    from lsfr.train import first_pass as fp

    def no_gold(dataset):
        raise AssertionError("the first pass read gold documents")

    assert "gold" not in inspect.getsource(fp).split('"""', 2)[2]
    monkeypatch.setattr(prepare, "load_gold", no_gold)
    corpus = Corpus(toy_dataset / "corpus")
    rt = SimpleNamespace(dataset="toy", corpus=corpus, encoder=_Encoder("bge"),
                         searcher=_Searcher(corpus.n_docs))
    fp.build_first_pass(rt, k0=7)
    cache = fp.load_first_pass("toy", "bge")
    train = prepare.load_questions("toy", "train")
    assert cache.qids == {"train": sorted(train), "validation": []}
    for qid in cache.qids["train"]:
        vec = _hash_vector(train[qid])
        assert np.array_equal(cache.vector(qid), vec)
        (docs, scores), = rt.searcher.topk_docs(vec[None, :], 7)
        assert np.array_equal(cache.docs[qid], docs)
        assert np.array_equal(cache.scores[qid], scores)
        assert cache.questions[qid] == train[qid]
    calls = rt.searcher.calls
    fp.build_first_pass(rt, k0=7)                 # cached: no new search
    assert rt.searcher.calls == calls


# ---- labels -----------------------------------------------------------------
def _toy_first_pass(corpus, k0: int = 50):
    """A hand-made C0 per train question: complete, partial and zero states."""
    from lsfr.data import prepare
    from lsfr.train.first_pass import FirstPass

    gold = prepare.load_gold("toy")
    questions = prepare.load_questions("toy", "train")
    docs = {}
    for i, qid in enumerate(sorted(questions)):
        keep = gold[qid][:(2, 1, 0)[i % 3]]
        other = [d for d in range(corpus.n_docs) if d not in gold[qid]]
        other = other[3 * i:] + other[:3 * i]
        docs[qid] = np.array(other[:5] + keep + other[5:k0 - len(keep)], dtype=np.int64)
    return FirstPass(qids={"train": sorted(questions), "validation": []},
                     questions=questions, docs=docs, scores={},
                     vectors=np.zeros((0, 768), dtype=np.float32), row={})


@pytest.mark.parametrize("key", ["bge", "mpnet"])
def test_probe_labels(toy_dataset, key):
    from lsfr.data.corpus import Corpus
    from lsfr.pool import Pool
    from lsfr.train import labels as lab

    corpus = Corpus(toy_dataset / "corpus")
    first = _toy_first_pass(corpus)
    states = lab.first_pass_states("toy", first)
    assert {s["state"] for s in states.values()} == {"complete", "partial", "zero"}
    rt = SimpleNamespace(dataset="toy", corpus=corpus, encoder=_Encoder(key),
                         searcher=_Searcher(corpus.n_docs))
    out = lab.build_labels(rt, first, states)
    per, pos_weight = lab.load_labels("toy", key)

    wanted = [q for q in first.qids["train"] if states[q]["missing"]]
    assert sorted(per) == wanted and len(wanted) == 16
    import pyarrow.parquet as pq
    rows = [r for p in sorted(out.glob("shard_*.parquet"))
            for r in pq.read_table(p).to_pylist()]
    n_pos = 0
    for qid in wanted:
        pool = Pool(corpus, first.docs[qid])          # top 16 documents, 3 sentences each
        mine = [r for r in rows if r["qid"] == qid]
        assert [r["sentence_row"] for r in mine] == pool.rows.tolist()
        assert len(mine) == 48 and np.array_equal(per[qid]["rows"], pool.rows)
        for r, y in zip(mine, per[qid]["y"]):
            retrieved = set(r["retrieved"])
            assert len(retrieved) == 20 and not retrieved & set(first.docs[qid].tolist())
            assert r["y"] == y == int(bool(retrieved & set(states[qid]["missing"])))
            n_pos += r["y"]
    assert 0 < n_pos < len(rows)
    assert pos_weight == (len(rows) - n_pos) / n_pos

    question, sentence = first.questions[wanted[0]], corpus.sentence(per[wanted[0]]["rows"][0])
    if key == "bge":      # one text per sentence, encoded as a query of up to 384 tokens
        texts, max_length = rt.encoder.text_calls[0]
        assert texts[0] == f"{question} {sentence}" and len(texts) == 48
        assert max_length == 384 and not rt.encoder.id_calls
    else:                 # the token-level packer with one sentence, batches of 256
        (ids, batch_size), = rt.encoder.id_calls
        tok = rt.encoder.tokenizer
        assert ids[0] == [101] + tok.encode(question) + tok.encode(sentence) + [102]
        assert batch_size == 256 and len(ids) == len(rows) and not rt.encoder.text_calls

    calls = rt.searcher.calls
    lab.build_labels(rt, first, states)               # finished shards are skipped
    assert rt.searcher.calls == calls


# ---- selector: schedule, optimizer, loss ------------------------------------
def test_linear_warmup_decay_shape():
    from lsfr.train.selector import linear_warmup_decay

    lam, warmup = linear_warmup_decay(100)
    assert warmup == 10
    assert [lam(s) for s in (0, 5, 10, 55, 100)] == [0.0, 0.5, 1.0, 0.5, 0.0]
    assert all(lam(s) < lam(s + 1) for s in range(10))
    assert all(lam(s) > lam(s + 1) for s in range(10, 100))
    lam, warmup = linear_warmup_decay(3)              # the first update has rate zero
    assert warmup == 1 and [lam(s) for s in range(4)] == [0.0, 1.0, 0.5, 0.0]


def test_optimizer_groups():
    from lsfr.train.selector import make_optimizer

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dense = torch.nn.Linear(4, 4)
            self.LayerNorm = torch.nn.LayerNorm(4)

    model = torch.nn.Module()
    model.encoder, model.head = Layer(), torch.nn.Linear(4, 1)
    groups = make_optimizer(model).param_groups
    assert [(g["lr"], g["weight_decay"]) for g in groups] == [
        (3e-5, 0.01), (3e-5, 0.0), (1e-4, 0.01), (1e-4, 0.0)]
    assert [len(g["params"]) for g in groups] == [1, 3, 1, 1]
    assert groups[0]["params"][0] is model.encoder.dense.weight
    assert groups[2]["params"][0] is model.head.weight


def test_distillation_loss():
    from lsfr.train.selector import distillation_loss

    t = torch.tensor([2.0, 0.0, -1.0, 0.5])
    s = torch.tensor([0.3, 1.2, -0.4, 0.0])
    assert float(distillation_loss(t, t)) == pytest.approx(0.0, abs=1e-7)
    pt, ps = torch.softmax(t.double(), 0), torch.softmax(s.double(), 0)
    expected = float((pt * (pt / ps).log()).sum())
    assert float(distillation_loss(s, t)) == pytest.approx(expected, rel=1e-5)
    assert float(distillation_loss(s + 3.0, t - 5.0)) == pytest.approx(expected, rel=1e-5)


def test_feedback_vectors_instruction_switch(toy_dataset):
    from lsfr.data.corpus import Corpus
    from lsfr.train.selector import feedback_vectors

    corpus = Corpus(toy_dataset / "corpus")
    enc = _Encoder("bge")
    enc.instruction = "find: "
    rt = SimpleNamespace(corpus=corpus, encoder=enc)
    feedback_vectors(rt, [("who is it", (0, 4))], instruction=False)
    feedback_vectors(rt, [("who is it", (0, 4))], instruction=True)
    tok = enc.tokenizer
    body = tok.encode(corpus.sentence(0)) + tok.encode(corpus.sentence(4))
    assert enc.id_calls[0][0] == [[101] + tok.encode("who is it") + body + [102]]
    assert enc.id_calls[1][0] == [[101] + tok.encode("find: who is it") + body + [102]]


# ---- calibrator: states -----------------------------------------------------
def _three_sentence_corpus(n_docs: int):
    return SimpleNamespace(
        n_docs=n_docs, sentence_idx=np.tile(np.arange(3, dtype=np.int32), n_docs),
        doc_rows=lambda d: np.arange(3 * d, 3 * d + 3, dtype=np.int64))


def test_counterfactual_c0_swaps_smallest_gold():
    from lsfr.train.calibrator import counterfactual_c0

    corpus = _three_sentence_corpus(200)
    c0 = np.array([10, 7, 30, 3, 11, 12], dtype=np.int64)
    swapped = counterfactual_c0(c0, [3, 7, 99, 120], corpus)
    assert swapped.tolist() == [10, 7, 30, 99, 11, 12]      # 99 takes the rank of 3
    assert c0.tolist() == [10, 7, 30, 3, 11, 12]
    assert counterfactual_c0(c0, [99, 120], corpus) is None     # nothing retrieved
    assert counterfactual_c0(c0, [3, 7], corpus) is None        # nothing missing


def test_two_state_selection_rule():
    from lsfr.train.calibrator import two_state_questions

    eligible = [f"q{i}" for i in range(40)]
    chosen = two_state_questions(eligible, n_incomplete=57)
    ranked = sorted(eligible, key=lambda q: hashlib.sha256(
        ("dual20\n" + q).encode()).hexdigest())
    assert chosen == set(ranked[:11])                       # floor(0.2 * 57)
    with pytest.raises(RuntimeError):
        two_state_questions(eligible[:5], n_incomplete=57)


def test_training_states_of_both_recipes():
    from lsfr.train.calibrator import training_states
    from lsfr.train.first_pass import FirstPass

    corpus = _three_sentence_corpus(400)
    docs, states = {}, {}
    for i in range(30):
        qid = f"q{i:02d}"
        c0 = list(range(10 * i, 10 * i + 8))
        gold = [c0[2], c0[5], 300 + i] if i % 3 else [300 + i, 350 + i]
        if i % 10 == 9:
            gold = c0[:2]                                   # complete: never trained on
        docs[qid] = np.array(c0, dtype=np.int64)
        states[qid] = {"gold": sorted(gold), "missing": sorted(set(gold) - set(c0))}
    first = FirstPass(qids={"train": sorted(docs), "validation": []}, questions={},
                      docs=docs, scores={}, vectors=np.zeros((0, 768)), row={})

    table, ids = training_states(states, first, corpus, "natural")
    assert len(ids) == 27 and all(v == ["nat"] for v in ids.values())
    assert all(st["weight"] == 1.0 and st["missing"] for st in table.values())

    table, ids = training_states(states, first, corpus, "counterfactual")
    two = sorted(q for q, v in ids.items() if v == ["A", "B"])
    assert len(two) == 5 and len(table) == 27 + 5           # floor(0.2 * 27)
    assert all(int(q[1:]) % 3 for q in two)                 # zero states are not eligible
    for q in two:
        a, b = table[(q, "A")], table[(q, "B")]
        g_seen, g_miss = min(set(a["gold"]) & set(a["c0"])), min(a["missing"])
        assert a["c0"] == docs[q].tolist() and a["weight"] == b["weight"] == 0.5
        assert b["c0"] == [g_miss if d == g_seen else d for d in a["c0"]]
        assert b["missing"] == [g_seen] and a["gold"] == b["gold"]


# ---- calibrator: schedule and negatives -------------------------------------
def test_schedule_rows():
    from lsfr.train.calibrator import schedule_rows

    qids = [f"q{i:03d}" for i in range(150)]
    ids = {q: ["nat"] for q in qids}
    rows = schedule_rows(13, qids, ids, epochs=3)
    assert rows == schedule_rows(13, qids, ids, epochs=3)
    assert rows[:150] == schedule_rows(13, qids, ids, epochs=1)
    assert rows != schedule_rows(42, qids, ids, epochs=3)
    for epoch in (1, 2, 3):
        mine = [r for r in rows if r["epoch"] == epoch]
        assert sorted(r["qid"] for r in mine) == qids
        assert [r["batch"] for r in mine] == [i // 64 for i in range(150)]
    perm = np.random.default_rng(13).permutation(150)
    assert [r["qid"] for r in rows[:150]] == [qids[i] for i in perm]


def test_negative_sampler_invariants():
    from lsfr.train.calibrator import (build_negatives, content_equivalents,
                                       schedule_rows)

    n_docs = 4000
    table, ids = _synthetic_states(131, n_docs)
    # one question has two states; the second swaps a retrieved gold for a missing one
    a = table.pop(("q000", "nat"))
    b_c0 = [a["missing"][0] if d == a["gold"][0] else d for d in a["c0"]]
    table[("q000", "A")] = {**a, "weight": 0.5}
    table[("q000", "B")] = {**a, "c0": b_c0, "weight": 0.5,
                            "missing": sorted(set(a["gold"]) - set(b_c0))}
    ids["q000"] = ["A", "B"]
    # document 3999 has the text of a gold document of q001 and sits in its C0
    q1 = table[("q001", "nat")]
    q1["c0"][0] = 3999
    hashes = [f"h{d}" for d in range(n_docs)]
    hashes[3999] = hashes[q1["gold"][0]]
    equivalents = content_equivalents(table, hashes)
    assert equivalents[q1["gold"][0]] == sorted([q1["gold"][0], 3999])

    rng = np.random.default_rng(1)
    false_pos = {}
    for key, st in table.items():
        outside = [d for d in rng.permutation(n_docs).tolist() if d not in st["c0"]]
        false_pos[key] = outside[:7] + [st["gold"][-1]]     # a gold document slips in
    schedule = schedule_rows(13, sorted(ids), ids, epochs=2)
    make = lambda seed, sched: build_negatives(                       # noqa: E731
        table, sched, false_pos, n_docs=n_docs, seed=seed, equivalents=equivalents)
    rows = make(13, schedule)
    assert len(rows) == 2 * len(table)

    batch_of = {(r["epoch"], r["qid"]): r["batch"] for r in schedule}
    in_batch_seen = top_up_seen = 0
    for r in rows:
        st = table[(r["qid"], r["state_id"])]
        neg = r["negatives"].tolist()
        assert len(neg) == len(set(neg)) == 48
        assert not set(neg) & set(st["gold"])
        counts = [r[k] for k in ("n_c0", "n_random", "n_false_positive", "n_in_batch",
                                 "n_top_up")]
        assert sum(counts) == 48
        cuts = np.cumsum([0] + counts)
        part = [neg[cuts[i]:cuts[i + 1]] for i in range(5)]
        banned = set(st["gold"]) | ({3999} if r["qid"] == "q001" else set())
        assert part[0] == [d for d in st["c0"] if d not in banned][:16]
        assert len(part[1]) == 8 and not set(part[1]) & set(st["c0"])
        offered = [d for d in false_pos[(r["qid"], r["state_id"])] if d not in st["gold"]]
        assert len(offered) == 7 and part[2] == [d for d in offered
                                                 if d not in neg[:cuts[2]]]
        others = {m for (e, q), bt in batch_of.items()
                  if e == r["epoch"] and bt == batch_of[(r["epoch"], r["qid"])]
                  and q != r["qid"] for sid in ids[q] for m in table[(q, sid)]["missing"]}
        assert set(part[3]) <= others and part[3] == sorted(part[3])
        assert len(part[3]) == min(16, len(others - set(st["gold"]) - set(neg[:cuts[3]])))
        assert not set(part[4]) & set(st["c0"])
        assert 3999 not in neg or r["qid"] != "q001"
        in_batch_seen += len(part[3])
        top_up_seen += len(part[4])
    assert in_batch_seen and top_up_seen          # the last batch holds three questions

    again = make(13, schedule)
    assert all(np.array_equal(x["negatives"], y["negatives"]) for x, y in zip(rows, again))
    first_epoch = make(13, [r for r in schedule if r["epoch"] == 1])
    assert all(np.array_equal(x["negatives"], y["negatives"])
               for x, y in zip(rows, first_epoch))
    other = make(42, schedule)
    assert any(not np.array_equal(x["negatives"], y["negatives"])
               for x, y in zip(rows, other))


# ---- calibrator: loss and scores --------------------------------------------
def test_question_loss_by_hand():
    from lsfr.train.calibrator import question_loss

    neg = torch.full((48,), 0.20)
    one = question_loss(torch.tensor([0.30]), neg)
    assert float(one) == pytest.approx(math.log(1 + 48 * math.exp(-0.10 / 0.05)), rel=1e-5)
    two = question_loss(torch.tensor([0.30, 0.10]), neg)
    hard = math.log(1 + 48 * math.exp(0.10 / 0.05))
    assert float(two) == pytest.approx((float(one) + hard) / 2, rel=1e-5)
    assert float(question_loss(torch.tensor([0.9]), neg)) < float(one)
    with pytest.raises(ValueError):
        question_loss(torch.tensor([0.3]), neg[:47])
    with pytest.raises(ValueError):
        question_loss(torch.zeros(0), neg)


def test_doc_scores_are_the_best_sentence(tmp_path):
    from lsfr.train.calibrator import doc_scorer, exact_doc_scores

    index, corpus, emb = _random_index(tmp_path, 60)
    z = torch.from_numpy(np.stack([_hash_vector("a"), _hash_vector("b")]))
    docs = np.array([7, 0, 59, 33, 7], dtype=np.int64)
    got = doc_scorer(index, corpus.doc_start, "cpu")(z, docs)
    assert got.shape == (2, 5)
    for r in range(2):
        want = [float((emb[corpus.doc_rows(d)] @ z[r].numpy()).max()) for d in docs]
        assert got[r].tolist() == pytest.approx(want, abs=1e-6)
        assert exact_doc_scores(index, corpus, z[r].numpy(), docs).tolist() == \
            pytest.approx(want, abs=1e-6)


def test_one_cycle_shape():
    from lsfr.train.calibrator import one_cycle

    model = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    sched = one_cycle(opt, 100)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(1e-4 / 25)
    assert int(np.argmax(lrs)) == 9 and max(lrs) == pytest.approx(1e-4)
    assert lrs[-1] == pytest.approx(1e-4 / 25 / 1e4, rel=1e-3)
    assert all(a < b for a, b in zip(lrs[:9], lrs[1:10]))
    assert all(a > b for a, b in zip(lrs[9:-1], lrs[10:]))


def test_build_s12():
    from lsfr.train.calibrator import build_s12

    c0, c0_scores = [5, 3, 9], [0.9, 0.5, 0.5]
    assert build_s12(c0, c0_scores, [7, 2], [0.1, 0.5], k=3) == [7, 5, 2]
    assert build_s12(c0, c0_scores, [7, 2], [0.1, 0.4], k=3) == [7, 5, 3]
    assert build_s12(c0, c0_scores, [], [], k=2) == [5, 3]
    c0 = list(range(50))
    s12 = build_s12(c0, np.linspace(1, 0, 50), list(range(100, 120)), np.full(20, 0.95))
    assert s12 == [100, 0, 1, 2] + list(range(101, 109))


# ---- calibrator: validation metrics and the training loop -------------------
class _Planned:
    """A searcher that returns a fixed second pass per query."""

    def __init__(self, plan):
        self.plan, self.excluded = plan, None

    def topk_docs(self, queries, k, exclude=None):
        self.excluded = [np.asarray(e).tolist() for e in exclude]
        return [(np.array(p[:k], dtype=np.int64), np.zeros(k, dtype=np.float32))
                for p in self.plan]


def test_em70_counts_complete_gold_sets():
    from lsfr.calibrator import Calibrator
    from lsfr.train.calibrator import Em70Eval

    qids = ["a", "b", "c"]
    c0 = {"a": np.array([1, 2, 3]), "b": np.array([4, 5, 6]), "c": np.array([7, 8, 9])}
    gold = {"a": [1, 3], "b": [4, 20], "c": [7, 30]}
    searcher = _Planned([[10, 11], [20, 21], [31, 32]])
    z0 = np.stack([_hash_vector(q) for q in qids])
    ev = Em70Eval(searcher, qids, z0, c0, gold, k1=2, device="cpu")
    assert ev(Calibrator()) == pytest.approx(2 / 3)
    assert searcher.excluded == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]


def test_em12_matches_brute_force(tmp_path):
    from lsfr.calibrator import Calibrator
    from lsfr.train.calibrator import Em12Eval
    from lsfr.train.first_pass import FirstPass

    index, corpus, emb = _random_index(tmp_path, 80)
    rng = np.random.default_rng(5)
    qids = [f"q{i}" for i in range(6)]
    vectors = np.stack([_hash_vector(q) for q in qids])
    perms = {q: rng.permutation(80) for q in qids}
    first = FirstPass(qids={"train": [], "validation": qids}, questions={},
                      docs={q: perms[q][:10].astype(np.int64) for q in qids}, scores={},
                      vectors=vectors, row={q: i for i, q in enumerate(qids)})
    searcher = _Planned([perms[q][10:15].tolist() for q in qids])
    rt = SimpleNamespace(index=index, corpus=corpus, searcher=searcher, device="cpu")
    doc_score = lambda q, d: float((emb[corpus.doc_rows(d)]              # noqa: E731
                                    @ vectors[first.row[q]]).max())
    gold, expected = {}, 0
    for i, q in enumerate(qids):
        c1 = perms[q][10:15].tolist()
        rest = sorted(first.docs[q].tolist() + c1[1:], key=lambda d: (-doc_score(q, d), d))
        s12 = [c1[0]] + rest[:11]
        gold[q] = [s12[0], s12[11]] if i % 2 else [s12[0], rest[11]]
        expected += i % 2
    ev = Em12Eval(rt, first, qids, vectors.copy(), gold, k1=5)
    assert ev(Calibrator()) == pytest.approx(expected / 6) and expected == 3
    assert ev(Calibrator()) == pytest.approx(expected / 6)      # cached question scores


def _toy_trainer(tmp_path, epochs: int, values):
    from lsfr.train.calibrator import (CalibratorTrainer, build_negatives, doc_scorer,
                                       schedule_rows)

    if not (tmp_path / "index").exists():
        _toy_trainer.index = _random_index(tmp_path, 300)
    index, corpus, _ = _toy_trainer.index
    table, ids = _synthetic_states(70, 300)
    keys = sorted(table)
    z0 = np.stack([_hash_vector(q) for q, _ in keys])
    schedule = schedule_rows(13, sorted(ids), ids, epochs)
    negatives = build_negatives(table, schedule, {}, n_docs=300, seed=13)

    class Evaluate:
        name = "validation_em70"

        def __init__(self):
            self.values = iter(values)

        def __call__(self, model):
            assert not model.training
            return next(self.values)

    return CalibratorTrainer(13, table, keys, z0, schedule, negatives,
                             doc_scorer(index, corpus.doc_start, "cpu"), Evaluate(),
                             "cpu", epochs)


def test_calibrator_training_loop(tmp_path):
    from lsfr.calibrator import load_calibrator

    values = [0.5, 0.5, 0.7, 0.6]
    trainer = _toy_trainer(tmp_path, 4, values)
    assert float(trainer.model.alpha.detach()) == 0.0 and trainer.total_steps == 8
    record = trainer.train(tmp_path / "full.safetensors", tmp_path / "full.pt")
    assert record["selected_epoch"] == 3 and record["validation_em70"] == 0.7
    assert [c["validation_em70"] for c in record["curve"]] == values
    assert all(math.isfinite(c["train_loss"]) for c in record["curve"])
    kept = load_calibrator(tmp_path / "full.safetensors", "cpu")
    alpha = float(kept.alpha.detach())
    assert alpha == record["alpha"] == record["curve"][2]["alpha"] != 0.0

    # a tie keeps the earlier epoch
    tie = _toy_trainer(tmp_path, 2, [0.5, 0.5])
    assert tie.train(tmp_path / "tie.safetensors", tmp_path / "tie.pt")["selected_epoch"] == 1

    # stopping after two epochs and resuming gives the same weights
    first = _toy_trainer(tmp_path, 4, values)
    for epoch in (1, 2):
        first.train_epoch(epoch)
    first.save_state(2, tmp_path / "half.pt")
    second = _toy_trainer(tmp_path, 4, values[2:])
    assert second.resume(tmp_path / "half.pt") and second.start_epoch == 3
    second.train(tmp_path / "resumed.safetensors", tmp_path / "half.pt")
    for p, q in zip(trainer.model.parameters(), second.model.parameters()):
        assert torch.equal(p, q)


# ---- the whole chain with real models ---------------------------------------
@pytest.mark.models
def test_training_chain_on_toy(toy_dataset, tmp_path, monkeypatch):
    import shutil

    import lsfr.config as config
    from lsfr.calibrator import load_calibrator
    from lsfr.data import toy
    from lsfr.data.corpus import Corpus
    from lsfr.encoders import Encoder
    from lsfr.index import build_index
    from lsfr.pipeline import Retriever
    from lsfr.run import run_lsfr
    from lsfr.train import selector as sel
    from lsfr.train.__main__ import run
    from lsfr.train.first_pass import load_first_pass, output_dir, seed_dir
    from lsfr.train.labels import first_pass_states, load_labels
    from lsfr.utils import read_json, sha256_file

    # The default toy dataset has no validation question; a larger one has five.
    shutil.rmtree(toy_dataset)
    root = toy.build(120, 12)
    build_index("toy", Encoder("bge", "cpu").load(), Corpus(root / "corpus"))

    # Budgets small enough for a 768-document corpus to leave gold documents out.
    budget = {"k0": 4, "k1": 8, "k_doc": 4}
    short = {"device": "cpu", "selector_epochs": 1, "calibrator_epochs": 1, **budget}
    run("all", "toy", "bge", 13, **short)

    out, work = output_dir("bge", "toy", 13), seed_dir("toy", "bge", 13)
    files = [out / "selector.safetensors", out / "calibrator.safetensors",
             work / "teacher.safetensors"]
    assert all(f.exists() for f in files)
    assert (work / "teacher_logits" / "shard_00000.parquet").exists()
    record = read_json(out / "training.json")
    for part in ("teacher", "selector"):
        curve = record[part]["curve"]
        assert [c["epoch"] for c in curve] == [0, 1] and record[part]["selected_epoch"] == 1
        assert all(0.0 <= c["validation_pr20"] <= 1.0 for c in curve)
        assert math.isfinite(curve[1]["train_loss"])
        assert record[part]["n_train_questions"] > record[part]["n_validation_questions"] > 0
    cal = record["calibrator"]
    assert cal["recipe"] == "natural" and cal["selected_epoch"] == 1
    assert 0.0 <= cal["validation_em70"] <= 1.0 and math.isfinite(cal["curve"][0]["train_loss"])
    assert cal["n_train_states"] == cal["n_train_questions"]
    assert math.isfinite(float(load_calibrator(files[1], "cpu").alpha.detach()))

    digests = [sha256_file(f) for f in files]
    run("all", "toy", "bge", 13, **short)             # every stage is skipped
    assert [sha256_file(f) for f in files] == digests

    # The fresh weights load through the inference path.
    monkeypatch.setattr(config, "CKPT_DIR", config.OUT_DIR / "train")
    agg = run_lsfr("toy", "bge", 13, split="dev", device="cpu", **budget)
    assert agg["n"] == 12 and 0.0 <= agg["em70"] <= 1.0
    assert agg["pr20"] is None or 0.0 <= agg["pr20"] <= 1.0

    # The other recipe replaces the calibrator and selects by EM@12.
    run("calibrator", "toy", "bge", 13, recipe="counterfactual", **short)
    cal = read_json(out / "training.json")["calibrator"]
    assert cal["recipe"] == "counterfactual" and 0.0 <= cal["validation_em12"] <= 1.0
    assert cal["n_train_states"] == cal["n_train_questions"] + int(
        0.2 * cal["n_train_questions"])
    assert sha256_file(files[0]) == digests[0]

    # An interrupted selector run continues after its last finished epoch and ends
    # with the weights of an uninterrupted one.
    rt = Retriever("toy", "bge", "cpu")
    first = load_first_pass("toy", "bge")
    states = first_pass_states("toy", first)
    labels, pos_weight = load_labels("toy", "bge")
    logits = sel.load_teacher_logits(work / "teacher_logits")

    def trainer():
        return sel.ScorerTrainer("selector", 13, rt, first, states, labels, pos_weight,
                                 teacher_logits=logits, epochs=2, k_doc=4, k1=8)

    full = trainer()
    full.train(tmp_path / "full.safetensors", tmp_path / "full.pt")
    stopped = trainer()
    save_state = stopped.save_state

    def save_and_stop(epoch, path):
        save_state(epoch, path)
        raise InterruptedError

    stopped.save_state = save_and_stop
    with pytest.raises(InterruptedError):
        stopped.train(tmp_path / "part.safetensors", tmp_path / "part.pt")
    resumed = trainer()
    assert resumed.resume(tmp_path / "part.pt") and resumed.start_epoch == 2
    record = resumed.train(tmp_path / "part.safetensors", tmp_path / "part.pt")
    assert [c["epoch"] for c in record["curve"]] == [0, 1, 2]
    for p, q in zip(full.model.parameters(), resumed.model.parameters()):
        assert torch.equal(p, q)
