"""Unit tests of the downstream evaluation; no pretrained model is loaded.

The reranker and the reader are replaced by small deterministic stand-ins. The
window rules, the prompt, the cleaning of predictions, the answer metrics, the
score files and the command line run as released.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


# ---- answers ------------------------------------------------------------------
def test_normalize_answer():
    from downstream.score import normalize_answer

    assert normalize_answer("The Eiffel Tower!") == "eiffel tower"
    assert normalize_answer("An apple, a day.") == "apple day"
    assert normalize_answer("  U.S.A.  ") == "usa"
    assert normalize_answer("Theatre of an Athlete") == "theatre of athlete"
    assert normalize_answer("") == ""


def test_answer_em_takes_the_best_gold_answer():
    from downstream.score import answer_em

    assert answer_em("the  Beatles.", ["Beatles"]) == 1.0
    assert answer_em("Beatles", ["The Rolling Stones"]) == 0.0
    assert answer_em("NYC", ["New York City", "N.Y.C."]) == 1.0     # an alias matches


def test_answer_f1():
    from downstream.score import answer_f1

    assert answer_f1("Barack Obama", ["Barack Hussein Obama"]) == pytest.approx(0.8)
    assert answer_f1("Paris", ["London"]) == 0.0
    assert answer_f1("", ["London"]) == 0.0
    assert answer_f1("the cat sat", ["a cat sat down"]) == pytest.approx(
        2 * 1.0 * (2 / 3) / (1.0 + 2 / 3))
    assert answer_f1("in 1999", ["2001", "1999"]) == pytest.approx(2 / 3)  # best alias


def test_answer_f1_yes_no_needs_an_exact_match():
    from downstream.score import answer_f1

    assert answer_f1("Yes.", ["yes"]) == 1.0
    assert answer_f1("yes", ["no"]) == 0.0
    assert answer_f1("yes it is", ["yes"]) == 0.0       # token overlap is not enough
    assert answer_f1("no", ["no idea"]) == 0.0


def test_hops_from_musique_ids():
    from downstream.score import hops

    assert hops("2hop__12_34") == "2hop"
    assert hops("4hop2__1_2_3_4") == "4hop"
    assert hops("5a8b57f25542995d1e6f1371") is None


# ---- windows ------------------------------------------------------------------
C0 = [10, 11, 12, 13, 14, 15, 16, 17]
C1 = [20, 21, 22]
SCORES = {10: 0.9, 11: 0.1, 12: 0.8, 13: 0.2, 14: 0.7, 15: 0.3, 16: 0.6, 17: 0.4,
          20: 5.0, 21: 4.0, 22: 3.0}


def test_pure_window_is_the_top_k_of_everything():
    from downstream.rerank import window

    assert window(C0, C1, SCORES, "pure", 5) == [20, 21, 22, 10, 12]


def test_protected_window_keeps_k_minus_2_of_c0_and_2_of_c1():
    from downstream.rerank import window

    w = window(C0, C1, SCORES, "protected", 5)
    assert w == [20, 21, 10, 12, 14]            # ordered by score, not by pass
    assert len(set(w) & set(C0)) == 3 and len(set(w) & set(C1)) == 2
    w10 = window(C0, C1, SCORES, "protected", 10)
    assert set(w10) == set(C0) | {20, 21}       # all 8 of C0, never a third from C1


def test_protected_window_gives_c1_its_two_places_even_when_it_scores_low():
    from downstream.rerank import window

    low = {**SCORES, 20: -3.0, 21: -1.0, 22: -2.0}
    assert window(C0, C1, low, "protected", 5) == [10, 12, 14, 21, 22]
    assert window(C0, C1, low, "pure", 5) == [10, 12, 14, 16, 17]


def test_window_ties_follow_the_candidate_order():
    from downstream.rerank import window

    flat = {d: 1.0 for d in C0 + C1}
    assert window(C0, C1, flat, "pure", 4) == [10, 11, 12, 13]
    assert window(C0, C1, flat, "protected", 4) == [10, 11, 20, 21]
    tied = {**flat, 13: 2.0, 22: 2.0}           # C0 comes before C1 at equal score
    assert window(C0, C1, tied, "pure", 3) == [13, 22, 10]


def test_window_edge_cases():
    from downstream.rerank import window

    assert window(C0, [], SCORES, "protected", 3) == window(C0, [], SCORES, "pure", 3)
    assert window(C0, [20], SCORES, "protected", 4) == [20, 10, 12, 14]  # one C1 document
    assert window(C0, C1, SCORES, "protected", 2) == [20, 21]
    assert window(C0[:2], C1, SCORES, "protected", 10) == [20, 21, 10, 11]
    with pytest.raises(ValueError):
        window(C0, C1, SCORES, "best", 5)


def test_load_candidates_views(tmp_path):
    from downstream.rerank import load_candidates

    p = tmp_path / "candidates.jsonl"
    p.write_text(json.dumps({"qid": "a", "c0": [3, 1], "c1": [2], "extra": 1}) + "\n"
                 + json.dumps({"qid": "b", "docs": [5, 4, 5, 6]}) + "\n")
    assert load_candidates(p) == {"a": ([3, 1], [2]), "b": ([5, 4, 6], [])}
    assert load_candidates(p, c0_only=True)["a"] == ([3, 1], [])


# ---- prompt -------------------------------------------------------------------
def test_prompt_text_is_the_one_used_for_the_paper():
    from downstream.reader import render_user_message

    text = render_user_message("{question}", [("{title}", "{text}")])
    assert text == ("Answer the question using the documents below. Reply with only "
                    "the answer as a short phrase, with no explanation.\n\n"
                    "Document [1] (Title: {title}) {text}\n\nQuestion: {question}\n"
                    "Answer:")
    assert hashlib.sha256(text.encode()).hexdigest() == (
        "2f133cac6e02d03ea64603bef0ec3184ac6ccefc52f72f60261b8505c00b99ab")


def test_prompt_numbers_documents_and_truncates_at_200_words():
    from downstream.reader import DOC_MAX_WORDS, render_user_message

    long = " ".join(f"w{i}" for i in range(250))
    exact = "  ".join(f"v{i}" for i in range(DOC_MAX_WORDS))      # double spaces
    lines = render_user_message("Who?", [("A", long), ("B", exact), ("C", "short")]
                                ).split("\n")
    assert lines[2] == "Document [1] (Title: A) " + " ".join(f"w{i}" for i in range(200))
    assert lines[3] == "Document [2] (Title: B) " + exact       # untouched at the limit
    assert lines[4] == "Document [3] (Title: C) short"
    assert lines[-2:] == ["Question: Who?", "Answer:"]


def test_prompt_id_depends_on_question_and_document_order():
    from downstream.reader import prompt_id

    assert prompt_id("q1", [1, 2, 3]) == hashlib.sha256(b"q1|1,2,3").hexdigest()[:24]
    assert prompt_id("q1", [1, 2, 3]) != prompt_id("q1", [3, 2, 1])
    assert prompt_id("q1", [1, 2, 3]) != prompt_id("q2", [1, 2, 3])


def test_clean_prediction():
    from downstream.reader import clean_prediction

    assert clean_prediction("Answer: Paris.\nBecause it is the capital.") == "Paris"
    assert clean_prediction("\n\n  The U.S.\nmore") == "The U.S"
    assert clean_prediction("ANSWER:   yes") == "yes"
    assert clean_prediction("wait..") == "wait.."           # only one period is removed
    assert clean_prediction("Mr. Smith") == "Mr. Smith"
    assert clean_prediction("   ") == ""


class _Corpus:
    def __init__(self, docs):
        self.docs = docs

    def title(self, d):
        return self.docs[int(d)][0]

    def doc_text(self, d):
        return self.docs[int(d)][1]


def test_build_prompts_follows_the_window_order():
    from downstream.reader import build_prompts, prompt_id

    corpus = _Corpus({1: ("One", "first text"), 2: ("Two", "second text")})
    rows = build_prompts(corpus, {"q": "Which?"}, {"q": [2, 1]})
    assert rows[0]["pid"] == prompt_id("q", [2, 1]) and rows[0]["docs"] == [2, 1]
    assert rows[0]["user"].index("(Title: Two)") < rows[0]["user"].index("(Title: One)")


class _Reader:
    """Stand-in reader: reports the year of the document the question names first."""

    backend = "stub"
    tok = object()          # already "loaded"
    calls = 0

    def generate(self, users):
        out = []
        for u in users:
            type(self).calls += 1
            name = re.search(r"Question: When was the (.+?) linked to", u).group(1)
            m = re.search(rf"\(Title: {re.escape(name)}\) .*?first described in (\d+)", u)
            raw = f"Answer: {m.group(1)}.\nIt says so." if m else "I do not know"
            out.append({"raw": raw, "n_prompt_tokens": len(u.split()), "n_gen_tokens": 3})
        return out


def test_read_is_resumable(tmp_path):
    from downstream.reader import read

    prompts = [{"pid": f"p{i}", "qid": f"q{i}", "docs": [i],
                "user": f"(Title: T{i}) It was first described in {1900 + i} by x\n"
                        f"Question: When was the T{i} linked to U first described?"}
               for i in range(5)]
    out = tmp_path / "answers.jsonl"
    _Reader.calls = 0
    assert read(prompts[:3], out, _Reader(), chunk=2)["n_generated"] == 3
    assert read(prompts, out, _Reader(), chunk=2)["n_generated"] == 2
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert _Reader.calls == 5 and [r["pid"] for r in rows] == [f"p{i}" for i in range(5)]
    assert rows[4]["pred"] == "1904" and rows[4]["raw"].startswith("Answer: 1904.")
    assert rows[0]["backend"] == "stub"


# ---- scoring ------------------------------------------------------------------
def test_window_metrics():
    from downstream.score import window_metrics

    ranked = {5: [7, 1, 2, 3, 4], 10: [7, 1, 2, 3, 4, 9, 5, 6, 8, 0],
              20: [7, 1, 2, 3, 4, 9, 5, 6, 8, 0]}
    m = window_metrics([1, 9], ranked)
    assert (m["em5"], m["em10"], m["em20"]) == (0, 1, 1)
    assert m["recall5"] == 0.5 and m["recall10"] == 1.0
    assert m["mrr20"] == 0.5
    dcg = 1 / np.log2(3) + 1 / np.log2(7)
    assert m["ndcg20"] == pytest.approx(dcg / (1 + 1 / np.log2(3)))
    assert window_metrics([42], ranked)["mrr20"] == 0.0


def test_summarize_by_state_and_missing_predictions():
    from downstream.score import score_answers, summarize

    per = {"a": {"state": "complete", "em10": 1}, "b": {"state": "complete", "em10": 0},
           "c": {"state": "partial", "em10": 1, "answer_f1": 0.5}}
    s = summarize(per, ("em10", "answer_f1"))
    assert s["n"] == 3 and s["em10"] == pytest.approx(2 / 3) and s["answer_f1"] == 0.5
    assert s["by_state"]["complete"] == {"n": 2, "em10": 0.5, "answer_f1": None}
    assert s["by_state"]["zero"]["n"] == 0 and s["by_state"]["zero"]["em10"] is None
    prompts = [{"pid": "p1", "qid": "a"}, {"pid": "p2", "qid": "b"}]
    got, missing = score_answers(prompts, [{"pid": "p1", "pred": "Paris"}],
                                 {"a": ["Paris", "City of Paris"], "b": ["Rome"]})
    assert got == {"a": {"answer_em": 1.0, "answer_f1": 1.0}} and missing == 1


class _Scorer:
    """Stand-in reranker: word overlap between the question and the passage."""

    n_scored = 0

    def __init__(self, device="cpu", batch_size=128, half=True):
        pass

    def load(self):
        return self

    def score(self, question, passages):
        type(self).n_scored += len(passages)
        q = set(re.findall(r"\w+", question.lower()))
        return np.array([len(q & set(re.findall(r"\w+", p.lower()))) + 0.001 * len(p)
                         for p in passages], dtype=np.float32)


def _toy_candidates(path):
    """Eight toy questions: one gold document in C0, the other one in C1."""
    from lsfr.data import prepare as data
    from lsfr.utils import write_jsonl

    gold = data.load_gold("toy")
    rows = []
    for i, q in enumerate(sorted(data.load_questions("toy", "dev"))):
        g = gold[q]
        other = [d for d in range(60) if d not in g]
        rows.append({"qid": q, "c0": [g[0]] + other[i:i + 5],
                     "c1": [g[1]] + other[i + 5:i + 6]})
    write_jsonl(path, rows)
    return rows


def test_score_candidates_scores_each_pair_once(toy_dataset, tmp_path):
    from downstream import rerank as RR

    rows = _toy_candidates(tmp_path / "run" / "candidates.jsonl")
    cands = RR.load_candidates(tmp_path / "run" / "candidates.jsonl")
    first = RR.load_candidates(tmp_path / "run" / "candidates.jsonl", c0_only=True)
    out = tmp_path / "scores.jsonl"
    _Scorer.n_scored = 0
    rec = RR.score_candidates("toy", [cands, first], out, scorer=_Scorer())
    assert rec["n_new_pairs"] == 8 * 8 == _Scorer.n_scored     # the union, once
    scores = RR.load_scores(out)
    assert all(sorted(scores[r["qid"]]) == sorted(r["c0"] + r["c1"]) for r in rows)
    again = RR.score_candidates("toy", [cands], out, scorer=_Scorer())
    assert again["n_new_pairs"] == 0 and _Scorer.n_scored == 64     # resumed
    reused = RR.score_candidates("toy", [first], tmp_path / "c0.jsonl", reuse=out,
                                 scorer=_Scorer())
    assert reused == {"n_questions": 8, "n_new_pairs": 0, "n_reused_pairs": 8 * 6,
                      "out": str(tmp_path / "c0.jsonl")}
    q = rows[0]["qid"]
    assert RR.load_scores(tmp_path / "c0.jsonl")[q] == {
        d: scores[q][d] for d in rows[0]["c0"]}
    with pytest.raises(ValueError):
        RR.score_candidates("toy", [cands, {q: cands[q]}], tmp_path / "x.jsonl",
                            scorer=_Scorer())


def test_command_line_on_the_toy_dataset(toy_dataset, tmp_path, monkeypatch):
    from downstream import __main__ as cli
    from downstream import reader as R
    from downstream import rerank as RR
    from lsfr.utils import read_json, read_jsonl

    cand = tmp_path / "run" / "candidates.jsonl"
    _toy_candidates(cand)
    monkeypatch.setattr(RR, "CrossEncoder", _Scorer)
    monkeypatch.setattr(R, "make_reader", lambda backend, revision, **kw: _Reader())
    base = ["--dataset", "toy", "--candidates", str(cand)]

    agg = cli.main(["all"] + base + ["--rule", "protected", "--k", "10"])
    out = cand.parent / "downstream"
    assert sorted(p.name for p in out.iterdir()) == [
        "answers.protected.k10.jsonl", "metrics.protected.k10.json",
        "per_question.protected.k10.jsonl", "prompts.protected.k10.jsonl",
        "rerank.jsonl"]
    assert agg["n"] == 8 and agg["em10"] == 1.0 and agg["recall5"] <= 1.0
    assert agg["answer_em"] == 1.0 and agg["answer_f1"] == 1.0
    assert agg["n_missing_predictions"] == 0
    assert agg["by_state"]["partial"]["n"] == 8          # one gold document is in C1
    assert read_json(out / "metrics.protected.k10.json")["rule"] == "protected"
    prompt = read_jsonl(out / "prompts.protected.k10.jsonl")[0]
    assert len(prompt["docs"]) == 8 and prompt["user"].count("Document [") == 8

    # the same run read from C0 alone: the window loses the document of C1
    cli.main(["read"] + base + ["--c0-only"])
    c0 = cli.main(["score"] + base + ["--c0-only"])
    assert c0["em10"] == 0.0 and c0["recall10"] == 0.5 and c0["c0_only"] is True
    assert 0.0 < c0["answer_em"] < 1.0
    assert (cand.parent / "downstream_c0" / "answers.protected.k10.jsonl").exists()

    # the pure rule has its own files and needs no new reranker call
    before = _Scorer.n_scored
    pure = cli.main(["score"] + base + ["--rule", "pure", "--k", "5"])
    assert _Scorer.n_scored == before and "answer_em" not in pure
    assert pure["n_missing_predictions"] is None and pure["em5"] == 1.0

    con = cli.main(["contrast", "--dataset", "toy", "--metric", "em10", "--by-state",
                    "--a", str(out / "per_question.protected.k10.jsonl"),
                    "--b", str(cand.parent / "downstream_c0"
                               / "per_question.protected.k10.jsonl")])
    assert con["all"]["point"] == 1.0 and con["all"]["ci95"] == [1.0, 1.0]
    assert con["all"]["net"] == {"n_gained": 8, "n_lost": 0, "net": 8}
    assert con["partial"]["n_questions"] == 8 and con["complete"]["n_questions"] == 0


def test_only_the_scoring_module_reads_gold_or_answers():
    for name in ("rerank.py", "reader.py", "timing.py", "__main__.py"):
        text = (ROOT / "downstream" / name).read_text()
        assert "load_gold" not in text and "load_answers" not in text, name
    for name in ("timing.py", "bootstrap.py"):
        text = (ROOT / "lsfr" / name).read_text()
        assert "load_gold" not in text and "load_answers" not in text, name
