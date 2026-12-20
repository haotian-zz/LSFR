"""Unit tests of the component bootstrap and of the latency clock.

No pretrained model is loaded: the bootstrap runs on synthetic arrays and the
clock times a stand-in retriever with a counting clock.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest


# ---- bootstrap ----------------------------------------------------------------
def _synthetic(n=300, n_comp=90, seed=0):
    rng = np.random.default_rng(seed)
    qids = [f"q{i:04d}" for i in range(n)]
    comp = {q: f"c{int(rng.integers(0, n_comp)):03d}" for q in qids}
    a = rng.random(n)
    b = a - 0.05 + rng.normal(0, 0.2, n)
    return qids, comp, a, b


def test_draws_follow_one_generator_components_then_seeds():
    from lsfr.bootstrap import Bootstrap, SeedDraws

    qids, comp, _, _ = _synthetic()
    eng = Bootstrap(qids, comp, n_resamples=50, seed=42)
    nb = len(set(comp.values()))
    rng = np.random.default_rng(42)
    assert eng.n_components == nb
    assert np.array_equal(eng.comp_draws, rng.integers(0, nb, size=(50, nb)))
    assert np.array_equal(eng.seed_draws, rng.integers(0, 3, size=(50, 3)))
    again = Bootstrap(qids, comp, n_resamples=50, seed=42)
    assert np.array_equal(eng.comp_draws, again.comp_draws)
    assert not np.array_equal(eng.comp_draws,
                              Bootstrap(qids, comp, n_resamples=50, seed=7).comp_draws)
    rng2 = np.random.default_rng(42 + 10_007)
    draws = SeedDraws(eng)
    assert np.array_equal(draws.independent, rng2.integers(0, 3, size=(50, 3)))
    assert np.array_equal(draws.paired, rng2.integers(0, 3, size=(50, 3)))


def test_blocks_are_sorted_components_and_resamples_keep_them_whole():
    from lsfr.bootstrap import Bootstrap, component_blocks

    qids = ["q3", "q1", "q2", "q0"]
    comp = {"q0": "b", "q1": "a", "q2": "b", "q3": "a"}
    blocks = component_blocks(qids, comp)
    assert [b.tolist() for b in blocks] == [[0, 1], [2, 3]]     # "a" first, then "b"
    eng = Bootstrap(qids, comp, n_resamples=20, seed=1)
    for r in range(20):
        idx = eng.resample(r).tolist()
        assert len(idx) == 4 and idx.count(0) == idx.count(1)
        assert idx.count(2) == idx.count(3)


def test_resampled_means_equal_the_mean_over_resampled_questions():
    from lsfr.bootstrap import Bootstrap

    qids, comp, a, _ = _synthetic()
    a = a.copy()
    a[::7] = np.nan                                  # undefined on some questions
    eng = Bootstrap(qids, comp, n_resamples=40, seed=3)
    fast = eng.resampled_means(a)
    for r in range(40):
        assert fast[r] == pytest.approx(np.nanmean(a[eng.resample(r)]), abs=1e-12)
    two = eng.resampled_means(np.stack([a, 2 * a]))
    assert two.shape == (2, 40) and np.allclose(two[1], 2 * fast)
    alone = Bootstrap(["x", "y"], {"x": "x", "y": "y"}, n_resamples=30, seed=0)
    means = alone.resampled_means(np.array([1.0, np.nan]))
    assert np.isnan(means).any() and set(means[~np.isnan(means)]) == {1.0}


def test_paired_contrast_is_deterministic_and_seeded():
    from lsfr.bootstrap import paired_contrast

    qids, comp, a, b = _synthetic()
    one = paired_contrast(qids, comp, a, b, n_resamples=500)
    assert one == paired_contrast(qids, comp, a, b, n_resamples=500)
    other = paired_contrast(qids, comp, a, b, n_resamples=500, seed=7)
    assert other["point"] == one["point"] and other["ci95"] != one["ci95"]
    assert one["point"] == pytest.approx(a.mean() - b.mean())
    assert one["ci95"][0] < one["point"] < one["ci95"][1]
    assert one["n_questions"] == 300 and one["n_resamples_used"] == 500


def test_component_resampling_differs_from_question_resampling():
    from lsfr.bootstrap import paired_contrast

    rng = np.random.default_rng(0)
    n_comp, size = 40, 5
    qids = [f"q{i:03d}" for i in range(n_comp * size)]
    by_component = {q: f"c{i // size:02d}" for i, q in enumerate(qids)}
    by_question = {q: q for q in qids}
    # questions of a component share their gain, as they share gold documents
    a = np.repeat(rng.normal(0, 1, n_comp), size) + rng.normal(0, 0.05, len(qids))
    b = np.zeros(len(qids))
    comp = paired_contrast(qids, by_component, a, b, n_resamples=2000)
    quest = paired_contrast(qids, by_question, a, b, n_resamples=2000)
    assert comp["point"] == quest["point"]
    assert (comp["n_components"], quest["n_components"]) == (40, 200)
    width = lambda r: r["ci95"][1] - r["ci95"][0]     # noqa: E731
    assert width(comp) > 1.5 * width(quest)           # about sqrt(5) wider


def test_bonferroni_interval_contains_the_95_interval():
    from lsfr.bootstrap import Bootstrap, bonferroni_percentiles, paired_contrast

    assert bonferroni_percentiles(6) == [100 * 0.05 / 12, 100 * (1 - 0.05 / 12)]
    qids, comp, a, b = _synthetic()
    r = paired_contrast(qids, comp, a, b, family_size=6, n_resamples=2000)
    assert r["family_size"] == 6
    assert r["ci_bonferroni"][0] < r["ci95"][0] < r["ci95"][1] < r["ci_bonferroni"][1]
    eng = Bootstrap(qids, comp, n_resamples=2000)
    diffs = eng.resampled_means(a) - eng.resampled_means(b)
    assert r["ci_bonferroni"] == pytest.approx(
        np.percentile(diffs, bonferroni_percentiles(6)).tolist())
    assert "ci_bonferroni" not in paired_contrast(qids, comp, a, b, n_resamples=50)


def test_paired_contrast_drops_undefined_questions_before_drawing():
    from lsfr.bootstrap import Bootstrap, paired_contrast

    qids, comp, a, b = _synthetic()
    a = a.copy()
    a[:120] = np.nan                                  # e.g. another first-pass state
    r = paired_contrast(qids, comp, a, b, n_resamples=300)
    sub = qids[120:]
    direct = Bootstrap(sub, comp, n_resamples=300).contrast(a[120:], b[120:])
    assert r == direct and r["n_questions"] == 180
    assert r["n_components"] == len({comp[q] for q in sub})
    empty = paired_contrast(qids, comp, np.full(300, np.nan), b, n_resamples=10)
    assert empty["n_questions"] == 0 and "ci95" not in empty


def test_two_layer_contrast_resamples_seeds():
    from lsfr.bootstrap import Bootstrap, SeedDraws, two_layer_contrast

    qids, comp, a, b = _synthetic()
    rng = np.random.default_rng(5)
    A = np.stack([a + rng.normal(0, 0.3, len(a)) + shift for shift in (0.0, 0.2, -0.2)])
    eng = Bootstrap(qids, comp, n_resamples=400)
    r = two_layer_contrast(eng, A, b)
    assert r["kind"] == "two_layer_seed_component" and r["seed_layer"] == "one_side_seeded"
    assert r["point"] == pytest.approx(A.mean() - b.mean())
    assert len(r["per_seed"]) == 3 and r["seed_std"] > 0.1
    # the definition, resample by resample
    diffs = []
    for i in range(400):
        idx, seeds = eng.resample(i), eng.seed_draws[i]
        diffs.append(np.mean([A[s][idx].mean() for s in seeds]) - b[idx].mean())
    assert r["ci95"] == pytest.approx(np.percentile(diffs, [2.5, 97.5]).tolist())
    # seeds that do not differ leave the component interval
    same = two_layer_contrast(eng, np.stack([a, a, a]), b)
    assert same["ci95"] == pytest.approx(eng.contrast(a, b)["ci95"])
    assert r["ci95"][1] - r["ci95"][0] > same["ci95"][1] - same["ci95"][0]
    # a separate seed stream, and independent seeds on the two sides
    B2 = np.stack([b, b + 0.1, b - 0.1])
    draws = SeedDraws(eng)
    paired = two_layer_contrast(eng, A, B2, draws=draws, family_size=6)
    indep = two_layer_contrast(eng, A, B2, draws=draws, independent_seeds=True)
    assert paired["seed_layer"] == "paired" and indep["seed_layer"] == "independent"
    assert paired["point"] == pytest.approx(indep["point"])
    assert paired["ci95"] != indep["ci95"] and "ci_bonferroni" in paired
    with pytest.raises(ValueError):
        two_layer_contrast(eng, A, B2, independent_seeds=True)
    with pytest.raises(ValueError):
        two_layer_contrast(eng, A[:2], b)


def test_seed_mean_and_net_counts():
    from lsfr.bootstrap import net_counts, seed_mean

    per_seed = np.array([[1.0, np.nan, 0.0, np.nan], [0.0, 1.0, 0.0, np.nan]])
    m = seed_mean(per_seed)
    assert m[:3].tolist() == [0.5, 1.0, 0.0] and np.isnan(m[3])
    a = np.array([1, 0, 1, 1, np.nan])
    b = np.array([0, 1, 1, 0, 1.0])
    assert net_counts(a, b) == {"n_gained": 2, "n_lost": 1, "net": 1}


def test_bootstrap_command_line(toy_dataset, tmp_path, capsys):
    from lsfr import bootstrap
    from lsfr.data import prepare as data
    from lsfr.utils import write_jsonl

    qids = sorted(data.load_questions("toy", "dev"))
    states = ["complete", "partial"] * 4
    paths = {}
    for name, em in (("s13", [1, 1, 0, 1, 1, 1, 0, 1]), ("s42", [1, 1, 1, 1, 0, 1, 0, 1]),
                     ("base", [1, 0, 0, 0, 1, 0, 0, 1])):
        paths[name] = tmp_path / name / "per_question.jsonl"
        write_jsonl(paths[name], [
            {"qid": q, "state": s, "em70": e, "pr20": None if s == "complete" else e}
            for q, s, e in zip(qids, states, em)])
    args = ["--dataset", "toy", "--a", str(paths["s13"]), str(paths["s42"]),
            "--b", str(paths["base"]), "--resamples", "200"]
    rec = bootstrap.main(args + ["--metric", "em70", "--out", str(tmp_path / "c.json")])
    assert rec["point"] == pytest.approx((6 + 6) / 16 - 3 / 8)
    assert rec["n_questions"] == 8 and rec["n_runs_a"] == 2
    assert rec["net"] == {"n_gained": 4, "n_lost": 1, "net": 3}
    assert json.loads((tmp_path / "c.json").read_text())["ci95"] == rec["ci95"]
    assert json.loads(capsys.readouterr().out)["metric"] == "em70"
    pr = bootstrap.main(args + ["--metric", "pr20"])      # undefined on complete ones
    assert pr["n_questions"] == 4
    part = bootstrap.main(args + ["--metric", "em70", "--state", "partial",
                                  "--family-size", "5"])
    assert part["n_questions"] == 4 and part["state"] == "partial"
    assert part["family_size"] == 5
    two = bootstrap.main(args + ["--metric", "em70", "--two-layer"])
    assert two["kind"] == "two_layer_seed_component"
    write_jsonl(paths["base"], [{"qid": qids[0], "state": "complete", "em70": 1}])
    with pytest.raises(ValueError):
        bootstrap.main(args)


# ---- the clock ----------------------------------------------------------------
class _Ticks:
    """A clock that advances by one on every reading, and a counting sync."""

    def __init__(self):
        self.t = 0
        self.n_sync = 0

    def clock(self):
        self.t += 1
        return self.t

    def sync(self):
        self.n_sync += 1


def _run(mode, stages, interval=()):
    from lsfr.timing import StageClock

    ticks = _Ticks()
    timer = StageClock(ticks.sync, mode, interval, ticks.clock)
    with timer:
        for s in stages:
            with timer.stage(s):
                ticks.t += 10               # the work of a stage
    return timer, ticks


def test_request_clock_synchronises_at_the_two_ends_only():
    from lsfr.timing import STAGES

    timer, ticks = _run("request", STAGES)
    assert ticks.n_sync == 2 and timer.stage_ns == {} and timer.interval_ns is None
    assert timer.total_ns == 7 * 10 + 1
    assert timer.calls == {s: 1 for s in STAGES}


def test_stage_clock_times_every_stage():
    from lsfr.timing import STAGES

    timer, ticks = _run("stages", STAGES)
    assert ticks.n_sync == 2 + 2 * len(STAGES)
    assert timer.stage_ns == {s: 11 for s in STAGES}
    assert timer.total_ns > sum(timer.stage_ns.values())


def test_feedback_clock_spans_selection_to_calibration():
    from lsfr.timing import FEEDBACK_STAGES, STAGES, TimingError

    timer, ticks = _run("feedback", STAGES, FEEDBACK_STAGES)
    assert ticks.n_sync == 4                       # request ends and interval ends
    assert timer.interval_ns == 3 * 10 + 1         # three stages, no search inside
    assert timer.interval_ns < timer.total_ns and timer.stage_ns == {}
    no_cal = tuple(s for s in STAGES if s != "feedback_calibrate")
    timer, _ = _run("feedback", no_cal, ("feedback_select", "feedback_encode"))
    assert timer.interval_ns == 2 * 10 + 1
    with pytest.raises(TimingError):               # a declared stage did not run
        _run("feedback", no_cal, FEEDBACK_STAGES)
    with pytest.raises(TimingError):               # nothing to time
        _run("feedback", ("first_pass_encode",), ())


def test_clock_refuses_misuse():
    from lsfr.timing import StageClock, TimingError

    timer = StageClock()
    with pytest.raises(TimingError):
        with timer.stage("merge"):                 # outside a request
            pass
    with timer:
        with pytest.raises(TimingError):
            with timer.stage("a"):
                with timer.stage("b"):             # nested
                    pass
    with pytest.raises(TimingError):
        timer.__enter__()                          # used twice
    with pytest.raises(ValueError):
        StageClock(mode="everything")


def test_percentile_and_summaries():
    from lsfr.timing import mean_of_repeats, percentile, summarize

    assert percentile([4.0, 1.0, 3.0, 2.0], 0.5) == 2.5
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 0.95) == pytest.approx(4.8)
    values = [float(v) for v in range(1, 201)]
    assert percentile(values, 0.95) == pytest.approx(np.percentile(values, 95))
    s = summarize([1.0, 2.0, 3.0, 10.0])
    assert s == {"n": 4, "mean_ms": 4.0, "median_ms": 2.5,
                 "p95_ms": pytest.approx(8.95)}
    m = mean_of_repeats([s, summarize([3.0, 4.0, 5.0, 12.0])])
    assert m["mean_ms"] == 5.0 and m["median_ms"] == 3.5 and m["n_repeats"] == 2


# ---- a stand-in retriever ------------------------------------------------------
class _Retriever:
    """Deterministic stand-in for ``lsfr.pipeline.Retriever`` on the toy corpus."""

    device = "cpu"

    def __init__(self, corpus, dim: int = 16):
        self.corpus = corpus
        rng = np.random.default_rng(0)
        self.doc_vecs = rng.normal(size=(corpus.n_docs, dim)).astype(np.float32)
        self.dim = dim
        self.n_search = 0

    def _vec(self, text: str) -> np.ndarray:
        seed = int.from_bytes(text.encode()[:8].ljust(8, b"0"), "big") % (2 ** 32)
        rng = np.random.default_rng(seed + len(text))
        return rng.normal(size=self.dim).astype(np.float32)

    def encode_question(self, question):
        return self._vec(question)

    def search(self, vec, k, exclude=None):
        self.n_search += 1
        scores = self.doc_vecs @ vec
        if exclude is not None:
            scores = scores.copy()
            scores[np.asarray(exclude, dtype=np.int64)] = -np.inf
        order = np.lexsort((np.arange(len(scores)), -scores))[:k]
        return [int(d) for d in order], [float(scores[d]) for d in order]

    def feedback_vector(self, question, rows):
        text = question + " " + " ".join(self.corpus.sentence(int(r)) for r in rows)
        ids = [len(w) for w in text.split()]
        return self._vec(text[::-1]), SimpleNamespace(input_ids=ids,
                                                      input_ids_sha256="0" * 64)


def _toy_system(calibrated: bool):
    import torch

    from lsfr.config import dataset_dir
    from lsfr.data.corpus import Corpus
    from lsfr.pipeline import LSFR

    class Shift(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.normalize(x.flip(-1) + 0.5, dim=-1)

    rt = _Retriever(Corpus(dataset_dir("toy") / "corpus"))
    return LSFR(rt, rule="lead", calibrator=Shift() if calibrated else None,
                k0=6, k1=4)


@pytest.mark.parametrize("calibrated", [True, False])
def test_timed_path_returns_what_lsfr_retrieve_returns(toy_dataset, calibrated):
    from lsfr.data import prepare as data
    from lsfr.timing import (CALIBRATE, FEEDBACK_STAGES, STAGES, StageClock, lsfr_stages,
                             timed_lsfr)

    system = _toy_system(calibrated)
    stages = lsfr_stages(system)
    assert stages == (STAGES if calibrated else
                      tuple(s for s in STAGES if s != CALIBRATE))
    for question in list(data.load_questions("toy", "dev").values()):
        ref = system.retrieve(question)
        timer = StageClock(mode="feedback",
                           interval=tuple(s for s in stages if s in FEEDBACK_STAGES))
        with timer:
            out = timed_lsfr(system, question, timer)
        assert (out["c0"], out["c1"]) == (ref["c0"], ref["c1"])
        assert len(out["c0"]) == 6 and len(out["c1"]) == 4
        assert not set(out["c0"]) & set(out["c1"])
        assert list(timer.calls) == list(stages) and timer.interval_ns > 0
    if calibrated:                                  # the calibrator changes C1
        plain = _toy_system(False)
        assert any(plain.retrieve(q)["c1"] != system.retrieve(q)["c1"]
                   for q in data.load_questions("toy", "dev").values())


def test_timed_one_pass_matches_the_control(toy_dataset):
    from lsfr.data import prepare as data
    from lsfr.pipeline import one_pass
    from lsfr.timing import ONE_PASS_STAGES, StageClock, timed_one_pass

    rt = _toy_system(False).retriever
    for question in data.load_questions("toy", "dev").values():
        timer = StageClock(mode="stages")
        with timer:
            out = timed_one_pass(rt, question, timer, 6, 4)
        assert out == one_pass(rt, question, 6, 4)
        assert tuple(timer.stage_ns) == ONE_PASS_STAGES


def test_measure_work_reports_every_clock(toy_dataset):
    from lsfr.timing import lsfr_stages, measure_work, timed_lsfr, timing_questions

    system = _toy_system(True)
    sample = timing_questions("toy", n_timed=5, n_warmup=2)
    ticks = _Ticks()
    rec = measure_work(lambda q, clock: timed_lsfr(system, q, clock), system.retrieve,
                       sample["timed"], sample["warmup"], sync=ticks.sync,
                       stages=lsfr_stages(system), repeats=3, clock=ticks.clock)
    assert rec["full_request"]["n"] == 5 and rec["full_request"]["n_repeats"] == 3
    assert rec["full_request"]["mean_ms"] == pytest.approx(1e-6)       # one tick
    assert rec["feedback_construction"]["median_ms"] == pytest.approx(1e-6)
    assert list(rec["stages"]) == list(lsfr_stages(system))
    assert {len(v) for v in rec["per_repeat"].values()} == {3}
    # 7 questions x 3 repeats x 3 clocks, plus the reference pass, two searches each
    assert system.retriever.n_search == 2 * (7 * 3 * 3 + 7)
    one = measure_work(lambda q, clock: timed_lsfr(system, q, clock), system.retrieve,
                       sample["timed"], sample["warmup"], stages=lsfr_stages(system),
                       repeats=1, modes=("request",))
    assert set(one["per_repeat"]) == {"request"} and one["full_request"]["mean_ms"] > 0


def test_run_block_checks_the_timed_candidates(toy_dataset):
    from lsfr.timing import TimingError, lsfr_stages, run_block, timed_lsfr

    system = _toy_system(False)
    timed, warm = [("q1", "When was the River 0 linked?")], [("q0", "Warm up?")]
    ref = system.retrieve(timed[0][1])

    def work(question, clock):
        return timed_lsfr(system, question, clock)

    good = {"q0": None, "q1": (ref["c0"], ref["c1"])}
    good["q0"] = tuple(system.retrieve(warm[0][1])[k] for k in ("c0", "c1"))
    recs = run_block(work, timed, warm, stages=lsfr_stages(system), expected=good,
                     mode="stages")
    assert [r["qid"] for r in recs] == ["q1"]            # the warm-up is not recorded
    assert set(recs[0]["stages_ms"]) == set(lsfr_stages(system))
    bad = dict(good, q1=(ref["c0"], ref["c1"][::-1]))
    with pytest.raises(TimingError):
        run_block(work, timed, warm, expected=bad)
    with pytest.raises(TimingError):                     # a stage that never ran
        run_block(work, timed, warm, stages=lsfr_stages(system) + ("extra",))


# ---- the entry points, with stand-in models -----------------------------------
def _patch_models(monkeypatch, system):
    """Make ``Retriever`` and ``build_system`` return the toy stand-ins."""
    import lsfr.pipeline
    import lsfr.run

    rt = system.retriever
    rt.index = SimpleNamespace(shards=lambda: [])
    monkeypatch.setattr(lsfr.pipeline, "Retriever",
                        lambda dataset, encoder="bge", device=None: rt)
    monkeypatch.setattr(lsfr.run, "build_system", lambda retriever, **kw: system)


def test_timing_command_line(toy_dataset, tmp_path, monkeypatch):
    import lsfr.timing as T

    _patch_models(monkeypatch, _toy_system(True))
    out = tmp_path / "timing.json"
    T.main(["--dataset", "toy", "--n-timed", "5", "--n-warmup", "2", "--repeats", "2",
            "--out", str(out)])
    rec = json.loads(out.read_text())
    assert list(rec) == ["one_pass", "lsfr"]            # the control is timed first
    one, two = rec["one_pass"], rec["lsfr"]
    assert one["stages_run"] == list(T.ONE_PASS_STAGES) and one["seed"] is None
    assert "feedback_construction" not in one           # nothing to construct
    assert two["stages_run"] == list(T.STAGES) and two["seed"] == 42
    assert two["full_request"]["n"] == 5 and two["full_request"]["n_repeats"] == 2
    assert two["feedback_construction"]["mean_ms"] > 0
    assert set(two["stages"]) == set(T.STAGES)
    assert two["question_sample"] == "salted_hash" and two["batch_size"] == 1
    assert two["gpu_memory"] is None and "CPU" in two["note"]


def test_end_to_end_timing(toy_dataset, tmp_path, monkeypatch):
    import lsfr.rules
    from downstream import reader as R
    from downstream import rerank as RR
    from downstream import timing as DT

    system = _toy_system(True)
    _patch_models(monkeypatch, system)

    class Scorer:
        def __init__(self, device="cpu", batch_size=128, half=True):
            pass

        def load(self):
            return self

        def score(self, question, passages):
            return np.array([len(p) % 13 for p in passages], dtype=np.float32)

    class Reader:
        backend = "transformers"
        n_calls = 0

        def __init__(self, revision, device=None):
            pass

        def load(self):
            return self

        def generate(self, users):
            Reader.n_calls += len(users)
            return [{"raw": "Answer: 1807.\nmore", "n_prompt_tokens": 1,
                     "n_gen_tokens": 1} for _ in users]

    # one request: candidates, 70-style rerank, window, prompt, answer
    corpus = system.retriever.corpus
    request = DT.make_request(system.retrieve, Scorer(), Reader("r"), corpus, "pure", 3)
    c0, c1, top, pred = request("When was the River 0 linked to Castle 1?")
    ref = system.retrieve("When was the River 0 linked to Castle 1?")
    scores = dict(zip(c0 + c1, Scorer().score("", RR.passages(corpus, c0 + c1))))
    assert (c0, c1) == (ref["c0"], ref["c1"]) and pred == "1807"
    assert top == RR.window(c0, c1, scores, "pure", 3)

    ticks = _Ticks()
    seen = []
    rec = DT.time_requests(seen.append, [("a", "A?"), ("b", "B?")], [("w", "W?")],
                           sync=ticks.sync, repeats=3, clock=ticks.clock)
    assert seen == ["W?"] + ["A?", "B?"] * 3            # one warm-up, three repeats
    assert rec == {"n": 2, "repeats": 3, "mean_ms": pytest.approx(1e-6),
                   "median_ms": pytest.approx(1e-6), "p95_ms": pytest.approx(1e-6)}
    assert ticks.n_sync == 2 * 6

    monkeypatch.setattr(lsfr.rules, "CrossEncoder", Scorer)
    monkeypatch.setattr(R, "TransformersReader", Reader)
    Reader.n_calls = 0
    out = tmp_path / "end_to_end.json"
    DT.main(["--dataset", "toy", "--backend", "transformers", "--n-timed", "4",
             "--n-warmup", "1", "--repeats", "2", "--out", str(out)])
    rec = json.loads(out.read_text())
    assert list(rec["systems"]) == ["one_pass", "lsfr"]
    assert all(s["n"] == 4 and s["repeats"] == 2 and s["mean_ms"] > 0
               for s in rec["systems"].values())
    assert Reader.n_calls == 2 * (1 + 4 * 2)
    assert rec["reader_backend"] == "transformers" and "not the paper" in rec["note"]
    assert rec["rule"] == "pure" and rec["k"] == 10


# ---- the question sample -------------------------------------------------------
def test_timing_sample_of_the_paper_is_well_formed():
    from lsfr.timing import N_TIMED, N_WARMUP, SAMPLE_FILE

    sample = json.loads(SAMPLE_FILE.read_text())
    assert sorted(sample) == ["2wiki", "hotpotqa", "musique"]
    for part in sample.values():
        assert len(part["timed"]) == N_TIMED and len(part["warmup"]) == N_WARMUP
        assert len(set(part["timed"]) | set(part["warmup"])) == N_TIMED + N_WARMUP


def test_timing_questions_rule(toy_dataset, tmp_path, monkeypatch):
    import lsfr.timing as T
    from lsfr.data import prepare as data

    dev = data.load_questions("toy", "dev")
    s = T.timing_questions("toy", n_timed=5, n_warmup=2)
    ids = [q for q, _ in s["timed"]] + [q for q, _ in s["warmup"]]
    assert s["source"] == "salted_hash" and ids == T.sample_order(dev, "toy")[:7]
    assert all(text == dev[q] for q, text in s["timed"] + s["warmup"])
    assert s == T.timing_questions("toy", n_timed=5, n_warmup=2)
    assert T.sample_order(dev, "toy") != T.sample_order(dev, "toy", salt="other")
    with pytest.raises(T.TimingError):
        T.timing_questions("toy", n_timed=8, n_warmup=1)     # only 8 dev questions

    listed = sorted(dev)
    path = tmp_path / "sample.json"
    path.write_text(json.dumps({"toy": {"timed": listed[:4], "warmup": listed[4:6]}}))
    monkeypatch.setattr(T, "SAMPLE_FILE", path)
    s = T.timing_questions("toy", n_timed=4, n_warmup=2)
    assert s["source"] == "paper" and [q for q, _ in s["timed"]] == listed[:4]
    s = T.timing_questions("toy", n_timed=2, n_warmup=1)
    assert s["source"] == "paper_prefix" and [q for q, _ in s["warmup"]] == listed[4:5]
    path.write_text(json.dumps({"toy": {"timed": ["nope"], "warmup": listed[:1]}}))
    with pytest.raises(T.TimingError):
        T.timing_questions("toy", n_timed=1, n_warmup=1)
