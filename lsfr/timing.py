"""Latency of LSFR and of the one-pass control.

Protocol of the paper: one GPU, the models and the sentence index loaded and
resident on the device before any clock starts, one question at a time (batch
size 1), 200 development questions timed after 20 warm-up questions, three
repeats, the weights of seed 42. The paper's host pinned the process to eight
CPU cores (``taskset -c 0-7``, thread counts set to 8).

A request is timed with ``time.perf_counter_ns`` and the device is synchronised
(``torch.cuda.synchronize``) wherever a clock is read. Synchronising inside a
request slows it down, so three clocks run as separate passes over the same
questions and their numbers are never mixed:

  request   synchronise at the two ends of a request only. This is the
            full-request latency: from the question text to the 70 candidates.
  feedback  also synchronise where feedback construction starts and ends: from
            C0 being available to the feedback query vector being ready
            (sentence selection, packing, encoding, calibration; no search).
  stages    synchronise around every stage. A diagnostic of where the time
            goes; its total is not a request latency.

Stages, in execution order: ``first_pass_encode``, ``first_pass_search``,
``feedback_select``, ``feedback_encode``, ``feedback_calibrate``,
``second_search``, ``merge``. The one-pass control has the first two and
``merge``.

Every pass warms up first. Each repeat is summarised on its own (mean, median
and 95th percentile over the timed questions, linear interpolation) and the
repeats are then averaged; repeats are never pooled as extra questions. The
timed path calls the same methods as ``LSFR.retrieve`` and every timed request
is compared, outside the clock, with the candidates ``LSFR.retrieve`` returns.

The questions are the 200 + 20 of the paper, listed in
``timing_questions.json``: the development questions were ordered by the SHA-256
of a salted question identifier, the first 200 are timed and the next 20 warm
up. No gold label and no retrieval result enters the choice. A dataset without
a listed sample gets the same rule with the salt ``lsfr-timing``.

    python -m lsfr.timing --dataset hotpotqa --encoder bge --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from .config import DATASETS, ENCODERS, K0, K1, OUT_DIR, SEEDS
from .metrics import check_candidates

N_TIMED = 200
N_WARMUP = 20
REPEATS = 3
SAMPLE_SALT = "lsfr-timing"
SAMPLE_FILE = Path(__file__).with_name("timing_questions.json")

FIRST_ENCODE = "first_pass_encode"
FIRST_SEARCH = "first_pass_search"
SELECT = "feedback_select"
FEEDBACK_ENCODE = "feedback_encode"
CALIBRATE = "feedback_calibrate"
SECOND_SEARCH = "second_search"
MERGE = "merge"
STAGES = (FIRST_ENCODE, FIRST_SEARCH, SELECT, FEEDBACK_ENCODE, CALIBRATE,
          SECOND_SEARCH, MERGE)
FEEDBACK_STAGES = (SELECT, FEEDBACK_ENCODE, CALIBRATE)

MODES = ("request", "feedback", "stages")
SYSTEMS = ("one_pass", "lsfr")


class TimingError(RuntimeError):
    pass


def device_sync(device: str) -> Callable[[], None]:
    """Wait for the device's queued work; does nothing on a CPU."""
    if not str(device).startswith("cuda"):
        return lambda: None
    import torch

    selected = torch.device(device)
    return lambda: torch.cuda.synchronize(selected)


class StageClock:
    """Wall clock of one request, used once.

    ``mode`` sets where the device is synchronised (see the module docstring).
    ``interval`` names the stages of feedback construction this request runs;
    in ``feedback`` mode the clock opens on entering the first of them, closes
    on leaving the last, and refuses a request that ran other stages than the
    declared ones.
    """

    def __init__(self, sync: Callable[[], None] | None = None, mode: str = "request",
                 interval: tuple[str, ...] = (),
                 clock: Callable[[], int] = time.perf_counter_ns):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "feedback" and not interval:
            raise TimingError("this request has no feedback construction to time")
        self.sync = sync or (lambda: None)
        self.mode, self.interval, self.clock = mode, tuple(interval), clock
        self.calls: dict[str, int] = {}
        self.stage_ns: dict[str, int] = {}
        self.interval_ns: int | None = None
        self.total_ns: int | None = None
        self._start = None
        self._interval_start = None
        self._seen: list[str] = []
        self._active = False

    def __enter__(self):
        if self._start is not None:
            raise TimingError("a StageClock times one request")
        self.sync()
        self._start = self.clock()
        return self

    def __exit__(self, kind, value, traceback):
        self.sync()
        self.total_ns = self.clock() - self._start
        if kind is None and self.mode == "feedback":
            seen = tuple(s for s in self._seen if s in self.interval)
            if self.interval_ns is None or seen != self.interval:
                raise TimingError(f"the request ran {list(seen)} but declares "
                                  f"{list(self.interval)} as feedback construction")
        return False

    @contextmanager
    def stage(self, name: str):
        if self._start is None or self.total_ns is not None:
            raise TimingError("stages must be inside an active request")
        if self._active:
            raise TimingError("nested stages would count time twice")
        self._active = True
        self.calls[name] = self.calls.get(name, 0) + 1
        self._seen.append(name)
        every = self.mode == "stages"
        opening = self.mode == "feedback" and name == self.interval[0]
        closing = self.mode == "feedback" and name == self.interval[-1]
        try:
            if every or opening:
                self.sync()
                start = self.clock()
                if opening:
                    self._interval_start = start
            yield
            if every:
                self.sync()
                self.stage_ns[name] = self.stage_ns.get(name, 0) + self.clock() - start
            if closing:
                self.sync()
                if self._interval_start is None:
                    raise TimingError(f"interval closed at {name!r} before it opened")
                self.interval_ns = self.clock() - self._interval_start
        finally:
            self._active = False


# ---- the timed paths ----------------------------------------------------------
def lsfr_stages(system) -> tuple[str, ...]:
    """Stages one LSFR request runs; calibration only when a calibrator is loaded."""
    return tuple(s for s in STAGES if s != CALIBRATE or system.calibrator is not None)


def timed_lsfr(system, question: str, clock: StageClock) -> dict:
    """``LSFR.retrieve`` with the clock around each step."""
    rt = system.retriever
    with clock.stage(FIRST_ENCODE):
        q_vec = rt.encode_question(question)
    with clock.stage(FIRST_SEARCH):
        c0, _ = rt.search(q_vec, system.k0)
    with clock.stage(SELECT):
        rows = system.select(question, q_vec, c0)
    with clock.stage(FEEDBACK_ENCODE):
        vec, _packed = rt.feedback_vector(question, rows)
    if system.calibrator is not None:
        with clock.stage(CALIBRATE):
            vec = system.calibrate(vec)
    with clock.stage(SECOND_SEARCH):
        c1, _ = rt.search(vec, system.k1, exclude=c0)
    with clock.stage(MERGE):
        check_candidates(c0, c1, system.k0, system.k1)
        out = {"c0": c0, "c1": c1}
    return out


ONE_PASS_STAGES = (FIRST_ENCODE, FIRST_SEARCH, MERGE)


def timed_one_pass(retriever, question: str, clock: StageClock, k0: int = K0,
                   k1: int = K1) -> dict:
    """``pipeline.one_pass`` with the clock around each step."""
    with clock.stage(FIRST_ENCODE):
        q_vec = retriever.encode_question(question)
    with clock.stage(FIRST_SEARCH):
        docs, _ = retriever.search(q_vec, k0 + k1)
    with clock.stage(MERGE):
        c0, c1 = docs[:k0], docs[k0:]
        check_candidates(c0, c1, k0, k1)
        out = {"c0": c0, "c1": c1}
    return out


# ---- the question sample ------------------------------------------------------
def sample_order(qids, dataset: str, salt: str = SAMPLE_SALT) -> list[str]:
    """Question ids ordered by the SHA-256 of ``salt/dataset/qid``, then by id."""
    return sorted(qids, key=lambda q: (
        hashlib.sha256(f"{salt}/{dataset}/{q}".encode()).hexdigest(), q))


def timing_questions(dataset: str, n_timed: int = N_TIMED, n_warmup: int = N_WARMUP,
                     split: str = "dev") -> dict:
    """The timed and warm-up questions as ``[(qid, text), ...]`` lists.

    ``source`` is ``"paper"`` for the sample of the paper, ``"paper_prefix"``
    when fewer questions are asked for (the first of each list are taken) and
    ``"salted_hash"`` for a dataset without a listed sample or a larger request.
    """
    from .data.prepare import load_questions
    from .utils import read_json

    questions = load_questions(dataset, split)
    listed = read_json(SAMPLE_FILE).get(dataset) if SAMPLE_FILE.exists() else None
    if listed and n_timed <= len(listed["timed"]) and n_warmup <= len(listed["warmup"]):
        timed, warm = listed["timed"][:n_timed], listed["warmup"][:n_warmup]
        full = (n_timed, n_warmup) == (len(listed["timed"]), len(listed["warmup"]))
        source = "paper" if full else "paper_prefix"
        absent = [q for q in timed + warm if q not in questions]
        if absent:
            raise TimingError(f"{dataset}: {len(absent)} listed timing questions are "
                              f"not {split} questions; prepare the dataset first")
    else:
        if len(questions) < n_timed + n_warmup:
            raise TimingError(f"{dataset}: {len(questions)} {split} questions, "
                              f"{n_timed + n_warmup} needed")
        ranked = sample_order(questions, dataset)
        timed, warm = ranked[:n_timed], ranked[n_timed:n_timed + n_warmup]
        source = "salted_hash"
    if set(timed) & set(warm):
        raise TimingError("warm-up questions overlap the timed ones")
    return {"timed": [(q, questions[q]) for q in timed],
            "warmup": [(q, questions[q]) for q in warm], "source": source}


# ---- measuring ----------------------------------------------------------------
def percentile(values: list[float], probability: float) -> float:
    """Linear interpolation at position ``(n - 1) * probability``."""
    if not values or not 0 <= probability <= 1:
        raise ValueError("empty input or invalid percentile")
    values = sorted(values)
    pos = (len(values) - 1) * probability
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def summarize(values_ms: list[float]) -> dict:
    return {"n": len(values_ms), "mean_ms": statistics.mean(values_ms),
            "median_ms": percentile(values_ms, 0.50),
            "p95_ms": percentile(values_ms, 0.95)}


def mean_of_repeats(summaries: list[dict]) -> dict:
    """Average each statistic over the repeats."""
    return {"n": summaries[0]["n"], "n_repeats": len(summaries),
            **{k: statistics.mean(s[k] for s in summaries)
               for k in ("mean_ms", "median_ms", "p95_ms")}}


def run_block(work, timed, warmup, *, sync: Callable[[], None] | None = None,
              mode: str = "request", interval: tuple[str, ...] = (),
              stages: tuple[str, ...] | None = None, expected: dict | None = None,
              clock: Callable[[], int] = time.perf_counter_ns) -> list[dict]:
    """Warm up, then time every question once with ``work(question, clock)``.

    ``stages`` lists the stages a request must run, each exactly once.
    ``expected`` maps a question id to the ``(c0, c1)`` the request must
    return. Both checks happen after a request's clock has stopped.
    """
    sync = sync or (lambda: None)

    def execute(qid: str, question: str) -> dict:
        timer = StageClock(sync, mode, interval, clock)
        with timer:
            out = work(question, timer)
        if stages is not None and timer.calls != {s: 1 for s in stages}:
            raise TimingError(f"{qid}: the request ran {timer.calls}")
        if expected is not None and (list(out["c0"]), list(out["c1"])) != expected[qid]:
            raise TimingError(f"{qid}: the timed request returned other candidates "
                              f"than the scored path")
        rec = {"qid": qid, "total_ms": timer.total_ns / 1e6}
        if mode == "feedback":
            rec["feedback_ms"] = timer.interval_ns / 1e6
        if mode == "stages":
            rec["stages_ms"] = {s: ns / 1e6 for s, ns in timer.stage_ns.items()}
        return rec

    for qid, question in warmup:
        execute(qid, question)
    sync()
    return [execute(qid, question) for qid, question in timed]


def summarize_block(records: list[dict], mode: str) -> dict:
    """The statistics one pass contributes."""
    if mode == "request":
        return {"full_request": summarize([r["total_ms"] for r in records])}
    if mode == "feedback":
        return {"feedback_construction": summarize([r["feedback_ms"] for r in records])}
    names = list(records[0]["stages_ms"])
    return {s: summarize([r["stages_ms"][s] for r in records]) for s in names}


def measure_work(work, reference, timed, warmup, *, sync=None, stages, repeats=REPEATS,
                 modes=MODES, clock=time.perf_counter_ns) -> dict:
    """Time ``work(question, clock)`` in every mode, ``repeats`` times each.

    ``reference(question)`` is the scored path; its candidates are computed once
    per question before any clock starts and every timed request must match.
    """
    expected = {}
    for qid, question in list(warmup) + list(timed):
        ref = reference(question)
        expected[qid] = (list(ref["c0"]), list(ref["c1"]))
    interval = tuple(s for s in stages if s in FEEDBACK_STAGES)
    out: dict = {"stages_run": list(stages), "per_repeat": {}}
    for mode in modes:
        if mode == "feedback" and not interval:
            continue
        blocks = [summarize_block(
            run_block(work, timed, warmup, sync=sync, mode=mode, interval=interval,
                      stages=stages, expected=expected, clock=clock), mode)
            for _ in range(repeats)]
        out["per_repeat"][mode] = blocks
        merged = {k: mean_of_repeats([b[k] for b in blocks]) for k in blocks[0]}
        if mode == "stages":
            out["stages"] = merged
        else:
            out.update(merged)
    return out


def gpu_memory(device: str) -> dict | None:
    """Peak memory of this process on the device since the last reset."""
    if not str(device).startswith("cuda"):
        return None
    import torch

    free, total = torch.cuda.mem_get_info(torch.device(device))
    return {"torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            "device_used_bytes": int(total - free)}


def measure(dataset: str, encoder: str = "bge", seed: int = 42,
            system: str = "lsfr", *, retriever=None, device: str | None = None,
            rule: str = "selector", calibrated: bool = True,
            n_timed: int = N_TIMED, n_warmup: int = N_WARMUP,
            repeats: int = REPEATS, modes: tuple[str, ...] = MODES) -> dict:
    """Time one system (``"lsfr"`` or ``"one_pass"``) on one dataset.

    Returns mean, median and 95th percentile of the full request, of feedback
    construction and of every stage, each averaged over the repeats, and the
    peak GPU memory. Pass a loaded ``retriever`` to time several systems on one
    copy of the index; time ``one_pass`` before the selector and the calibrator
    are loaded so that its memory figure does not include them.
    """
    import torch

    from .pipeline import Retriever, one_pass
    from .run import build_system

    if system not in SYSTEMS:
        raise ValueError(f"system must be one of {SYSTEMS}")
    retriever = retriever or Retriever(dataset, encoder, device)
    device = retriever.device
    sample = timing_questions(dataset, n_timed, n_warmup)
    retriever.index.shards()       # the index is on the device before any clock
    if system == "lsfr":
        model = build_system(retriever, seed=seed, rule=rule, calibrated=calibrated)
        stages = lsfr_stages(model)

        def work(question, clock):
            return timed_lsfr(model, question, clock)

        reference = model.retrieve
    else:
        stages = ONE_PASS_STAGES

        def work(question, clock):
            return timed_one_pass(retriever, question, clock)

        def reference(question):
            return one_pass(retriever, question)

    on_gpu = str(device).startswith("cuda")
    if on_gpu:
        torch.cuda.reset_peak_memory_stats(device)
    print(f"[timing] {dataset}/{encoder} {system}: {len(sample['timed'])} questions "
          f"after {len(sample['warmup'])} warm-up, {repeats} repeats", flush=True)
    t0 = time.time()
    rec = measure_work(work, reference, sample["timed"], sample["warmup"],
                       sync=device_sync(device), stages=stages, repeats=repeats,
                       modes=modes)
    rec.update({"dataset": dataset, "encoder": encoder, "system": system,
                "seed": seed if system == "lsfr" else None,
                "rule": rule if system == "lsfr" else None,
                "calibrated": calibrated if system == "lsfr" else None,
                "device": str(device), "batch_size": 1,
                "n_timed": len(sample["timed"]), "n_warmup": len(sample["warmup"]),
                "repeats": repeats, "question_sample": sample["source"],
                "gpu_memory": gpu_memory(device),
                "wall_s": round(time.time() - t0, 1)})
    if not on_gpu:
        rec["note"] = "timed on a CPU; the paper's numbers are GPU measurements"
    return rec


def _line(name: str, s: dict | None) -> str:
    if s is None:
        return f"  {name:<24}{'-':>10}{'-':>10}{'-':>10}"
    return (f"  {name:<24}{s['mean_ms']:>10.2f}{s['median_ms']:>10.2f}"
            f"{s['p95_ms']:>10.2f}")


def print_report(rec: dict) -> None:
    print(f"\n{rec['dataset']} / {rec['encoder']} / {rec['system']} "
          f"(ms per question, mean of {rec['repeats']} repeats)")
    print(f"  {'':<24}{'mean':>10}{'median':>10}{'p95':>10}")
    print(_line("full request", rec.get("full_request")))
    print(_line("feedback construction", rec.get("feedback_construction")))
    for stage, s in (rec.get("stages") or {}).items():
        print(_line(f"  {stage}", s))
    mem = rec.get("gpu_memory")
    if mem:
        print(f"  peak GPU memory: {mem['torch_peak_allocated_bytes'] / 2**30:.2f} GiB "
              f"allocated, {mem['device_used_bytes'] / 2**30:.2f} GiB in use on the "
              f"device", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m lsfr.timing",
                                 description="Time LSFR and the one-pass control.")
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--encoder", default="bge", choices=sorted(ENCODERS))
    ap.add_argument("--seed", type=int, default=42, choices=SEEDS)
    ap.add_argument("--system", nargs="*", default=list(SYSTEMS), choices=SYSTEMS)
    ap.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--n-timed", type=int, default=N_TIMED)
    ap.add_argument("--n-warmup", type=int, default=N_WARMUP)
    ap.add_argument("--no-calibrator", action="store_true")
    ap.add_argument("--out", help="output JSON (default: under the outputs directory)")
    a = ap.parse_args(argv)

    from .pipeline import Retriever
    from .utils import write_json

    retriever = Retriever(a.dataset, a.encoder, a.device)
    out = {}
    for system in [s for s in SYSTEMS if s in a.system]:    # one_pass first
        out[system] = measure(a.dataset, a.encoder, a.seed, system,
                              retriever=retriever, calibrated=not a.no_calibrator,
                              n_timed=a.n_timed, n_warmup=a.n_warmup,
                              repeats=a.repeats)
        print_report(out[system])
    path = Path(a.out or OUT_DIR / a.dataset / a.encoder / "timing"
                / f"seed{a.seed}.json")
    write_json(path, out)
    print(f"\nwrote {path}", flush=True)
    print(json.dumps({s: {k: r[k]["mean_ms"] for k in
                          ("full_request", "feedback_construction") if k in r}
                      for s, r in out.items()}), flush=True)


if __name__ == "__main__":
    main()
