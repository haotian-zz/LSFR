"""End-to-end latency: question in, answer out.

One wall clock per request around the whole chain, in one process and on one
GPU: retrieval (the one-pass control or LSFR), reranking the 70 candidates,
cutting the top-10 window, building the prompt (document texts are fetched
inside the timed region) and one greedy generation of the reader. Batch size 1,
the device synchronised at the two ends of a request, prefix caching of the
reader off so that no request profits from an earlier one.

The questions are the 200 timing questions of ``lsfr.timing`` after its 20
warm-up questions. Each system warms up once and then runs the timed questions
three times; a question's latency is its mean over the repeats, and the report
gives the mean, the median and the 95th percentile over questions.

The reader takes 55% of the GPU memory here (90% in the quality runs), which
leaves room for the encoder, the resident index and the reranker.

    python -m downstream.timing --dataset hotpotqa --encoder bge --seed 42
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from lsfr.config import DATASETS, ENCODERS, K0, K1, OUT_DIR, SEEDS
from lsfr.timing import N_TIMED, N_WARMUP, REPEATS, device_sync, timing_questions

from . import reader as R
from . import rerank as RR

SYSTEMS = ("one_pass", "lsfr")
READER_GPU_SHARE = 0.55


def make_request(candidates, scorer, generator, corpus, rule: str = "pure",
                 k: int = RR.K_WINDOW):
    """Build ``request(question) -> (c0, c1, window, prediction)``.

    ``candidates(question)`` returns ``{"c0", "c1"}``, ``scorer`` is the loaded
    reranker and ``generator`` a loaded reader.
    """
    def request(question: str):
        rec = candidates(question)
        c0, c1 = rec["c0"], rec["c1"]
        cand = [int(d) for d in c0] + [int(d) for d in c1]
        logits = scorer.score(question, RR.passages(corpus, cand))
        scores = {d: float(v) for d, v in zip(cand, logits)}
        top = RR.window(c0, c1, scores, rule, k)
        user = R.render_user_message(
            question, [(corpus.title(d), corpus.doc_text(d)) for d in top])
        raw = generator.generate([user])[0]["raw"]
        return c0, c1, top, R.clean_prediction(raw)

    return request


def time_requests(request, timed, warmup, *, sync=None, repeats: int = REPEATS,
                  clock=time.perf_counter_ns) -> dict:
    """Warm up once, then time every question ``repeats`` times."""
    sync = sync or (lambda: None)
    for _qid, question in warmup:
        request(question)
    per_q: dict[str, list[float]] = {}
    for _ in range(repeats):
        for qid, question in timed:
            sync()
            t0 = clock()
            request(question)
            sync()
            per_q.setdefault(qid, []).append((clock() - t0) / 1e6)
    m = np.array([np.mean(v) for v in per_q.values()])
    return {"n": len(per_q), "repeats": repeats, "mean_ms": float(m.mean()),
            "median_ms": float(np.median(m)), "p95_ms": float(np.percentile(m, 95))}


def measure(dataset: str, encoder: str = "bge", seed: int = 42, *,
            systems=SYSTEMS, rule: str = "pure", k: int = RR.K_WINDOW,
            backend: str = "vllm", revision: str = R.READER_REVISION,
            device: str | None = None, repeats: int = REPEATS,
            n_timed: int = N_TIMED, n_warmup: int = N_WARMUP,
            reader_gpu_share: float = READER_GPU_SHARE) -> dict:
    """Time the full chain for the one-pass control and for LSFR."""
    from lsfr.pipeline import Retriever, one_pass
    from lsfr.rules import CrossEncoder
    from lsfr.run import build_system

    sample = timing_questions(dataset, n_timed, n_warmup)
    if backend == "vllm":       # the reader claims its share of the GPU first
        generator = R.VLLMReader(revision, prefix_caching=False,
                                 gpu_memory_utilization=reader_gpu_share).load()
    else:
        generator = R.TransformersReader(revision, device=device).load()
    retriever = Retriever(dataset, encoder, device)
    device = retriever.device
    retriever.index.shards()
    scorer = CrossEncoder(device, half=str(device).startswith("cuda")).load()
    out = {"dataset": dataset, "encoder": encoder, "seed": seed, "rule": rule, "k": k,
           "reader_backend": generator.backend, "device": str(device),
           "batch_size": 1, "n_timed": len(sample["timed"]),
           "n_warmup": len(sample["warmup"]), "question_sample": sample["source"],
           "interval": "question text to cleaned answer, one clock per request",
           "systems": {}}
    if generator.backend != "vllm":
        out["note"] = "reader backend is not the paper's (vLLM)"
    for system in [s for s in SYSTEMS if s in systems]:
        if system == "one_pass":
            def candidates(question):
                return one_pass(retriever, question, K0, K1)
        else:
            candidates = build_system(retriever, seed=seed).retrieve
        request = make_request(candidates, scorer, generator, retriever.corpus, rule, k)
        out["systems"][system] = time_requests(
            request, sample["timed"], sample["warmup"], sync=device_sync(device),
            repeats=repeats)
        print(f"[timing] {dataset} {system}: {out['systems'][system]}", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m downstream.timing",
                                 description="End-to-end latency, question to answer.")
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--encoder", default="bge", choices=sorted(ENCODERS))
    ap.add_argument("--seed", type=int, default=42, choices=SEEDS)
    ap.add_argument("--system", nargs="*", default=list(SYSTEMS), choices=SYSTEMS)
    ap.add_argument("--rule", default="pure", choices=RR.RULES)
    ap.add_argument("--k", type=int, default=RR.K_WINDOW)
    ap.add_argument("--backend", default="vllm", choices=R.BACKENDS,
                    help="vllm is the paper's backend; transformers is a fallback")
    ap.add_argument("--revision", default=R.READER_REVISION)
    ap.add_argument("--device", default=None)
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--n-timed", type=int, default=N_TIMED)
    ap.add_argument("--n-warmup", type=int, default=N_WARMUP)
    ap.add_argument("--out", help="output JSON (default: under the outputs directory)")
    a = ap.parse_args(argv)

    from lsfr.utils import write_json

    rec = measure(a.dataset, a.encoder, a.seed, systems=a.system, rule=a.rule, k=a.k,
                  backend=a.backend, revision=a.revision, device=a.device,
                  repeats=a.repeats, n_timed=a.n_timed, n_warmup=a.n_warmup)
    path = Path(a.out or OUT_DIR / a.dataset / a.encoder / "timing"
                / f"end_to_end_seed{a.seed}.json")
    write_json(path, rec)
    print(json.dumps(rec["systems"], indent=2), flush=True)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
