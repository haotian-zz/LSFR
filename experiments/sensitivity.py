"""Sensitivity to the number of feedback sentences, the pool depth and the budget.

    python -m experiments.sensitivity sentences   # L in {1, 2, 3}, validation questions
    python -m experiments.sensitivity pool        # K_doc in {8, 16, 32, 50}, validation
    python -m experiments.sensitivity budget      # K0 in {20, 50, 100} x K1 in {5, 10, 20, 40}

``sentences`` and ``pool`` use the seed-42 selector without the calibrator, as
in the paper. The paper also reports L in {1, 2} with a calibrator trained for
that L; the released calibrators are the L = 3 ones, so those two columns need
``python -m lsfr.train calibrator --sentences L`` first.

``budget`` runs on the development sets with the three seeds. For each budget
it reports the completeness of LSFR, of one-pass retrieval with the same number
of documents, and the depth one-pass retrieval needs to reach LSFR, searching
up to 540 documents. The sentence pool always comes from the top 16 documents.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from lsfr.config import DATASETS, ENCODERS, OUT_DIR, SEEDS
from lsfr.data import prepare as data
from lsfr.pipeline import Retriever
from lsfr.run import build_system, run_lsfr, run_questions, score

from .common import pct, save

SENTENCES = (1, 2, 3)
POOL_DOCS = (8, 16, 32, 50)
K0_GRID = (20, 50, 100)
K1_GRID = (5, 10, 20, 40)
ONE_PASS_DEPTH = 540


def _validation(ds, encoder, rt, limit, **kw):
    return run_lsfr(ds, encoder, 42, split="validation", calibrated=False,
                    retriever=rt, limit=limit, **kw)


def sentences(a) -> dict:
    out = {}
    for ds in a.dataset:
        rt = Retriever(ds, a.encoder, a.device)
        out[ds] = {n: _validation(ds, a.encoder, rt, a.limit, n_feedback=n)
                   for n in SENTENCES}
        print(f"{DATASETS[ds].name:<16}" + "".join(
            f"  L={n}: {pct(out[ds][n]['em70'])}" for n in SENTENCES))
        del rt
    return out


def pool(a) -> dict:
    out = {}
    for ds in a.dataset:
        rt = Retriever(ds, a.encoder, a.device)
        out[ds] = {k: _validation(ds, a.encoder, rt, a.limit, k_doc=k)
                   for k in POOL_DOCS}
        print(f"{DATASETS[ds].name:<16}" + "".join(
            f"  K_doc={k}: {pct(out[ds][k]['em70'])}" for k in POOL_DOCS))
        del rt
    return out


def min_complete_depth(gold: list[int], ranking: list[int]) -> float:
    """Smallest depth at which the ranking holds every gold document."""
    pos = {int(d): i + 1 for i, d in enumerate(ranking)}
    return max(pos.get(int(d), math.inf) for d in gold)


def budget(a) -> dict:
    out = {}
    for ds in a.dataset:
        rt = Retriever(ds, a.encoder, a.device)
        gold = data.load_gold(ds)
        questions = data.load_questions(ds, "dev")
        if a.limit:
            questions = {q: questions[q] for q in sorted(questions)[:a.limit]}
        base = OUT_DIR / ds / a.encoder / "dev"
        deep = run_questions(
            lambda q: {"ranking": rt.search(rt.encode_question(q), ONE_PASS_DEPTH)[0]},
            questions, base / "one_pass_540" / "ranking.jsonl")
        depth = np.array([min_complete_depth(gold[q], deep[q]["ranking"])
                          for q in sorted(questions)])
        n = len(questions)
        reached = [int(np.sum(depth <= k)) for k in range(1, ONE_PASS_DEPTH + 1)]
        curve = [c / n for c in reached]
        out[ds] = {}
        for k0 in K0_GRID:
            # The second pass ranks the documents outside C0, so its first K1
            # results for a smaller K1 are a prefix of the K1 = 40 list. One run
            # per K0 and seed therefore covers the four values of K1.
            runs = []
            for s in SEEDS:
                system = build_system(rt, seed=s, k0=k0, k1=max(K1_GRID))
                runs.append(run_questions(
                    system.retrieve, questions,
                    base / "budget" / f"k0_{k0}_seed{s}" / "candidates.jsonl"))
            for k1 in K1_GRID:
                ems = [score(ds, {q: {"c0": r["c0"], "c1": r["c1"][:k1]}
                                  for q, r in cands.items()}, k0, k1)[0]["em70"]
                       for cands in runs]
                em = float(np.mean(ems))
                # Compare question counts: the two rates can be equal, and a
                # mean of three floats need not equal the same rate as one float.
                complete = sum(round(e * n) for e in ems)
                reach = [k for k, c in enumerate(reached, start=1)
                         if c * len(runs) >= complete]
                out[ds][f"{k0},{k1}"] = {
                    "lsfr": em, "one_pass": curve[k0 + k1 - 1],
                    "one_pass_depth_to_match": reach[0] if reach else None}
        print(f"\n{DATASETS[ds].name}")
        for key, v in out[ds].items():
            d = v["one_pass_depth_to_match"]
            print(f"  (K0,K1)=({key:<6})  LSFR {pct(v['lsfr'])}  one pass {pct(v['one_pass'])}"
                  f"  depth to match {d if d else '>' + str(ONE_PASS_DEPTH)}")
        del rt
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("sentences", "pool", "budget"))
    ap.add_argument("--dataset", nargs="*", choices=sorted(DATASETS),
                    default=["hotpotqa", "2wiki", "musique"])
    ap.add_argument("--encoder", default="bge", choices=sorted(ENCODERS))
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    result = {"sentences": sentences, "pool": pool, "budget": budget}[a.kind](a)
    save(f"sensitivity_{a.kind}_{a.encoder}", result)


if __name__ == "__main__":
    main()
