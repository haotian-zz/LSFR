"""Paired bootstrap over gold-document components.

Development questions that share a gold document are not independent, so a
resample draws whole connected components of questions (``lsfr.data.splits``)
with replacement, never single questions. Every interval of the paper uses
10,000 resamples, seed 42 and the percentile method.

``Bootstrap`` holds the draws of one question list: the component draws, then
the seed draws, both from one ``numpy.random.default_rng(seed)``. Contrasts
computed on the same engine share their resamples.

  paired_contrast     mean(a) - mean(b) of two per-question arrays. A system
                      with several seeds enters as its per-question mean over
                      seeds (``seed_mean``). This is the interval of the
                      downstream tables and of the five-contrast family.
  two_layer_contrast  every resample also draws the three training seeds with
                      replacement; a rule without seeds is repeated for each
                      drawn seed. With ``SeedDraws`` this is the interval of
                      the six-contrast family (selector against MMR, calibrator
                      positives).
  net_counts          questions gained and lost on a binary metric.

``family_size=m`` adds the Bonferroni interval, read from the same resamples at
the percentiles ``100 * 0.05 / (2 m)`` and ``100 * (1 - 0.05 / (2 m))``.

A resample mean is computed from per-component sums, which is the mean over the
resampled questions up to the order of the floating-point additions.

Command line, for runs written by ``lsfr.run`` (several files on one side are
the seeds of one system):

    python -m lsfr.bootstrap --dataset hotpotqa --metric em70 \\
        --a outputs/hotpotqa/bge/dev/selector_seed*/per_question.jsonl \\
        --b outputs/hotpotqa/bge/dev/one_pass/per_question.jsonl
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from .config import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, DATASETS, SEEDS

ALPHA = 0.05
SEED_STREAM_OFFSET = 10_007
STATES = ("complete", "partial", "zero")
_CHUNK_CELLS = 4_000_000


def component_blocks(qids: list[str], components: dict[str, str]) -> list[np.ndarray]:
    """Positions in ``qids`` of each component, components in sorted order."""
    comps: dict[str, list[int]] = {}
    for i, q in enumerate(qids):
        comps.setdefault(components[q], []).append(i)
    return [np.array(comps[k], dtype=np.int64) for k in sorted(comps)]


def _nanmean(x: np.ndarray) -> float:
    v = x[~np.isnan(x)]
    return float(v.mean()) if len(v) else float("nan")


def bonferroni_percentiles(family_size: int, alpha: float = ALPHA) -> list[float]:
    per = alpha / family_size
    return [100.0 * per / 2.0, 100.0 * (1.0 - per / 2.0)]


def _intervals(diffs: np.ndarray, family_size: int | None) -> dict:
    """Percentile intervals of the resample differences that are defined."""
    good = diffs[~np.isnan(diffs)]
    nan = float("nan")
    lo, hi = np.percentile(good, [2.5, 97.5]) if len(good) else (nan, nan)
    out = {"ci95": [float(lo), float(hi)]}
    if family_size:
        blo, bhi = (np.percentile(good, bonferroni_percentiles(family_size))
                    if len(good) else (nan, nan))
        out["ci_bonferroni"] = [float(blo), float(bhi)]
        out["family_size"] = int(family_size)
    out["n_resamples_used"] = int(len(good))
    return out


class Bootstrap:
    """Component and seed draws shared by every contrast on one question list."""

    def __init__(self, qids: list[str], components: dict[str, str],
                 n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED,
                 n_seeds: int = len(SEEDS)):
        self.qids = list(qids)
        self.blocks = component_blocks(self.qids, components)
        self.n_resamples, self.seed, self.n_seeds = n_resamples, seed, n_seeds
        self.n_components = nb = len(self.blocks)
        self._block_of = np.empty(len(self.qids), dtype=np.int64)
        for j, block in enumerate(self.blocks):
            self._block_of[block] = j
        rng = np.random.default_rng(seed)
        self.comp_draws = rng.integers(0, nb, size=(n_resamples, nb))
        self.seed_draws = rng.integers(0, n_seeds, size=(n_resamples, n_seeds))

    def resample(self, r: int) -> np.ndarray:
        """Question positions of resample ``r``, one block per drawn component."""
        return np.concatenate([self.blocks[j] for j in self.comp_draws[r]])

    def resampled_means(self, values: np.ndarray) -> np.ndarray:
        """Mean of ``values`` over every resample; NaN entries are left out.

        ``values`` is ``[n_questions]`` or ``[n_rows, n_questions]``; the result
        is ``[n_resamples]`` or ``[n_rows, n_resamples]``. A resample without a
        defined value has mean NaN.
        """
        v = np.asarray(values, dtype=np.float64)
        rows = np.atleast_2d(v)
        if rows.shape[1] != len(self.qids):
            raise ValueError(f"{rows.shape[1]} values for {len(self.qids)} questions")
        ok = ~np.isnan(rows)
        nb = self.n_components
        sums = np.stack([np.bincount(self._block_of, weights=np.where(m, x, 0.0),
                                     minlength=nb) for x, m in zip(rows, ok)])
        counts = np.stack([np.bincount(self._block_of, weights=m.astype(np.float64),
                                       minlength=nb) for m in ok])
        out = np.empty((len(rows), self.n_resamples), dtype=np.float64)
        step = max(1, _CHUNK_CELLS // max(1, nb * len(rows)))
        for a in range(0, self.n_resamples, step):
            draws = self.comp_draws[a:a + step]
            total = sums[:, draws].sum(axis=2)
            n = counts[:, draws].sum(axis=2)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[:, a:a + step] = np.where(n > 0, total / n, np.nan)
        return out if v.ndim == 2 else out[0]

    def contrast(self, a: np.ndarray, b: np.ndarray,
                 family_size: int | None = None) -> dict:
        """mean(a) - mean(b) with its interval; arrays are aligned with ``qids``."""
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        if not len(a) == len(b) == len(self.qids):
            raise ValueError("the arrays must be aligned with the question list")
        diffs = self.resampled_means(a) - self.resampled_means(b)
        return {"kind": "component_paired", "point": _nanmean(a) - _nanmean(b),
                **_intervals(diffs, family_size),
                "n_questions": len(self.qids), "n_components": self.n_components,
                "n_resamples": self.n_resamples, "seed": self.seed}


class SeedDraws:
    """Seed draws from a generator of their own, ``default_rng(seed + 10_007)``.

    ``independent`` is drawn first, then ``paired``. The six-contrast family of
    the paper takes its seed layer from here; the component draws still come
    from the engine.
    """

    def __init__(self, engine: Bootstrap, seed: int | None = None):
        n = engine.n_seeds
        rng = np.random.default_rng(
            (engine.seed if seed is None else seed) + SEED_STREAM_OFFSET)
        self.independent = rng.integers(0, n, size=(engine.n_resamples, n))
        self.paired = rng.integers(0, n, size=(engine.n_resamples, n))


def seed_mean(per_seed) -> np.ndarray:
    """Per-question mean over the seeds of one system; NaN where no seed has a value."""
    arr = np.atleast_2d(np.asarray(per_seed, dtype=np.float64))
    ok = ~np.isnan(arr)
    n = ok.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.where(ok, arr, 0.0).sum(axis=0) / n, np.nan)


def paired_contrast(qids: list[str], components: dict[str, str], a, b, *,
                    family_size: int | None = None,
                    n_resamples: int = BOOTSTRAP_RESAMPLES,
                    seed: int = BOOTSTRAP_SEED) -> dict:
    """Component bootstrap of mean(a) - mean(b) on the questions both define.

    Questions where either value is NaN are dropped before the components are
    drawn, so a contrast restricted to one first-pass state resamples the
    components of that state only.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    mask = ~(np.isnan(a) | np.isnan(b))
    sub = [q for q, keep in zip(qids, mask) if keep]
    if not sub:
        return {"kind": "component_paired", "n_questions": 0}
    engine = Bootstrap(sub, components, n_resamples, seed)
    return engine.contrast(a[mask], b[mask], family_size)


def _stack(values, n_seeds: int) -> tuple[np.ndarray, bool]:
    """``[n_seeds, n_questions]``; a rule without seeds is repeated per seed."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        return np.stack([arr for _ in range(n_seeds)]), False
    if arr.shape[0] != n_seeds:
        raise ValueError(f"{arr.shape[0]} seed rows, expected {n_seeds}")
    return arr, True


def two_layer_contrast(engine: Bootstrap, a, b, *, draws: SeedDraws | None = None,
                       independent_seeds: bool = False,
                       family_size: int | None = None) -> dict:
    """Seed-and-component bootstrap of mean(a) - mean(b).

    ``a`` and ``b`` are ``[n_seeds, n_questions]`` for a trained system, rows in
    seed order, or ``[n_questions]`` for a rule without seeds. Resample ``r``
    draws components and ``n_seeds`` seeds with replacement and averages the
    resample means of the drawn seeds. Both sides use the same drawn seeds
    unless ``independent_seeds`` is set, which is for two trained systems whose
    seed numbers do not name the same training run. The seed draws are the
    engine's own unless ``draws`` is given.
    """
    A, a_seeded = _stack(a, engine.n_seeds)
    B, b_seeded = _stack(b, engine.n_seeds)
    if independent_seeds and draws is None:
        raise ValueError("independent seeds need a SeedDraws object")
    paired = engine.seed_draws if draws is None else draws.paired
    pick_a = paired
    pick_b = draws.independent if independent_seeds else paired
    per_seed = [_nanmean(A[i]) - _nanmean(B[i]) for i in range(engine.n_seeds)]
    if independent_seeds:
        point = float(np.mean([_nanmean(x) for x in A])
                      - np.mean([_nanmean(x) for x in B]))
    else:
        point = float(np.mean(per_seed))
    cols = np.arange(engine.n_resamples)[:, None]
    va = engine.resampled_means(A)[pick_a, cols].mean(axis=1)
    vb = engine.resampled_means(B)[pick_b, cols].mean(axis=1)
    out = {"kind": "two_layer_seed_component", "point": point,
           **_intervals(va - vb, family_size),
           "seed_layer": ("independent" if independent_seeds else
                          "paired" if (a_seeded and b_seeded) else
                          "one_side_seeded" if (a_seeded or b_seeded) else "none"),
           "n_questions": int(A.shape[1]), "n_components": engine.n_components,
           "n_resamples": engine.n_resamples, "seed": engine.seed}
    if not independent_seeds and (a_seeded or b_seeded):
        out["per_seed"] = [float(v) for v in per_seed]
        out["seed_std"] = float(np.std(per_seed, ddof=1))
    return out


def net_counts(a, b) -> dict:
    """Questions gained and lost by ``a`` over ``b`` on a binary metric."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ok = ~(np.isnan(a) | np.isnan(b))
    gain = int(((a > b) & ok).sum())
    loss = int(((a < b) & ok).sum())
    return {"n_gained": gain, "n_lost": loss, "net": gain - loss}


# ---- per-question files -------------------------------------------------------
def read_per_question(path) -> dict[str, dict]:
    from .utils import read_jsonl

    return {r["qid"]: r for r in read_jsonl(path)}


def metric_arrays(runs: list[dict[str, dict]], qids: list[str], metric: str,
                  state: str | None = None,
                  state_of: dict[str, str] | None = None) -> np.ndarray:
    """``[n_runs, n_questions]`` values of ``metric``; undefined entries are NaN.

    With ``state``, questions whose first-pass state (``state_of``) differs are
    set to NaN.
    """
    arr = np.full((len(runs), len(qids)), np.nan)
    for i, run in enumerate(runs):
        for j, q in enumerate(qids):
            v = run[q].get(metric)
            if v is not None and (state is None or state_of[q] == state):
                arr[i, j] = float(v)
    return arr


def contrast_files(dataset: str, a_paths: list, b_paths: list, metric: str, *,
                   state: str | None = None, family_size: int | None = None,
                   two_layer: bool = False, separate_seed_stream: bool = False,
                   n_resamples: int = BOOTSTRAP_RESAMPLES,
                   seed: int = BOOTSTRAP_SEED) -> dict:
    """Contrast two systems from their ``per_question.jsonl`` files."""
    from .data.prepare import load_components

    runs_a = [read_per_question(p) for p in a_paths]
    runs_b = [read_per_question(p) for p in b_paths]
    covered = {frozenset(r) for r in runs_a + runs_b}
    if len(covered) != 1:
        raise ValueError("the runs do not cover the same questions")
    qids = sorted(runs_a[0])
    components = load_components(dataset)
    state_of = {q: runs_b[0][q].get("state") for q in qids} if state else None
    A = metric_arrays(runs_a, qids, metric, state, state_of)
    B = metric_arrays(runs_b, qids, metric, state, state_of)
    if two_layer:
        n_seeds = max(len(A), len(B)) if max(len(A), len(B)) > 1 else len(SEEDS)
        engine = Bootstrap(qids, components, n_resamples, seed, n_seeds)
        out = two_layer_contrast(
            engine, A if len(A) > 1 else A[0], B if len(B) > 1 else B[0],
            draws=SeedDraws(engine) if separate_seed_stream else None,
            family_size=family_size)
    else:
        out = paired_contrast(qids, components, seed_mean(A), seed_mean(B),
                              family_size=family_size, n_resamples=n_resamples,
                              seed=seed)
        out["net"] = net_counts(seed_mean(A), seed_mean(B))
    out.update({"dataset": dataset, "metric": metric, "state": state,
                "n_runs_a": len(runs_a), "n_runs_b": len(runs_b)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m lsfr.bootstrap",
        description="Paired component bootstrap of system A minus system B.")
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--a", nargs="+", required=True,
                    help="per_question.jsonl of system A, one file per seed")
    ap.add_argument("--b", nargs="+", required=True,
                    help="per_question.jsonl of system B, one file per seed")
    ap.add_argument("--metric", default="em70")
    ap.add_argument("--state", choices=STATES,
                    help="only questions in this first-pass state (taken from B)")
    ap.add_argument("--family-size", type=int,
                    help="also report the Bonferroni interval for this many contrasts")
    ap.add_argument("--two-layer", action="store_true",
                    help="resample the training seeds as well as the components")
    ap.add_argument("--separate-seed-stream", action="store_true",
                    help="with --two-layer: seed draws of the six-contrast family")
    ap.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    ap.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    ap.add_argument("--out", help="also write the result to this JSON file")
    a = ap.parse_args(argv)
    rec = contrast_files(a.dataset, a.a, a.b, a.metric, state=a.state,
                         family_size=a.family_size, two_layer=a.two_layer,
                         separate_seed_stream=a.separate_seed_stream,
                         n_resamples=a.resamples, seed=a.seed)
    print(json.dumps(rec, indent=2), flush=True)
    if a.out:
        from .utils import write_json

        write_json(a.out, rec)
    return rec


if __name__ == "__main__":
    main()
