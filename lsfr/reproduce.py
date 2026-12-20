"""Run the released seeds and set the result next to the reported numbers."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .config import DATASETS, ENCODERS, SEEDS
from .pipeline import Retriever
from .run import run_lsfr, run_one_pass
from .utils import read_json

RESULTS = Path(__file__).resolve().parents[1] / "results"
COLUMNS = ("em70", "pr20_partial", "pr20_zero")
LABEL = {"bge": "BGE", "mpnet": "MPNet"}


def reported(encoder: str, dataset: str) -> dict:
    """Reported values for one encoder and dataset, from ``results/``.

    Returns ``{"one_pass": {...}, "lsfr": {...}, 13: {...}, 42: {...}, 87: {...}}``
    with the keys of ``COLUMNS`` where a value is stored.
    """
    tag = LABEL[encoder]
    out: dict = {"one_pass": {}, "lsfr": {}, **{s: {} for s in SEEDS}}
    table1 = RESULTS / "table1_main.csv"
    if table1.exists():
        with table1.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["dataset"] != dataset:
                    continue
                if row["system"] == f"Top-70 ({tag})":
                    out["one_pass"]["em70"] = float(row["em70"])
                elif row["system"] == f"LSFR ({tag})":
                    out["lsfr"]["em70"] = float(row["em70"])
                    for s in SEEDS:
                        out[s]["em70"] = float(row[f"em70_seed{s}"])
    table3 = RESULTS / "table3_states.json"
    if table3.exists():
        for rec in read_json(table3)["records"]:
            if rec["dataset"] != dataset or rec["backbone"] != tag:
                continue
            key = "lsfr" if rec["system"].startswith("LSFR") else "one_pass"
            for col in ("pr20_partial", "pr20_zero"):
                if col in rec:
                    out[key][col] = rec[col]
                for s in SEEDS:
                    if key == "lsfr" and str(s) in rec.get(f"{col}_by_seed", {}):
                        out[s][col] = rec[f"{col}_by_seed"][str(s)]
    return out


def _row(name: str, got: dict, ref: dict) -> tuple[str, float]:
    cells, worst = [], 0.0
    for col in COLUMNS:
        g, r = got.get(col), ref.get(col)
        cell = "     -" if g is None else f"{100 * g:6.2f}"
        if g is not None and r is not None:
            cell += f" ({100 * r:6.2f})"
            worst = max(worst, abs(g - r))
        else:
            cell += " " * 9
        cells.append(cell)
    return f"  {name:<18}" + "  ".join(cells), worst


def reproduce(datasets=None, encoder: str = "bge", device: str | None = None,
              limit: int | None = None) -> dict:
    """LSFR (three seeds) and the one-pass control on the development sets.

    Prints each value with the reported one in parentheses and returns the runs
    together with the largest absolute difference per dataset. With ``limit``
    the comparison is skipped, since the reported values cover every question.
    """
    assert encoder in ENCODERS
    out = {}
    for ds in datasets or ("hotpotqa", "2wiki", "musique"):
        ref = reported(encoder, ds) if not limit else {}
        retriever = Retriever(ds, encoder, device)
        base = run_one_pass(ds, encoder, retriever=retriever, limit=limit)
        runs = [run_lsfr(ds, encoder, s, retriever=retriever, limit=limit)
                for s in SEEDS]
        mean = {}
        for col in COLUMNS:
            vals = [r[col] for r in runs if r[col] is not None]
            mean[col] = float(np.mean(vals)) if vals else None
        print(f"\n{DATASETS[ds].name} ({encoder}), {base['n']} development questions; "
              "reported values in parentheses")
        print(f"  {'':<18}{'EM@70':>15}  {'PR@20 partial':>15}  {'PR@20 zero':>15}")
        worst = 0.0
        for name, got, key in ([("one pass, top 70", base, "one_pass")]
                               + [(f"LSFR seed {r['seed']}", r, r["seed"]) for r in runs]
                               + [("LSFR mean", mean, "lsfr")]):
            line, diff = _row(name, got, ref.get(key, {}))
            worst = max(worst, diff)
            print(line)
        if ref:
            print(f"  largest difference from the reported values: {100 * worst:.2f} points")
        out[ds] = {"one_pass": base, "lsfr_seeds": runs, "lsfr_mean": mean,
                   "max_abs_difference": worst if ref else None}
        del retriever
    return out
