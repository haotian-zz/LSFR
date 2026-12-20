"""Helpers shared by the experiment scripts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from lsfr.config import DATASETS, ENCODERS, OUT_DIR, SEEDS
from lsfr.utils import write_json

METRICS = ("em70", "pr20_partial", "pr20_zero")


def parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--dataset", nargs="*", choices=sorted(DATASETS),
                    default=["hotpotqa", "2wiki", "musique"])
    ap.add_argument("--encoder", default="bge", choices=sorted(ENCODERS))
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N questions (for a quick check)")
    return ap


def seed_mean(runs: list[dict], keys=METRICS) -> dict:
    """Mean over seeds of each metric; a metric undefined in every run stays None."""
    out = {}
    for k in keys:
        vals = [r[k] for r in runs if r.get(k) is not None]
        out[k] = float(np.mean(vals)) if vals else None
    return out


def pct(x) -> str:
    return "    -" if x is None else f"{100 * x:5.2f}"


def print_table(title: str, columns: list[str], rows: list[tuple[str, list]]) -> None:
    width = max(len(name) for name, _ in rows) + 2
    print(f"\n{title}")
    print(" " * width + "".join(f"{c:>14}" for c in columns))
    for name, values in rows:
        print(f"{name:<{width}}" + "".join(f"{pct(v):>14}" for v in values))


def save(name: str, obj) -> Path:
    path = OUT_DIR / "experiments" / f"{name}.json"
    write_json(path, obj)
    print(f"\nwrote {path}")
    return path


__all__ = ["DATASETS", "SEEDS", "METRICS", "parser", "seed_mean", "pct",
           "print_table", "save"]
