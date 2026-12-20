"""Selector transfer between datasets and between encoders.

Between datasets: weights trained on one dataset are applied to the first pass
and sentence pool of another, with and without the source calibrator.

    python -m experiments.transfer datasets --encoder bge

Between encoders: a selector trained with one encoder is applied to the other
encoder's first pass, without calibration (a calibrator is tied to the vector
space it was trained in).

    python -m experiments.transfer encoders
"""

from __future__ import annotations

import argparse

from lsfr.config import DATASETS, ENCODERS, SEEDS
from lsfr.pipeline import Retriever
from lsfr.run import run_lsfr

from .common import pct, save, seed_mean


NAMES = ("hotpotqa", "2wiki", "musique")


def between_datasets(encoder: str, device, limit, targets=NAMES) -> dict:
    out = {}
    names = list(NAMES)
    for target in targets:
        rt = Retriever(target, encoder, device)
        for source in names:
            for calibrated in (False, True):
                moved = {} if source == target else {
                    "selector_from": (encoder, source),
                    "calibrator_from": (encoder, source)}
                runs = [run_lsfr(target, encoder, s, retriever=rt, limit=limit,
                                 calibrated=calibrated, **moved) for s in SEEDS]
                key = f"{source}->{target}{' +cal' if calibrated else ''}"
                out[key] = seed_mean(runs)
        del rt
    for calibrated in (False, True):
        print("\nEM@70, selector" + (" and calibrator" if calibrated else ", no calibrator"))
        print(f"{'trained on':<18}" + "".join(f"{DATASETS[t].name:>18}" for t in targets))
        for source in names:
            cells = [out[f"{source}->{t}{' +cal' if calibrated else ''}"]["em70"]
                     for t in targets]
            print(f"{DATASETS[source].name:<18}" + "".join(f"{pct(c):>18}" for c in cells))
    return out


def between_encoders(device, limit, datasets=NAMES) -> dict:
    out = {}
    for target in sorted(ENCODERS):
        source = "mpnet" if target == "bge" else "bge"
        for ds in datasets:
            rt = Retriever(ds, target, device)
            kw = dict(retriever=rt, limit=limit, calibrated=False)
            native = [run_lsfr(ds, target, s, **kw) for s in SEEDS]
            moved = [run_lsfr(ds, target, s, selector_from=(source, ds), **kw)
                     for s in SEEDS]
            mmr = run_lsfr(ds, target, 42, rule="mmr", **kw)
            out[f"{ds}/{target}"] = {"native": seed_mean(native),
                                     "transferred": seed_mean(moved), "mmr": mmr}
            print(f"{DATASETS[ds].name:<16} first pass {target:<6} "
                  f"MMR {pct(mmr['em70'])}  native {pct(out[f'{ds}/{target}']['native']['em70'])}  "
                  f"from {source} {pct(out[f'{ds}/{target}']['transferred']['em70'])}")
            del rt
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("datasets", "encoders"))
    ap.add_argument("--dataset", nargs="*", choices=NAMES, default=list(NAMES),
                    help="datasets to evaluate on (weights of all three are needed "
                         "for the transfer between datasets)")
    ap.add_argument("--encoder", default="bge", choices=sorted(ENCODERS))
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    if a.kind == "datasets":
        save(f"transfer_datasets_{a.encoder}",
             between_datasets(a.encoder, a.device, a.limit, a.dataset))
    else:
        save("transfer_encoders", between_encoders(a.device, a.limit, a.dataset))


if __name__ == "__main__":
    main()
