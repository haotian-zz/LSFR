"""Ablation of the feedback rule and of calibration (same first pass).

Every row shares C0, the sentence pool, the packing and the second-pass
budget; only the way the three feedback sentences are chosen changes, and the
last row adds the calibrator:

    python -m experiments.ablation --encoder bge

The EfficientRAG-constructor row of the paper needs the trained EfficientRAG
labeler and filter, which this package does not include; its values are stored
in ``results/table2_ablation.json``.
"""

from __future__ import annotations

from lsfr.pipeline import Retriever
from lsfr.run import run_lsfr, run_one_pass

from .common import DATASETS, SEEDS, parser, print_table, save, seed_mean

FIXED_RULES = (("Lead sentences", "lead"), ("MMR", "mmr"),
               ("Cross-encoder", "cross_encoder"))


def main(argv=None):
    a = parser(__doc__).parse_args(argv)
    out = {}
    for ds in a.dataset:
        rt = Retriever(ds, a.encoder, a.device)
        kw = dict(retriever=rt, limit=a.limit)
        rows = {"Top-70": run_one_pass(ds, a.encoder, **kw)}
        for name, rule in FIXED_RULES:
            # a fixed rule has no weights; the seed only names the output folder
            rows[name] = run_lsfr(ds, a.encoder, 42, rule=rule, calibrated=False, **kw)
        sel = [run_lsfr(ds, a.encoder, s, calibrated=False, **kw) for s in SEEDS]
        full = [run_lsfr(ds, a.encoder, s, **kw) for s in SEEDS]
        rows["Selector"] = {**seed_mean(sel), "seeds": sel}
        rows["Full LSFR"] = {**seed_mean(full), "seeds": full}
        out[ds] = rows
        print_table(f"{DATASETS[ds].name}, {a.encoder}", ["EM@70", "PR@20 part"],
                    [(k, [v["em70"], v["pr20_partial"]]) for k, v in rows.items()])
        del rt
    save(f"ablation_{a.encoder}", out)


if __name__ == "__main__":
    main()
