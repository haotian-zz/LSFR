"""Main results: LSFR against one-pass retrieval at 70 documents.

Covers the LSFR and Top-70 rows of the main table and the recovery by initial
evidence state, for one encoder:

    python -m experiments.main_results --encoder bge
    python -m experiments.main_results --encoder mpnet
"""

from __future__ import annotations

from lsfr.pipeline import Retriever
from lsfr.run import run_lsfr, run_one_pass

from .common import DATASETS, SEEDS, parser, print_table, save, seed_mean


def main(argv=None):
    a = parser(__doc__).parse_args(argv)
    out = {}
    for ds in a.dataset:
        rt = Retriever(ds, a.encoder, a.device)
        base = run_one_pass(ds, a.encoder, retriever=rt, limit=a.limit)
        runs = [run_lsfr(ds, a.encoder, s, retriever=rt, limit=a.limit) for s in SEEDS]
        mean = seed_mean(runs)
        out[ds] = {"one_pass": base, "lsfr_seeds": runs, "lsfr": mean}
        print_table(
            f"{DATASETS[ds].name}, {a.encoder}: {base['n']} development questions "
            f"({base['n_complete']} complete, {base['n_partial']} partial, "
            f"{base['n_zero']} zero after the first pass)",
            ["EM@70", "PR@20 part", "PR@20 zero"],
            [("Top-70", [base[k] for k in ("em70", "pr20_partial", "pr20_zero")])]
            + [(f"LSFR seed {r['seed']}", [r[k] for k in ("em70", "pr20_partial",
                                                           "pr20_zero")]) for r in runs]
            + [("LSFR (mean)", [mean[k] for k in ("em70", "pr20_partial", "pr20_zero")])])
        del rt
    save(f"main_results_{a.encoder}", out)


if __name__ == "__main__":
    main()
