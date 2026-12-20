"""Command line entry point: ``python -m lsfr <command>``.

  prepare    download a dataset, build its corpus, gold documents and splits
  index      embed the corpus sentences with a frozen encoder
  weights    download or verify the released selector and calibrator weights
  retrieve   run LSFR (or an ablation of it) on a split and score it
  one-pass   run the one-pass control with the same document budget
  reproduce  run the three released seeds and compare with the paper
"""

from __future__ import annotations

import argparse
import json

from .config import DATASETS, ENCODERS


def _common(p, encoder: bool = True):
    p.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    if encoder:
        p.add_argument("--encoder", default="bge", choices=sorted(ENCODERS))
    p.add_argument("--device", default=None, help="cuda or cpu (default: auto)")


def cmd_prepare(a):
    from .data.prepare import prepare

    prepare(a.dataset, download=not a.no_download, check=not a.no_check)


def cmd_index(a):
    from .config import dataset_dir
    from .data.corpus import Corpus
    from .encoders import Encoder
    from .index import build_index
    from .utils import default_device

    enc = Encoder(a.encoder, a.device or default_device()).load()
    man = build_index(a.dataset, enc, Corpus(dataset_dir(a.dataset) / "corpus"))
    print(f"[index] {a.dataset}/{a.encoder}: {man['n_sentences']} sentences")


def cmd_weights(a):
    from . import checkpoints

    from .config import WEIGHTS_URL

    sel = dict(encoders=a.encoder or None, datasets=a.dataset or None)
    url = a.url or WEIGHTS_URL
    if a.check:
        pass
    elif url.startswith("http"):
        checkpoints.download(url, **sel)       # files already intact are skipped
    elif checkpoints.verify(**sel):
        print("[weights] no download address is set; pass --url or LSFR_WEIGHTS_URL")
    problems = checkpoints.verify(**sel)
    for p in problems:
        print("[weights]", p)
    if problems:
        raise SystemExit(1)
    print("[weights] all files present and intact")


def cmd_retrieve(a):
    from .run import run_lsfr

    agg = run_lsfr(a.dataset, a.encoder, a.seed, split=a.split, rule=a.rule,
                   calibrated=not a.no_calibrator, limit=a.limit, device=a.device,
                   n_feedback=a.sentences, k_doc=a.pool_docs,
                   calibrator_recipe=a.calibrator)
    print(json.dumps(agg, indent=2))


def cmd_one_pass(a):
    from .run import run_one_pass

    print(json.dumps(run_one_pass(a.dataset, a.encoder, split=a.split,
                                  limit=a.limit, device=a.device), indent=2))


def cmd_reproduce(a):
    from .reproduce import reproduce

    reproduce(a.dataset, a.encoder, device=a.device, limit=a.limit)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lsfr", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="download and build a dataset")
    _common(p, encoder=False)
    p.add_argument("--no-download", action="store_true",
                   help="use files already placed in data/raw/<dataset>/")
    p.add_argument("--no-check", action="store_true",
                   help="skip the comparison with the paper's corpus digests")
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("index", help="embed the corpus sentences")
    _common(p)
    p.set_defaults(fn=cmd_index)

    p = sub.add_parser("weights", help="download or verify released weights")
    p.add_argument("--url", help="base URL of the weight files (default: the "
                                 "address in the README)")
    p.add_argument("--check", action="store_true",
                   help="only verify the files on disk, download nothing")
    p.add_argument("--encoder", nargs="*", choices=sorted(ENCODERS))
    p.add_argument("--dataset", nargs="*", choices=sorted(DATASETS))
    p.set_defaults(fn=cmd_weights)

    p = sub.add_parser("retrieve", help="run LSFR on a split")
    _common(p)
    p.add_argument("--seed", type=int, default=42,
                   help="seed of the weights (released: 13, 42, 87)")
    p.add_argument("--split", default="dev", choices=("validation", "dev"))
    p.add_argument("--rule", default="selector",
                   choices=("selector", "cosine", "mmr", "lead", "cross_encoder"))
    p.add_argument("--no-calibrator", action="store_true")
    p.add_argument("--calibrator", choices=("natural", "counterfactual"),
                   help="which released calibrator (default: the one of the main "
                        "results; 'counterfactual' is the BGE calibrator behind "
                        "the downstream tables)")
    p.add_argument("--sentences", type=int, default=3, help="feedback sentences L")
    p.add_argument("--pool-docs", type=int, default=16, help="pool documents K_doc")
    p.add_argument("--limit", type=int, help="only the first N questions")
    p.set_defaults(fn=cmd_retrieve)

    p = sub.add_parser("one-pass", help="one-pass control with 70 documents")
    _common(p)
    p.add_argument("--split", default="dev", choices=("validation", "dev"))
    p.add_argument("--limit", type=int)
    p.set_defaults(fn=cmd_one_pass)

    p = sub.add_parser("reproduce", help="three seeds, compared with the paper")
    p.add_argument("--dataset", nargs="*", choices=sorted(DATASETS),
                   default=sorted(DATASETS))
    p.add_argument("--encoder", default="bge", choices=sorted(ENCODERS))
    p.add_argument("--device", default=None)
    p.add_argument("--limit", type=int)
    p.set_defaults(fn=cmd_reproduce)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
