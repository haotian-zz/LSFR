"""Command line entry point: ``python -m lsfr.train <stage>``.

  first-pass  retrieve C0 for the train and validation questions
  labels      probe labels for the sentences of the top C0 documents
  teacher     train the BERT-base teacher and cache its logits
  selector    distil the TinyBERT selector from the teacher
  calibrator  train the query calibrator on top of the selector
  all         the five stages in this order

A stage whose output exists is skipped, and an interrupted stage continues
from its last finished shard or epoch. The dataset must be prepared and
indexed first (``python -m lsfr prepare`` and ``python -m lsfr index``).

The weights land in ``outputs/train/<encoder>/<dataset>/seed<S>/``. To evaluate
them, point ``LSFR_CHECKPOINTS`` at ``outputs/train`` and run
``python -m lsfr retrieve``.
"""

from __future__ import annotations

import argparse

from ..config import DATASETS, ENCODERS, K0, K1, K_DOC
from ..pipeline import Retriever
from . import calibrator, selector
from .first_pass import build_first_pass, load_first_pass, output_dir
from .labels import build_labels, first_pass_states

STAGES = ("first-pass", "labels", "teacher", "selector", "calibrator")


def run(stage: str, dataset: str, encoder: str = "bge", seed: int = 42, *,
        recipe: str = "natural", device: str | None = None,
        selector_epochs: int = selector.EPOCHS,
        calibrator_epochs: int = calibrator.EPOCHS,
        k0: int = K0, k1: int = K1, k_doc: int = K_DOC) -> None:
    """Run one stage, or all of them with ``stage="all"``.

    The epoch and budget arguments default to the values of the paper; they
    exist so that the chain can be exercised on a corpus of a few documents.
    """
    wanted = STAGES if stage == "all" else (stage,)
    retriever = Retriever(dataset, encoder, device)
    if "first-pass" in wanted:
        build_first_pass(retriever, k0)
    if wanted == ("first-pass",):
        return
    first_pass = load_first_pass(dataset, encoder)
    states = first_pass_states(dataset, first_pass)
    if "labels" in wanted:
        build_labels(retriever, first_pass, states, k_doc=k_doc, k1=k1)
    if "teacher" in wanted:
        selector.train_teacher(retriever, first_pass, states, seed,
                               epochs=selector_epochs, k_doc=k_doc, k1=k1)
    if "selector" in wanted:
        selector.train_selector(retriever, first_pass, states, seed,
                                epochs=selector_epochs, k_doc=k_doc, k1=k1)
    if "calibrator" in wanted:
        calibrator.train_calibrator(retriever, first_pass, states, seed, recipe=recipe,
                                    epochs=calibrator_epochs, k_doc=k_doc, k1=k1)
    if {"selector", "calibrator"} & set(wanted):
        print(f"[train] weights in {output_dir(encoder, dataset, seed)}", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m lsfr.train", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES + ("all",))
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--encoder", default="bge", choices=sorted(ENCODERS))
    ap.add_argument("--seed", type=int, default=42,
                    help="selector and calibrator of a seed are trained as a pair")
    ap.add_argument("--recipe", default="natural", choices=calibrator.RECIPES,
                    help="calibrator recipe; the released MPNet calibrators and the "
                         "\"With C0', EM@12\" ablation use 'counterfactual'")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    a = ap.parse_args(argv)
    run(a.stage, a.dataset, a.encoder, a.seed, recipe=a.recipe, device=a.device)


if __name__ == "__main__":
    main()
