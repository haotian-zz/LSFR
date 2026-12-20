"""End-to-end smoke run on a synthetic corpus. A CPU is enough.

Builds the toy dataset, embeds it with the real frozen encoder and runs every
stage of the pipeline: one-pass retrieval, each training-free feedback rule,
and the selector path with a pretrained TinyBERT whose scoring head is freshly
initialised (so no released weights are needed) followed by an identity
calibrator. The numbers mean nothing; the run checks that the pieces fit
together on this machine. It downloads two small models from the Hugging Face
hub (about 0.5 GB).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

K0, K1 = 2, 4      # the toy corpus is too small for 50 + 20


def main() -> None:
    import torch

    import lsfr.config as config
    from lsfr import metrics
    from lsfr.calibrator import Calibrator
    from lsfr.data import prepare, sources, toy
    from lsfr.data.corpus import Corpus
    from lsfr.encoders import Encoder
    from lsfr.index import build_index
    from lsfr.pipeline import LSFR, Retriever, one_pass
    from lsfr.selector import SentenceScorer, load_tokenizer

    work = Path(tempfile.mkdtemp(prefix="lsfr_smoke_"))
    config.DATA_DIR = sources.DATA_DIR = work / "data"
    config.OUT_DIR = work / "outputs"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[smoke] working in {work} on {device}")

    root = toy.build()
    corpus = Corpus(root / "corpus")
    print(f"[smoke] corpus: {corpus.n_docs} documents, {corpus.n_sentences} sentences")
    build_index(toy.NAME, Encoder("bge", device).load(), corpus)

    rt = Retriever(toy.NAME, "bge", device)
    gold = prepare.load_gold(toy.NAME)
    questions = prepare.load_questions(toy.NAME, "dev")

    def report(name, fn):
        cands = {q: fn(text) for q, text in questions.items()}
        agg, _ = metrics.evaluate(cands, gold, K0, K1)
        print(f"[smoke] {name:<28} complete at {K0}: {agg['em50']:.2f}   "
              f"at {K0 + K1}: {agg['em70']:.2f}")
        return cands

    report("one pass", lambda q: one_pass(rt, q, K0, K1))
    for rule in ("lead", "cosine", "mmr"):
        system = LSFR(rt, rule=rule, k_doc=K0, k0=K0, k1=K1)
        report(f"feedback rule: {rule}", system.retrieve)

    torch.manual_seed(0)
    selector = SentenceScorer("selector").to(device).eval()
    selector.init_head()
    system = LSFR(rt, selector=selector, selector_tokenizer=load_tokenizer("selector"),
                  calibrator=Calibrator().to(device).eval(), k_doc=K0, k0=K0, k1=K1)
    cands = report("selector + calibrator", system.retrieve)
    first = cands[sorted(cands)[0]]
    assert len(first["feedback_rows"]) == 3 and first["feedback_tokens"] <= 384
    print("[smoke] feedback for the first question:")
    for r in first["feedback_rows"]:
        print("         -", corpus.sentence(r))
    print("[smoke] OK")


if __name__ == "__main__":
    main()
