"""Run a retrieval system over a question split and score it."""

from __future__ import annotations

import time
from pathlib import Path

from . import checkpoints, config, metrics, rules
from .calibrator import load_calibrator
from .config import K0, K1, K_DOC, L_FEEDBACK
from .data import prepare as data
from .pipeline import LSFR, Retriever, one_pass
from .selector import load_selector
from .utils import read_jsonl, write_json, write_jsonl


def build_system(retriever: Retriever, *, seed: int | None = None,
                 rule: str = "selector", calibrated: bool = True,
                 n_feedback: int = L_FEEDBACK, k_doc: int = K_DOC,
                 k0: int = K0, k1: int = K1,
                 selector_from: tuple[str, str] | None = None,
                 calibrator_from: tuple[str, str] | None = None,
                 calibrator_recipe: str | None = None) -> LSFR:
    """Assemble LSFR from released weights.

    ``selector_from`` and ``calibrator_from`` are ``(encoder, dataset)`` pairs
    naming whose weights to load; they default to the retriever's own and exist
    for the transfer experiments. ``calibrator_recipe`` picks between the two
    released BGE calibrators (see ``lsfr.checkpoints.calibrator_path``).
    """
    enc, ds = retriever.encoder.key, retriever.dataset
    selector = tokenizer = calibrator = cross = None
    if rule == "selector":
        s_enc, s_ds = selector_from or (enc, ds)
        tokenizer, selector = load_selector(
            checkpoints.selector_path(s_enc, s_ds, seed), retriever.device)
    if rule == "cross_encoder":
        cross = rules.CrossEncoder(retriever.device).load()
    if calibrated:
        c_enc, c_ds = calibrator_from or (enc, ds)
        calibrator = load_calibrator(
            checkpoints.calibrator_path(c_enc, c_ds, seed, calibrator_recipe),
            retriever.device)
    return LSFR(retriever, selector=selector, selector_tokenizer=tokenizer,
                calibrator=calibrator, cross_encoder=cross, rule=rule,
                n_feedback=n_feedback, k_doc=k_doc, k0=k0, k1=k1)


def run_questions(fn, questions: dict[str, str], out: Path | None = None,
                  log_every: int = 500) -> dict[str, dict]:
    """Apply ``fn(question) -> {"c0", "c1", ...}`` to every question.

    Results are appended to ``out`` as they are produced, so an interrupted run
    resumes where it stopped.
    """
    done: dict[str, dict] = {}
    if out is not None and Path(out).exists():
        done = {r["qid"]: r for r in read_jsonl(out)}
    todo = [q for q in sorted(questions) if q not in done]
    t0 = time.time()
    handle = None
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        handle = open(out, "a", encoding="utf-8")
    try:
        import json

        for i, qid in enumerate(todo):
            rec = {"qid": qid, **fn(questions[qid])}
            done[qid] = rec
            if handle is not None:
                handle.write(json.dumps(rec) + "\n")
            if log_every and (i + 1) % log_every == 0:
                rate = (i + 1) / (time.time() - t0)
                print(f"  {i + 1}/{len(todo)} questions, {rate:.1f}/s", flush=True)
    finally:
        if handle is not None:
            handle.close()
    return {q: done[q] for q in sorted(questions)}


def score(dataset: str, candidates: dict[str, dict], k0: int = K0,
          k1: int = K1) -> tuple[dict, dict]:
    gold = data.load_gold(dataset)
    return metrics.evaluate(candidates, gold, k0, k1)


def run_name(rule: str, calibrated: bool, seed: int, *, n_feedback: int = L_FEEDBACK,
             k_doc: int = K_DOC, k0: int = K0, k1: int = K1,
             selector_from=None, calibrator_from=None,
             calibrator_recipe: str | None = None) -> str:
    """Folder name of a run; every setting away from its default is spelled out."""
    name = f"{rule}{'' if calibrated else '_nocal'}_seed{seed}"
    if n_feedback != L_FEEDBACK:
        name += f"_L{n_feedback}"
    if k_doc != K_DOC:
        name += f"_Kdoc{k_doc}"
    if (k0, k1) != (K0, K1):
        name += f"_k{k0}-{k1}"
    if selector_from:
        name += "_sel-" + "-".join(selector_from)
    if calibrator_from and calibrated:
        name += "_cal-" + "-".join(calibrator_from)
    if calibrator_recipe and calibrated:
        name += f"_{calibrator_recipe}"
    return name


def run_lsfr(dataset: str, encoder: str = "bge", seed: int = 42, *,
             split: str = "dev", rule: str = "selector", calibrated: bool = True,
             limit: int | None = None, out_dir: Path | None = None,
             retriever: Retriever | None = None, device: str | None = None,
             **system_kwargs) -> dict:
    """Retrieve and score LSFR on one split. Returns the aggregate metrics."""
    retriever = retriever or Retriever(dataset, encoder, device)
    system = build_system(retriever, seed=seed, rule=rule, calibrated=calibrated,
                          **system_kwargs)
    questions = data.load_questions(dataset, split)
    if limit:
        questions = {q: questions[q] for q in sorted(questions)[:limit]}
    out_dir = Path(out_dir or config.OUT_DIR / dataset / encoder / split
                   / run_name(rule, calibrated, seed, **system_kwargs))
    cands = run_questions(system.retrieve, questions, out_dir / "candidates.jsonl")
    agg, per = score(dataset, cands, system.k0, system.k1)
    agg.update({"dataset": dataset, "encoder": encoder, "split": split,
                "rule": rule, "calibrated": calibrated, "seed": seed})
    write_json(out_dir / "metrics.json", agg)
    write_jsonl(out_dir / "per_question.jsonl",
                [{"qid": q, **m} for q, m in per.items()])
    return agg


def run_one_pass(dataset: str, encoder: str = "bge", *, split: str = "dev",
                 limit: int | None = None, out_dir: Path | None = None,
                 retriever: Retriever | None = None, device: str | None = None,
                 k0: int = K0, k1: int = K1) -> dict:
    """The one-pass control: the top ``k0 + k1`` documents of the question."""
    retriever = retriever or Retriever(dataset, encoder, device)
    questions = data.load_questions(dataset, split)
    if limit:
        questions = {q: questions[q] for q in sorted(questions)[:limit]}
    out_dir = Path(out_dir or config.OUT_DIR / dataset / encoder / split / "one_pass")
    cands = run_questions(lambda q: one_pass(retriever, q, k0, k1), questions,
                          out_dir / "candidates.jsonl")
    agg, per = score(dataset, cands, k0, k1)
    agg.update({"dataset": dataset, "encoder": encoder, "split": split,
                "rule": "one_pass"})
    write_json(out_dir / "metrics.json", agg)
    write_jsonl(out_dir / "per_question.jsonl",
                [{"qid": q, **m} for q, m in per.items()])
    return agg
