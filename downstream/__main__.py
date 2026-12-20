"""Command line entry point: ``python -m downstream <command>``.

  rerank    score C0 and C1 of one or more candidate files with the reranker
  read      build the reading windows and prompts, generate the answers
  score     window metrics and answer EM / F1 (the only step that reads gold)
  all       rerank, read and score one candidate file
  contrast  paired component bootstrap between two scored systems

A candidate file is a ``candidates.jsonl`` written by ``python -m lsfr retrieve``
or ``python -m lsfr one-pass``. Outputs go to ``downstream/`` next to it
(``downstream_c0/`` with ``--c0-only``); see README.md for the files.

    python -m downstream all --dataset hotpotqa --rule protected --k 10 \\
        --candidates outputs/hotpotqa/bge/dev/selector_seed42/candidates.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lsfr.config import DATASETS
from lsfr.utils import read_jsonl, write_json, write_jsonl

from . import reader as R
from . import rerank as RR


def _tag(a) -> str:
    return f"{a.rule}.k{a.k}"


def _out_dir(a) -> Path:
    if a.out:
        return Path(a.out)
    name = "downstream_c0" if getattr(a, "c0_only", False) else "downstream"
    return Path(a.candidates[0]).parent / name


def _scores_path(a) -> Path:
    if a.scores:
        return Path(a.scores)
    if len(a.candidates) > 1:
        raise SystemExit("several candidate files share one score file: pass --scores")
    return Path(a.candidates[0]).parent / "downstream" / "rerank.jsonl"


def _one_candidate_file(a) -> dict:
    if len(a.candidates) != 1:
        raise SystemExit(f"{a.command} takes one candidate file")
    return RR.load_candidates(a.candidates[0], c0_only=a.c0_only)


def cmd_rerank(a) -> dict:
    sets = [RR.load_candidates(p) for p in a.candidates]
    rec = RR.score_candidates(a.dataset, sets, _scores_path(a), device=a.device,
                              reuse=a.reuse)
    print(json.dumps(rec), flush=True)
    return rec


def cmd_read(a) -> dict:
    from lsfr.data.prepare import load_questions

    cands = _one_candidate_file(a)
    if a.limit:
        cands = {q: cands[q] for q in sorted(cands)[:a.limit]}
    scores = RR.load_scores(_scores_path(a))
    out = _out_dir(a)
    prompts = R.build_prompts(RR.load_corpus(a.dataset), load_questions(a.dataset),
                              RR.windows(cands, scores, a.rule, a.k))
    write_jsonl(out / f"prompts.{_tag(a)}.jsonl", prompts)
    kwargs = {"device": a.device} if a.backend == "transformers" else {}
    rec = R.read(prompts, out / f"answers.{_tag(a)}.jsonl",
                 R.make_reader(a.backend, a.revision, **kwargs),
                 chunk=4096 if a.backend == "vllm" else 32)
    print(json.dumps(rec), flush=True)
    return rec


def cmd_score(a) -> dict:
    from . import score as S

    cands = _one_candidate_file(a)
    scores = RR.load_scores(_scores_path(a))
    out = _out_dir(a)
    p_prompts = out / f"prompts.{_tag(a)}.jsonl"
    p_answers = out / f"answers.{_tag(a)}.jsonl"
    prompts = answers = None
    if p_prompts.exists() and p_answers.exists():
        prompts, answers = read_jsonl(p_prompts), read_jsonl(p_answers)
    qids, suffix = None, ""
    if a.questions == "timing":
        from lsfr.timing import timing_questions

        qids = [q for q, _ in timing_questions(a.dataset)["timed"]]
        suffix = ".timing"
    agg, per = S.score_run(a.dataset, cands, scores, a.rule, prompts=prompts,
                           answers=answers, qids=qids)
    agg.update({"k": a.k, "questions": a.questions, "c0_only": a.c0_only,
                "candidates": str(a.candidates[0])})
    write_json(out / f"metrics.{_tag(a)}{suffix}.json", agg)
    write_jsonl(out / f"per_question.{_tag(a)}{suffix}.jsonl",
                [{"qid": q, **m} for q, m in per.items()])
    print(json.dumps({k: v for k, v in agg.items() if k not in ("by_state", "by_hop")},
                     indent=2), flush=True)
    return agg


def cmd_all(a) -> dict:
    cmd_rerank(a)
    cmd_read(a)
    return cmd_score(a)


def cmd_contrast(a) -> dict:
    from . import score as S

    rec = S.contrast(a.dataset, a.a, a.b, a.metric, by_state=a.by_state,
                     family_size=a.family_size)
    print(json.dumps(rec, indent=2), flush=True)
    if a.out:
        write_json(a.out, rec)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m downstream", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p, many: bool = False):
        p.add_argument("--dataset", required=True, choices=sorted(DATASETS))
        p.add_argument("--candidates", required=True, nargs="+" if many else 1,
                       help="candidates.jsonl of a retrieval run")
        p.add_argument("--scores", help="reranker score file (default: "
                       "downstream/rerank.jsonl next to the candidates)")
        p.add_argument("--out", help="output directory")
        p.add_argument("--device", default=None, help="cuda or cpu (default: auto)")

    def window_args(p):
        p.add_argument("--rule", default="protected", choices=RR.RULES)
        p.add_argument("--k", type=int, default=RR.K_WINDOW,
                       help="documents in the reading window")
        p.add_argument("--c0-only", action="store_true",
                       help="use C0 alone (the 'first 50 documents' row)")

    def reader_args(p):
        p.add_argument("--backend", default="vllm", choices=R.BACKENDS,
                       help="vllm is the paper's backend; transformers is a "
                            "fallback and not the paper's backend")
        p.add_argument("--revision", default=R.READER_REVISION,
                       help="reader model revision")
        p.add_argument("--limit", type=int, help="only the first N questions")

    p = sub.add_parser("rerank", help="score the candidates with the reranker")
    common(p, many=True)
    p.add_argument("--reuse", help="earlier score file whose logits are copied")
    p.set_defaults(fn=cmd_rerank)

    p = sub.add_parser("read", help="build prompts and generate answers")
    common(p)
    window_args(p)
    reader_args(p)
    p.set_defaults(fn=cmd_read)

    p = sub.add_parser("score", help="window metrics and answer EM / F1")
    common(p)
    window_args(p)
    p.add_argument("--questions", default="all", choices=("all", "timing"),
                   help="timing: only the 200 timing questions")
    p.set_defaults(fn=cmd_score)

    p = sub.add_parser("all", help="rerank, read and score")
    common(p)
    window_args(p)
    reader_args(p)
    p.add_argument("--reuse", help="earlier score file whose logits are copied")
    p.add_argument("--questions", default="all", choices=("all", "timing"))
    p.set_defaults(fn=cmd_all)

    p = sub.add_parser("contrast", help="paired bootstrap between two systems")
    p.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    p.add_argument("--a", nargs="+", required=True,
                   help="per_question files of system A, one per seed")
    p.add_argument("--b", nargs="+", required=True,
                   help="per_question files of system B, one per seed")
    p.add_argument("--metric", default="answer_f1")
    p.add_argument("--by-state", action="store_true",
                   help="also contrast inside each first-pass state")
    p.add_argument("--family-size", type=int,
                   help="also report the Bonferroni interval for this many contrasts")
    p.add_argument("--out", help="write the result to this JSON file")
    p.set_defaults(fn=cmd_contrast)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    main()
