"""Reader prompts and answer generation.

The reader is the frozen ``Qwen2.5-7B-Instruct``: one user turn through the
tokenizer's chat template, greedy decoding, at most 64 new tokens, bfloat16.
The prompt holds a one-sentence instruction, the first 200 whitespace-separated
words of each document of the window, and the question. A prediction is the
first non-empty line of the output without an ``Answer:`` prefix or one closing
period.

Backends:

  vllm          the backend of the paper (vLLM 0.34.0, seed 0, prefix caching
                on, context of 8,192 tokens).
  transformers  plain ``transformers`` generation, one prompt at a time, for
                machines without vLLM. NOT the backend of the paper: it runs the
                same model, prompt and decoding rule, but its outputs are not
                guaranteed to match vLLM's token for token.

This module never reads gold labels or answers.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from lsfr.config import READER_MODEL, READER_REVISION
from lsfr.utils import read_jsonl

READER_MAX_NEW_TOKENS = 64
READER_DTYPE = "bfloat16"
READER_MAX_MODEL_LEN = 8192
DOC_MAX_WORDS = 200            # per document in the prompt, split on whitespace
READER_INSTRUCTION = (
    "Answer the question using the documents below. Reply with only the "
    "answer as a short phrase, with no explanation.")
BACKENDS = ("vllm", "transformers")


def render_user_message(question: str, docs: list[tuple[str, str]]) -> str:
    """The user turn for ``docs = [(title, text), ...]`` in reading order."""
    parts = [READER_INSTRUCTION, ""]
    for i, (title, text) in enumerate(docs, start=1):
        words = text.split()
        if len(words) > DOC_MAX_WORDS:
            text = " ".join(words[:DOC_MAX_WORDS])
        parts.append(f"Document [{i}] (Title: {title}) {text}")
    parts += ["", f"Question: {question}", "Answer:"]
    return "\n".join(parts)


def clean_prediction(text: str) -> str:
    """First non-empty line, without an 'Answer:' prefix or one closing period."""
    line = next((ln for ln in text.strip().splitlines() if ln.strip()), "")
    line = line.strip()
    if line.lower().startswith("answer:"):
        line = line[7:].strip()
    if line.endswith(".") and not line.endswith(".."):
        line = line[:-1]
    return line.strip()


def prompt_id(qid: str, docs: list[int]) -> str:
    """Identifier of one reader input: the question and its ordered documents."""
    return hashlib.sha256((qid + "|" + ",".join(map(str, docs))).encode()
                          ).hexdigest()[:24]


def build_prompts(corpus, questions: dict[str, str],
                  windows: dict[str, list[int]]) -> list[dict]:
    """One prompt row per question: ``pid``, ``qid``, ``docs`` and ``user``."""
    rows = []
    for q in sorted(windows):
        docs = [int(d) for d in windows[q]]
        user = render_user_message(
            questions[q], [(corpus.title(d), corpus.doc_text(d)) for d in docs])
        rows.append({"pid": prompt_id(q, docs), "qid": q, "docs": docs, "user": user})
    return rows


# ---- backends -----------------------------------------------------------------
class VLLMReader:
    """The reader of the paper, served by vLLM in this process."""

    backend = "vllm"

    def __init__(self, revision: str = READER_REVISION, *, prefix_caching: bool = True,
                 gpu_memory_utilization: float = 0.90,
                 max_model_len: int = READER_MAX_MODEL_LEN):
        self.revision = revision
        self.prefix_caching = prefix_caching
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.llm = self.tok = self.params = None

    def load(self) -> "VLLMReader":
        from vllm import LLM, SamplingParams

        self.llm = LLM(model=READER_MODEL, revision=self.revision, dtype=READER_DTYPE,
                       seed=0, max_model_len=self.max_model_len,
                       enable_prefix_caching=self.prefix_caching,
                       gpu_memory_utilization=self.gpu_memory_utilization)
        self.tok = self.llm.get_tokenizer()
        self.params = SamplingParams(temperature=0.0, max_tokens=READER_MAX_NEW_TOKENS)
        return self

    def generate(self, users: list[str]) -> list[dict]:
        texts = [self.tok.apply_chat_template(
            [{"role": "user", "content": u}], tokenize=False,
            add_generation_prompt=True) for u in users]
        res = self.llm.generate(texts, self.params, use_tqdm=False)
        return [{"raw": g.outputs[0].text,
                 "n_prompt_tokens": len(g.prompt_token_ids),
                 "n_gen_tokens": len(g.outputs[0].token_ids)} for g in res]


class TransformersReader:
    """The same model through ``transformers``. Not the backend of the paper."""

    backend = "transformers"

    def __init__(self, revision: str = READER_REVISION, *, device: str | None = None):
        self.revision, self.device = revision, device
        self.model = self.tok = None

    def load(self) -> "TransformersReader":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from lsfr.utils import default_device

        self.device = self.device or default_device()
        self.tok = AutoTokenizer.from_pretrained(READER_MODEL, revision=self.revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            READER_MODEL, revision=self.revision,
            torch_dtype=getattr(torch, READER_DTYPE)).to(self.device).eval()
        print("[reader] transformers backend: not the backend of the paper (vLLM); "
              "outputs can differ from it on some questions", flush=True)
        return self

    def generate(self, users: list[str]) -> list[dict]:
        import torch

        out = []
        for u in users:
            text = self.tok.apply_chat_template(
                [{"role": "user", "content": u}], tokenize=False,
                add_generation_prompt=True)
            enc = self.tok(text, return_tensors="pt").to(self.device)
            n_prompt = int(enc["input_ids"].shape[1])
            with torch.inference_mode():
                # plain greedy decoding; the sampling defaults shipped with the
                # model (temperature, top-p, top-k, repetition penalty) are off
                ids = self.model.generate(
                    **enc, do_sample=False, max_new_tokens=READER_MAX_NEW_TOKENS,
                    temperature=None, top_p=None, top_k=None, repetition_penalty=1.0)
            new = ids[0, n_prompt:]
            out.append({"raw": self.tok.decode(new, skip_special_tokens=True),
                        "n_prompt_tokens": n_prompt, "n_gen_tokens": int(len(new))})
        return out


def make_reader(backend: str = "vllm", revision: str = READER_REVISION, **kwargs):
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    cls = VLLMReader if backend == "vllm" else TransformersReader
    return cls(revision, **kwargs)


def read(prompts: list[dict], out, reader, *, chunk: int = 4096) -> dict:
    """Answer every prompt and append the answers to ``out``.

    Rows: ``pid``, ``qid``, ``raw`` (the model's text), ``pred`` (cleaned),
    token counts and the backend. Prompts already answered in ``out`` are
    skipped, so an interrupted run resumes. ``reader`` is loaded only if there
    is something left to do.
    """
    out = Path(out)
    done = {r["pid"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [r for r in prompts if r["pid"] not in done]
    print(f"[reader] {len(prompts)} prompts, {len(prompts) - len(todo)} done, "
          f"{len(todo)} to do", flush=True)
    if not todo:
        return {"n_prompts": len(prompts), "n_generated": 0, "out": str(out)}
    if getattr(reader, "tok", None) is None:
        reader.load()
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f:
        for a in range(0, len(todo), chunk):
            part = todo[a:a + chunk]
            for r, g in zip(part, reader.generate([r["user"] for r in part])):
                f.write(json.dumps({"pid": r["pid"], "qid": r["qid"], "raw": g["raw"],
                                    "pred": clean_prediction(g["raw"]),
                                    "n_prompt_tokens": g["n_prompt_tokens"],
                                    "n_gen_tokens": g["n_gen_tokens"],
                                    "backend": reader.backend}) + "\n")
            f.flush()
            n = a + len(part)
            print(f"[reader] {n}/{len(todo)} {n / (time.time() - t0):.1f} prompts/s",
                  flush=True)
    return {"n_prompts": len(prompts), "n_generated": len(todo), "out": str(out)}
