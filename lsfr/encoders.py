"""The frozen retrieval encoders.

One class serves both encoders of the paper. They differ in pooling and in the
query instruction: BGE takes the [CLS] vector and prepends its instruction to
queries, MPNet averages the token vectors and uses no instruction. Sentences
are always encoded without an instruction. The encoder is never trained.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .config import (EMB_DIM, ENCODERS, FEEDBACK_MAX_LEN, NORM_EPS,
                     QUESTION_MAX_LEN, SENTENCE_MAX_LEN, EncoderSpec)
from .utils import disable_tf32


def cls_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return F.normalize(hidden[:, 0], p=2, dim=-1, eps=NORM_EPS)


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * m).sum(dim=1)
    counts = m.sum(dim=1).clamp(min=1e-9)
    return F.normalize(summed / counts, dim=-1, eps=NORM_EPS)


class Encoder:
    def __init__(self, key: str, device: str = "cuda"):
        self.spec: EncoderSpec = ENCODERS[key]
        self.key = key
        self.device = device
        self.instruction = self.spec.query_instruction
        self._pool = cls_pool if self.spec.pooling == "cls" else mean_pool
        self.tokenizer = None
        self.model = None

    def load(self) -> "Encoder":
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.spec.model_id, revision=self.spec.revision)
        self.model = AutoModel.from_pretrained(
            self.spec.model_id, revision=self.spec.revision,
            torch_dtype=torch.float32).eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        # The feedback packer wraps token ids as [CLS] ids [SEP] itself; make
        # sure that is what the tokenizer would have produced.
        probe = self.tokenizer("probe sentence", add_special_tokens=True)["input_ids"]
        inner = self.tokenizer.encode("probe sentence", add_special_tokens=False)
        assert probe == [self.tokenizer.cls_token_id] + inner + [self.tokenizer.sep_token_id]
        disable_tf32()
        return self

    # ---- text in, vectors out ------------------------------------------------
    @torch.no_grad()
    def encode_texts(self, texts: list[str], max_length: int) -> torch.Tensor:
        """Encode one batch of texts, right-truncated at ``max_length`` tokens."""
        enc = self.tokenizer(texts, padding=True, truncation=True,
                             max_length=max_length, return_tensors="pt").to(self.device)
        hidden = self.model(**enc).last_hidden_state
        return self._pool(hidden, enc["attention_mask"]).float().cpu()

    def encode_queries(self, texts: list[str],
                       max_length: int = QUESTION_MAX_LEN) -> torch.Tensor:
        """Queries carry the encoder's instruction exactly once."""
        return self.encode_texts([self.instruction + t for t in texts], max_length)

    def encode_question(self, question: str) -> np.ndarray:
        vec = self.encode_queries([question])
        return np.ascontiguousarray(vec.numpy()[0], dtype=np.float32)

    def encode_sentences(self, texts: list[str],
                         max_length: int = SENTENCE_MAX_LEN) -> torch.Tensor:
        return self.encode_texts(list(texts), max_length)

    # ---- token ids in, vectors out -------------------------------------------
    @torch.no_grad()
    def encode_ids(self, input_ids: list[list[int]],
                   batch_size: int = 128) -> torch.Tensor:
        """Encode sequences that already carry their special tokens.

        Used for packed feedback texts, which are assembled at token level and
        must not be tokenised again.
        """
        pad_id = self.tokenizer.pad_token_id
        n = len(input_ids)
        out = torch.empty((n, EMB_DIM), dtype=torch.float32)
        order = sorted(range(n), key=lambda i: -len(input_ids[i]))
        for i in range(0, n, batch_size):
            idx = order[i:i + batch_size]
            seqs = [input_ids[j] for j in idx]
            width = max(len(s) for s in seqs)
            assert width <= FEEDBACK_MAX_LEN, width
            ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
            mask = torch.zeros((len(seqs), width), dtype=torch.long)
            for r, s in enumerate(seqs):
                ids[r, :len(s)] = torch.tensor(s, dtype=torch.long)
                mask[r, :len(s)] = 1
            ids, mask = ids.to(self.device), mask.to(self.device)
            hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
            out[torch.tensor(idx)] = self._pool(hidden, mask).float().cpu()
        return out
