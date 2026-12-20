"""The sentence selector.

A small BERT encoder reads windows built by ``lsfr.windows`` and a linear head
scores the hidden state at each sentence marker. The released selector is
TinyBERT (4 layers, 312 hidden, 14.3M parameters); its teacher uses the same
head on BERT-base.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import (SELECTOR_HIDDEN, SELECTOR_MODEL, SELECTOR_PARAMS,
                     SELECTOR_REVISION, TEACHER_HIDDEN, TEACHER_MODEL,
                     TEACHER_PARAMS, TEACHER_REVISION)
from .pool import Pool
from .windows import WindowBuilder

_BACKBONES = {
    "selector": (SELECTOR_MODEL, SELECTOR_REVISION, SELECTOR_HIDDEN, SELECTOR_PARAMS),
    "teacher": (TEACHER_MODEL, TEACHER_REVISION, TEACHER_HIDDEN, TEACHER_PARAMS),
}


class SentenceScorer(nn.Module):
    """BERT encoder without pooler, Dropout(0.1) and Linear(hidden, 1)."""

    def __init__(self, kind: str = "selector"):
        super().__init__()
        from transformers import BertModel

        name, revision, hidden, n_params = _BACKBONES[kind]
        self.kind = kind
        self.encoder = BertModel.from_pretrained(
            name, revision=revision, add_pooling_layer=False)
        assert self.encoder.config.hidden_size == hidden
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(hidden, 1)
        assert sum(p.numel() for p in self.parameters()) == n_params

    def init_head(self) -> None:
        with torch.no_grad():
            self.head.weight.normal_(mean=0.0, std=0.02)
            self.head.bias.zero_()

    def window_hidden(self, input_ids, attention_mask, token_type_ids):
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                            token_type_ids=token_type_ids).last_hidden_state

    def logits_from_hidden(self, hidden, markers: torch.Tensor):
        """``markers`` is [J, 2] (window, position); returns J sentence logits."""
        vecs = hidden[markers[:, 0], markers[:, 1]]
        return self.head(self.dropout(vecs)).squeeze(-1)


def load_tokenizer(kind: str = "selector"):
    from transformers import AutoTokenizer

    name, revision, _, _ = _BACKBONES[kind]
    return AutoTokenizer.from_pretrained(name, revision=revision)


def pad_windows(ids_list, tt_list, pad_id: int, device):
    """Pad a list of windows to the longest one."""
    n = len(ids_list)
    width = max(len(x) for x in ids_list)
    ids = torch.full((n, width), pad_id, dtype=torch.long)
    att = torch.zeros((n, width), dtype=torch.long)
    tt = torch.zeros((n, width), dtype=torch.long)
    for i, (a, b) in enumerate(zip(ids_list, tt_list)):
        ids[i, :len(a)] = torch.tensor(a, dtype=torch.long)
        att[i, :len(a)] = 1
        tt[i, :len(b)] = torch.tensor(b, dtype=torch.long)
    return ids.to(device), att.to(device), tt.to(device)


def score_pool(model: SentenceScorer, builder: WindowBuilder, question: str,
               pool: Pool, device: str, max_windows: int | None = None) -> np.ndarray:
    """One logit per pool sentence, in pool order.

    All windows of the question go through the encoder in one batch.
    ``max_windows`` splits very large pools into several batches.
    """
    ids, tt, markers = builder.build(question, pool)
    out = np.empty(len(markers), dtype=np.float32)
    step = max_windows or len(ids)
    model.eval()
    with torch.inference_mode():
        for a in range(0, len(ids), step):
            b = min(a + step, len(ids))
            js = [j for j, (w, _p) in enumerate(markers) if a <= w < b]
            i, at, types = pad_windows(ids[a:b], tt[a:b], builder.pad_id, device)
            hidden = model.window_hidden(i, at, types)
            m = torch.tensor([(markers[j][0] - a, markers[j][1]) for j in js],
                             dtype=torch.long, device=device)
            out[js] = model.logits_from_hidden(hidden, m).float().cpu().numpy()
    return out


def load_selector(path: str | Path, device: str = "cuda", kind: str = "selector"):
    """Load released selector weights. Returns ``(tokenizer, model)``."""
    from safetensors.torch import load_file

    model = SentenceScorer(kind)
    model.load_state_dict(load_file(str(path)))
    return load_tokenizer(kind), model.to(device).eval()
