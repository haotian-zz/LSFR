"""The query calibrator.

A residual correction of the feedback query vector:

    z = normalise(z0 + alpha * normalise(W2 ReLU(W1 z0 + b1) + b2))

``alpha`` is one learned scalar that starts at zero, so the untrained
calibrator is the identity. The module has 1,181,185 parameters.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CALIBRATOR_PARAMS, EMB_DIM, NORM_EPS


class Calibrator(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Linear(EMB_DIM, EMB_DIM)
        self.w2 = nn.Linear(EMB_DIM, EMB_DIM)
        self.alpha = nn.Parameter(torch.zeros(()))
        assert sum(p.numel() for p in self.parameters()) == CALIBRATOR_PARAMS

    def delta(self, z0: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.w2(F.relu(self.w1(z0))), dim=-1, eps=NORM_EPS)

    def forward(self, z0: torch.Tensor) -> torch.Tensor:
        return F.normalize(z0 + self.alpha * self.delta(z0), dim=-1, eps=NORM_EPS)


def load_calibrator(path: str | Path, device: str = "cuda") -> Calibrator:
    from safetensors.torch import load_file

    model = Calibrator()
    model.load_state_dict(load_file(str(path)))
    return model.to(device).eval()
