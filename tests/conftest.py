"""Shared test fixtures.

``toy_dataset`` builds the synthetic dataset of ``lsfr.data.toy`` in a temporary
directory through the real corpus, gold and split code. Tests marked ``models``
load pretrained encoders from the Hugging Face hub and are skipped unless
``LSFR_TEST_MODELS`` is set.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture()
def toy_dataset(tmp_path, monkeypatch):
    """A prepared toy dataset registered as ``toy``; returns its directory."""
    import lsfr.config as config
    from lsfr.data import sources, toy

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(config, "CKPT_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(sources, "DATA_DIR", tmp_path / "data")
    monkeypatch.setitem(config.DATASETS, toy.NAME, None)
    monkeypatch.setitem(sources.SOURCES, toy.NAME, None)
    return toy.build()


def pytest_collection_modifyitems(config, items):
    if os.environ.get("LSFR_TEST_MODELS"):
        return
    skip = pytest.mark.skip(reason="set LSFR_TEST_MODELS=1 to run tests that "
                                   "download pretrained models")
    for item in items:
        if "models" in item.keywords:
            item.add_marker(skip)
