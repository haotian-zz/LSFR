"""Constants shared by every stage.

Everything that fixes a number in the paper lives here: model identifiers and
revisions, token budgets, candidate budgets, seeds and the dataset registry.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# ---- locations --------------------------------------------------------------
ROOT = Path(os.environ.get("LSFR_HOME", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("LSFR_DATA", ROOT / "data"))
CKPT_DIR = Path(os.environ.get("LSFR_CHECKPOINTS", ROOT / "checkpoints"))
OUT_DIR = Path(os.environ.get("LSFR_OUTPUTS", ROOT / "outputs"))

# Address of the released weights (see README); LSFR_WEIGHTS_URL overrides it.
WEIGHTS_URL = os.environ.get("LSFR_WEIGHTS_URL") or "https://raw.githubusercontent.com/haotian-zz/LSFR-weights/main"

# ---- candidate budgets (Section 3) ------------------------------------------
K0 = 50            # first-pass documents, C0
K1 = 20            # second-pass documents, C1
K_TOTAL = K0 + K1  # final candidate set, 70 documents
K_DOC = 16         # documents whose sentences form the selector pool
L_FEEDBACK = 3     # sentences appended to the question

# ---- token budgets ----------------------------------------------------------
QUESTION_MAX_LEN = 64     # first-pass question
SENTENCE_MAX_LEN = 288    # corpus sentence
FEEDBACK_MAX_LEN = 384    # question + selected sentences, special tokens included
WINDOW_MAX_LEN = 256      # selector window, special tokens included
WINDOW_Q_MAX = 62         # question tokens inside a selector window
WINDOW_TITLE_MAX = 32     # title tokens inside a selector window

EMB_DIM = 768
NORM_EPS = 1e-12

SEEDS = (13, 42, 87)
SPLIT_SEED = 42
BOOTSTRAP_SEED = 42
BOOTSTRAP_RESAMPLES = 10_000


# ---- frozen encoders --------------------------------------------------------
@dataclass(frozen=True)
class EncoderSpec:
    key: str
    model_id: str
    revision: str
    pooling: str               # "cls" or "mean"
    query_instruction: str     # prepended once to queries, never to documents


ENCODERS = {
    "bge": EncoderSpec(
        key="bge",
        model_id="BAAI/bge-base-en-v1.5",
        revision="a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
        pooling="cls",
        query_instruction="Represent this sentence for searching relevant passages: ",
    ),
    "mpnet": EncoderSpec(
        key="mpnet",
        model_id="sentence-transformers/all-mpnet-base-v2",
        revision="e8c3b32edf5434bc2275fc9bab85f82640a19130",
        pooling="mean",
        query_instruction="",
    ),
}

# ---- selector backbones -----------------------------------------------------
SELECTOR_MODEL = "huawei-noah/TinyBERT_General_4L_312D"
SELECTOR_REVISION = "200ccaf5b8c9c01c07ad824acc79e701423ec581"
SELECTOR_HIDDEN = 312
SELECTOR_PARAMS = 14_252_905

TEACHER_MODEL = "google-bert/bert-base-uncased"
TEACHER_REVISION = "073dc31bc694734c5f82749a0301360c0b96d467"
TEACHER_HIDDEN = 768
TEACHER_PARAMS = 108_892_417

CALIBRATOR_PARAMS = 1_181_185

# ---- downstream models (Table 4) --------------------------------------------
RERANKER_MODEL = "BAAI/bge-reranker-base"
RERANKER_REVISION = "2cfc18c9415c912f9d8155881c133215df768a70"
READER_MODEL = "Qwen/Qwen2.5-7B-Instruct"
READER_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"


# ---- datasets ---------------------------------------------------------------
@dataclass(frozen=True)
class DatasetSpec:
    key: str
    name: str
    sentence_mode: str     # "native": the release's own sentences; "spacy": split paragraphs
    split_rule: str        # see lsfr.data.splits
    n_docs: int
    n_train: int
    n_validation: int
    n_dev: int


DATASETS = {
    "hotpotqa": DatasetSpec("hotpotqa", "HotpotQA", "native", "greedy_fill",
                            509_115, 45_219, 5_024, 7_405),
    "2wiki": DatasetSpec("2wiki", "2WikiMultihopQA", "native", "hash_mod",
                         384_778, 53_888, 5_986, 12_576),
    "musique": DatasetSpec("musique", "MuSiQue", "spacy", "hash_mod",
                           101_962, 18_014, 1_924, 2_417),
}

SPLITS = ("train", "validation", "dev")


def dataset_dir(dataset: str) -> Path:
    if dataset not in DATASETS:
        raise KeyError(f"unknown dataset {dataset!r}; choose from {sorted(DATASETS)}")
    return DATA_DIR / dataset


def index_dir(dataset: str, encoder: str) -> Path:
    return dataset_dir(dataset) / "index" / encoder


def checkpoint_dir(encoder: str, dataset: str, seed: int) -> Path:
    return CKPT_DIR / encoder / dataset / f"seed{seed}"
