"""A synthetic HotpotQA-style dataset for tests and the smoke run.

Twelve topics, two gold paragraphs and four distractors per question. It goes
through the same corpus, gold and split code as the real datasets, so a smoke
run exercises the whole pipeline without downloading a benchmark.
"""

from __future__ import annotations

import json
from pathlib import Path

from .. import config
from . import sources

NAME = "toy"
TOPICS = ["river", "castle", "composer", "volcano", "painter", "bridge",
          "senator", "comet", "novel", "orchestra", "glacier", "harbor"]


def _doc(topic: str, i: int) -> list:
    title = f"{topic.title()} {i}"
    sents = [f"{title} is a well known {topic} in region {i % 5}.",
             f"It was first described in {1800 + 7 * i} by observer {i}.",
             f"The {topic} {i} is linked to {TOPICS[(i + 3) % len(TOPICS)]} {i + 1}."]
    return [title, sents]


def _question(qid: str, i: int) -> dict:
    a = _doc(TOPICS[i % len(TOPICS)], i)
    b = _doc(TOPICS[(i + 3) % len(TOPICS)], i + 1)
    distractors = [_doc(TOPICS[(i + k) % len(TOPICS)], 40 + 3 * i + k) for k in range(4)]
    return {"_id": qid,
            "question": f"When was the {a[0]} linked to {b[0]} first described?",
            "answer": str(1800 + 7 * i),
            "context": [a, distractors[0], b] + distractors[1:],
            "supporting_facts": [[a[0], 1], [b[0], 0]]}


def write_raw(raw_dir: Path, n_train: int = 24, n_dev: int = 8) -> dict[str, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    train = [_question(f"t{i:03d}", 2 * i) for i in range(n_train)]
    dev = [_question(f"d{i:03d}", 2 * (n_train + i)) for i in range(n_dev)]
    files = {"train": raw_dir / "train.json", "dev": raw_dir / "dev.json"}
    files["train"].write_text(json.dumps(train), encoding="utf-8")
    files["dev"].write_text(json.dumps(dev), encoding="utf-8")
    return files


def register() -> None:
    """Make ``toy`` a known dataset name for this process."""
    config.DATASETS[NAME] = config.DatasetSpec(NAME, "Toy", "native", "hash_mod",
                                               0, 0, 0, 0)
    sources.SOURCES[NAME] = {"files": {"train": {"name": "train.json", "sha256": None},
                                       "dev": {"name": "dev.json", "sha256": None}}}


def build(n_train: int = 24, n_dev: int = 8) -> Path:
    """Write the raw files under the data directory and prepare the dataset."""
    from .prepare import prepare

    register()
    write_raw(sources.raw_dir(NAME), n_train, n_dev)
    prepare(NAME, download=False, check=False)
    return config.dataset_dir(NAME)
