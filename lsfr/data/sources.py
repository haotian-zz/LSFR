"""Official dataset files: where they come from and what they must hash to.

Nothing is redistributed with this repository. ``fetch`` downloads the official
releases into ``data/raw/<dataset>/`` and checks their SHA-256. If a download
is blocked, place the files there by hand; the checks still run.
"""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

from ..config import DATA_DIR
from ..utils import sha256_file

_HOTPOT_HF = ("https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/"
              "1908d6afbbead072334abe2965f91bd2709910ab/distractor/")

SOURCES = {
    "hotpotqa": {
        "homepage": "https://hotpotqa.github.io/",
        "license": "CC BY-SA 4.0",
        # The download host named on the homepage no longer resolves, so the
        # distractor setting is read from the dataset's Hugging Face repository
        # at a fixed revision. It holds the questions and paragraphs of
        # hotpot_train_v1.1.json and hotpot_dev_distractor_v1.json.
        "files": {
            "train": [
                {"name": "train-00000-of-00002.parquet",
                 "url": _HOTPOT_HF + "train-00000-of-00002.parquet",
                 "sha256": "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68"},
                {"name": "train-00001-of-00002.parquet",
                 "url": _HOTPOT_HF + "train-00001-of-00002.parquet",
                 "sha256": "713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f"},
            ],
            "dev": {
                "name": "validation-00000-of-00001.parquet",
                "url": _HOTPOT_HF + "validation-00000-of-00001.parquet",
                "sha256": "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
            },
        },
    },
    "2wiki": {
        "homepage": "https://github.com/Alab-NII/2wikimultihop",
        # The repository is Apache-2.0; its README states no separate data license.
        "license": "Apache-2.0 (repository)",
        # The corrected release (data_ids_april7) linked from the official repository.
        "archive": {
            "name": "data_ids_april7.zip",
            "url": "https://www.dropbox.com/s/ms2m13252h6xubs/data_ids_april7.zip?dl=1",
        },
        "files": {
            "train": {
                "name": "train.json",
                "sha256": "b318dbafbfed51a8029718fa59be8b616600cbff675a3b587694b28c5eedfc13",
            },
            "dev": {
                "name": "dev.json",
                "sha256": "79f77ae104088ea8e25b1a65dbece768d45771194663bc5660ec9a98070dadf5",
            },
        },
    },
    "musique": {
        "homepage": "https://github.com/StonyBrookNLP/musique",
        "license": "CC BY 4.0",
        # The file id used by the download script of the official repository.
        "archive": {"name": "musique_v1.0.zip",
                    "gdrive_id": "1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h"},
        "files": {
            "train": {
                "name": "musique_ans_v1.0_train.jsonl",
                "sha256": "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a",
            },
            "dev": {
                "name": "musique_ans_v1.0_dev.jsonl",
                "sha256": "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b",
            },
        },
    },
}


def raw_dir(dataset: str) -> Path:
    return DATA_DIR / "raw" / dataset


def _records(dataset: str):
    """``(split, record)`` for every raw file; a split may have several files."""
    for split, rec in SOURCES[dataset]["files"].items():
        for r in rec if isinstance(rec, list) else [rec]:
            yield split, r


def raw_files(dataset: str) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    for split, rec in _records(dataset):
        out.setdefault(split, []).append(raw_dir(dataset) / rec["name"])
    return out


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "lsfr-data/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 22)
    tmp.replace(dest)


def _download_gdrive(file_id: str, dest: Path) -> None:
    try:
        import gdown
    except ImportError as e:
        raise RuntimeError(
            "the MuSiQue archive is hosted on Google Drive by its authors; "
            "install gdown (pip install gdown) or place the two jsonl files in "
            f"{dest.parent} by hand") from e
    dest.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(id=file_id, output=str(dest), quiet=False)


def _extract(archive: Path, wanted: list[str], out: Path) -> None:
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        for want in wanted:
            cands = [n for n in names if n == want or n.endswith("/" + want)]
            if len(cands) != 1:
                raise RuntimeError(f"{archive.name}: expected one {want}, found {cands}")
            with z.open(cands[0]) as src, open(out / (want + ".part"), "wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 22)
            (out / (want + ".part")).replace(out / want)


def fetch(dataset: str, *, download: bool = True) -> dict[str, list[Path]]:
    """Make the raw files of ``dataset`` available and verify their hashes."""
    src = SOURCES[dataset]
    out = raw_dir(dataset)
    out.mkdir(parents=True, exist_ok=True)
    missing = [rec for _, rec in _records(dataset) if not (out / rec["name"]).exists()]
    if missing and not download:
        raise FileNotFoundError(
            f"{dataset}: missing {[str(out / rec['name']) for rec in missing]}")
    if missing and "archive" in src:
        arc = out / src["archive"]["name"]
        if not arc.exists():
            print(f"[data] downloading {src['archive']['name']}", flush=True)
            if "gdrive_id" in src["archive"]:
                _download_gdrive(src["archive"]["gdrive_id"], arc)
            else:
                _download(src["archive"]["url"], arc)
        _extract(arc, [rec["name"] for rec in missing], out)
    else:
        for rec in missing:
            print(f"[data] downloading {rec['name']}", flush=True)
            _download(rec["url"], out / rec["name"])
    for _, rec in _records(dataset):
        if rec.get("sha256"):
            got = sha256_file(out / rec["name"])
            if got != rec["sha256"]:
                raise RuntimeError(
                    f"{out / rec['name']}: SHA-256 {got[:16]}... does not match the "
                    f"release the paper used ({rec['sha256'][:16]}...)")
    return raw_files(dataset)
