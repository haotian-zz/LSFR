"""Released weights: location, download and integrity check.

The weights are not part of the code archive. ``checkpoints/manifest.json``
lists every file with its size and SHA-256; ``download`` fetches them from the
repository named in the README and ``verify`` checks what is on disk.

Layout: ``checkpoints/<encoder>/<dataset>/seed<seed>/{selector,calibrator}.safetensors``,
plus ``calibrator_counterfactual.safetensors`` for BGE (see ``calibrator_path``).
"""

from __future__ import annotations

import re
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import config
from .config import checkpoint_dir
from .utils import read_json, sha256_file

MANIFEST = Path(__file__).resolve().parents[1] / "checkpoints" / "manifest.json"
PART_BYTES = 7 * 1024 * 1024      # piece size used by hosts with a file-size limit


def manifest() -> dict:
    return read_json(MANIFEST)


def selector_path(encoder: str, dataset: str, seed: int) -> Path:
    return checkpoint_dir(encoder, dataset, seed) / "selector.safetensors"


def calibrator_path(encoder: str, dataset: str, seed: int,
                    recipe: str | None = None) -> Path:
    """Calibrator of one seed.

    ``recipe=None`` is the calibrator of the main results. For BGE,
    ``recipe="counterfactual"`` names the calibrator of the earlier recipe,
    which the downstream tables and one row of the calibration table use. The
    MPNet calibrators all come from that recipe, so both names give one file.
    """
    if recipe not in (None, "natural", "counterfactual"):
        raise ValueError(f"unknown calibrator recipe {recipe!r}")
    name = "calibrator.safetensors"
    if recipe == "counterfactual" and encoder == "bge":
        name = "calibrator_counterfactual.safetensors"
    if recipe == "natural" and encoder == "mpnet":
        raise ValueError("no MPNet calibrator of the natural recipe is released")
    return checkpoint_dir(encoder, dataset, seed) / name


def _wanted(encoders=None, datasets=None) -> list[dict]:
    return [f for f in manifest()["files"]
            if (not encoders or f["encoder"] in encoders)
            and (not datasets or f["dataset"] in datasets)]


def verify(encoders=None, datasets=None, root: Path | None = None) -> list[str]:
    """Return the problems found; an empty list means every file is intact."""
    root = Path(root or config.CKPT_DIR)
    problems = []
    for f in _wanted(encoders, datasets):
        p = root / f["path"]
        if not p.exists():
            problems.append(f"missing {f['path']}")
        elif sha256_file(p) != f["sha256"]:
            problems.append(f"checksum mismatch {f['path']}")
    return problems


def n_parts(n_bytes: int) -> int:
    return max(1, -(-n_bytes // PART_BYTES))


RETRY_STATUS = {425, 429, 502, 503}   # not ready yet, rate limited, upstream trouble


def _wait_seconds(err: urllib.error.HTTPError) -> float:
    """How long a host that refused the request asks the client to wait."""
    for name in ("Retry-After", "RateLimit-Reset"):
        value = (err.headers.get(name) or "").strip() if err.headers else ""
        if value.isdigit():
            return min(float(value), 960.0)
    return 30.0


def _fetch(url: str, out, tries: int = 4) -> None:
    """Append the body of ``url`` to ``out``; wait and retry when the host asks to."""
    start = out.tell()
    for attempt in range(tries):
        out.seek(start)
        out.truncate()
        req = urllib.request.Request(url, headers={"User-Agent": "lsfr-weights/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                shutil.copyfileobj(r, out, length=1 << 22)
            return
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_STATUS or attempt == tries - 1:
                raise
            wait = _wait_seconds(e)
            print(f"[weights] the host answered {e.code}, waiting {wait:.0f} s", flush=True)
            time.sleep(wait)


def file_base(url: str) -> str:
    """Address under which the files are served.

    The page of a repository on Anonymous GitHub (``.../r/<id>``) is read
    through its file address (``.../api/repo/<id>/file``); any other address
    is used as it is.
    """
    url = url.rstrip("/")
    m = re.fullmatch(r"(https://anonymous\.4open\.science)/r/([^/]+)", url)
    return f"{m.group(1)}/api/repo/{m.group(2)}/file" if m else url


def download(base_url: str, encoders=None, datasets=None,
             root: Path | None = None) -> None:
    """Fetch every manifest entry from ``base_url`` and check its hash.

    A file is first requested whole at ``<base_url>/<path>``. Hosts with a low
    file-size limit carry it in pieces of ``PART_BYTES`` named
    ``<path>.part00``, ``<path>.part01`` and so on; when the whole file is not
    there, the pieces are fetched and joined, and later large files are
    requested in pieces directly. Either way the result must match the SHA-256
    in the manifest. Files already intact on disk are skipped, so an
    interrupted download continues where it stopped.
    """
    root = Path(root or config.CKPT_DIR)
    base_url = file_base(base_url)
    in_pieces = False
    for f in _wanted(encoders, datasets):
        dest = root / f["path"]
        if dest.exists() and sha256_file(dest) == f["sha256"]:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".download")
        print(f"[weights] {f['path']} ({f['bytes'] / 1e6:.1f} MB)", flush=True)
        large = f["bytes"] > PART_BYTES
        whole = not (in_pieces and large)
        if whole:
            try:
                with open(tmp, "wb") as out:
                    _fetch(f"{base_url}/{f['path']}", out)
            except urllib.error.HTTPError as e:
                if e.code != 404 or not large:
                    raise
                whole, in_pieces = False, True
        if not whole:
            with open(tmp, "wb") as out:
                for i in range(n_parts(f["bytes"])):
                    _fetch(f"{base_url}/{f['path']}.part{i:02d}", out)
        if sha256_file(tmp) != f["sha256"]:
            tmp.unlink()
            raise RuntimeError(f"{f['path']}: downloaded file fails its checksum")
        tmp.replace(dest)
