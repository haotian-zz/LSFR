"""Train / validation / development splits that never share a gold document.

Questions are grouped into connected components: two questions are linked when
they share a gold document. A component is never divided between splits.

* The official dev set is the development set used for every reported number.
* A train component that touches a dev question is dropped from training.
* The remaining train components are divided into train and validation
  questions by a hash of the component, so the assignment needs no random state.

Two hash rules exist because the splits were frozen at different times; both are
kept so the released code regenerates the splits of the paper exactly.

``hash_mod`` (2WikiMultihopQA, MuSiQue): a component goes to validation when
SHA-256("42\\n" + its sorted question ids joined by newlines) mod 10 == 0.

``greedy_fill`` (HotpotQA): components are ordered by
SHA-256("42\\n" + smallest question id) and assigned to validation in that
order until validation holds round(10%) of the kept train questions; a
component that would overshoot the target goes to train.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

from ..config import SPLIT_SEED
from ..utils import sha256_text

VALIDATION_FRACTION = 0.10


class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        root = x
        while self.parent.setdefault(root, root) != root:
            root = self.parent[root]
        while self.parent[x] != root:      # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_components(gold_docs: dict[str, list[int]]) -> dict[str, list[str]]:
    """``qid -> gold doc_idx`` to ``component id -> sorted qids``.

    The component id is its smallest question id.
    """
    uf = UnionFind()
    owner: dict[int, str] = {}
    for qid in sorted(gold_docs):
        uf.find(qid)
        for d in gold_docs[qid]:
            if d in owner:
                uf.union(owner[d], qid)
            else:
                owner[d] = qid
    comps: dict[str, list[str]] = defaultdict(list)
    for qid in gold_docs:
        comps[uf.find(qid)].append(qid)
    return {min(qids): sorted(qids) for qids in comps.values()}


def _hash_mod_part(qids: list[str]) -> str:
    payload = (f"{SPLIT_SEED}\n" + "\n".join(sorted(qids))).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return "validation" if int.from_bytes(digest, "big") % 10 == 0 else "train"


def assign_splits(gold_docs: dict[str, list[int]], source_split: dict[str, str],
                  rule: str) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(split_of, component_of)`` for every question with gold.

    ``split_of`` values are ``train``, ``validation``, ``dev`` or ``excluded``.
    """
    if rule not in ("hash_mod", "greedy_fill"):
        raise ValueError(rule)
    comps = build_components(gold_docs)
    component_of = {q: cid for cid, qids in comps.items() for q in qids}
    split_of: dict[str, str] = {}
    kept: dict[str, list[str]] = {}
    for cid, qids in comps.items():
        sources = {source_split[q] for q in qids}
        if sources == {"train"}:
            kept[cid] = qids
            continue
        for q in qids:    # the component reaches the dev set
            split_of[q] = "dev" if source_split[q] == "dev" else "excluded"
    if rule == "hash_mod":
        for cid, qids in kept.items():
            part = _hash_mod_part(qids)
            for q in qids:
                split_of[q] = part
    else:
        n_kept = sum(len(v) for v in kept.values())
        target = round(VALIDATION_FRACTION * n_kept)
        order = sorted(kept, key=lambda c: (sha256_text(f"{SPLIT_SEED}\n{c}"), c))
        n_val = 0
        for cid in order:
            qids = kept[cid]
            if n_val + len(qids) <= target:
                part = "validation"
                n_val += len(qids)
            else:
                part = "train"
            for q in qids:
                split_of[q] = part
    assert_gold_disjoint(split_of, gold_docs)
    return split_of, component_of


def assert_gold_disjoint(split_of: dict[str, str],
                         gold_docs: dict[str, list[int]]) -> None:
    pools: dict[str, set] = {"train": set(), "validation": set(), "dev": set()}
    for q, s in split_of.items():
        if s in pools:
            pools[s].update(gold_docs[q])
    for a, b in (("train", "validation"), ("train", "dev"), ("validation", "dev")):
        shared = pools[a] & pools[b]
        if shared:
            raise RuntimeError(
                f"{len(shared)} gold documents are shared by {a} and {b}")


def split_digest(split_of: dict[str, str]) -> dict[str, dict]:
    """Size and a digest of the question ids of each split."""
    out = {}
    for part in ("train", "validation", "dev"):
        qids = sorted(q for q, s in split_of.items() if s == part)
        out[part] = {"n": len(qids), "sha256": sha256_text("\n".join(qids))}
    return out
