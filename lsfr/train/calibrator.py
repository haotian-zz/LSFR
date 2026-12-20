"""Training of the query calibrator.

The calibrator moves the packed feedback query z0 of a question towards the
gold documents its first pass missed. The selector of the same seed is frozen
and picks the feedback sentences; only the calibrator is trained.

Loss, per training state: a multi-positive InfoNCE at temperature 0.05 over 48
negatives, averaged over the missing gold documents. A document is scored by
its best sentence. The negatives of a state are drawn in this order:

  16  non-gold documents of C0, by rank
   8  random documents outside C0
   8  top documents of z0 outside C0 that are not gold
  16  gold documents missing for other questions of the same batch (at most)
      random documents outside C0 until there are 48

Gold documents and documents with the same text as a gold document are never
negatives. AdamW, one-cycle cosine schedule peaking at 1e-4 after 10% of the
updates, weight decay 0.01, gradient clipping at 1.0, 30 epochs, 64 questions
per update (16 x 4 accumulation steps). The epoch with the best validation
metric is kept; a later epoch replaces it only when it is strictly better.

Two recipes:

``natural``         every incomplete train question is one state, its own C0.
                    z0 is built exactly as at inference. Checkpoint by
                    validation EM@70. The released BGE calibrators.
``counterfactual``  20% of the incomplete train questions get a second state in
                    which one retrieved gold document of C0 is replaced by a
                    missing one; the two states share the weight of the
                    question. Checkpoint by validation EM@12, a 12-document
                    selection from C0 and C1. The released MPNet calibrators
                    and the "With C0', EM@12" row of the calibration table.

  data/<dataset>/train/<encoder>/seed<S>/calibrator_<recipe>/   cached z0
  outputs/train/<encoder>/<dataset>/seed<S>/calibrator.safetensors
  outputs/train/<encoder>/<dataset>/seed<S>/training.json
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..calibrator import Calibrator
from ..config import EMB_DIM, K1, K_DOC, L_FEEDBACK
from ..pipeline import LSFR
from ..pool import Pool
from ..rules import by_score
from ..selector import load_selector
from ..utils import set_determinism, sha256_file, sha256_text
from ..windows import WindowBuilder
from .first_pass import FirstPass, output_dir, seed_dir
from .labels import incomplete
from .selector import (batch_logits, feedback_vectors, save_weights, training_record,
                       update_training_record)

RECIPES = ("natural", "counterfactual")
EPOCHS = 30
EFFECTIVE_BATCH = 64          # questions per optimizer step
MICRO_BATCH = 16              # questions per backward pass
MAX_LR, PCT_START, WEIGHT_DECAY = 1e-4, 0.10, 0.01
GRAD_CLIP = 1.0
TAU = 0.05
N_NEGATIVES = 48
QUOTAS = {"c0": 16, "random": 8, "false_positive": 8, "in_batch": 16}
COUNTERFACTUAL_FRACTION = 0.20
S12_K = 12
_EVAL_BATCH = 512


# ---- training states --------------------------------------------------------
def _state(c0, gold: list[int], weight: float) -> dict:
    c0 = [int(d) for d in c0]
    return {"c0": c0, "gold": gold, "missing": sorted(set(gold) - set(c0)),
            "weight": weight}


def counterfactual_c0(c0: np.ndarray, gold: list[int], corpus,
                      k_doc: int = K_DOC) -> np.ndarray | None:
    """C0 with one retrieved gold document replaced by a missing one.

    The retrieved and the missing gold document with the smallest index are
    used, and the missing one takes the rank of the retrieved one. ``None``
    when the question has no retrieved or no missing gold document, or when the
    result is not a valid C0.
    """
    c0set = set(c0.tolist())
    seen = [d for d in gold if d in c0set]
    miss = [d for d in gold if d not in c0set]
    if not seen or not miss:
        return None
    g_seen, g_miss = min(seen), min(miss)
    if len(corpus.doc_rows(g_seen)) == 0 or len(corpus.doc_rows(g_miss)) == 0:
        return None
    swapped = c0.copy()
    swapped[int(np.where(c0 == g_seen)[0][0])] = g_miss
    if len(set(swapped.tolist())) != len(swapped):
        return None
    if len(Pool(corpus, swapped, k_doc)) < L_FEEDBACK:
        return None
    return swapped


def two_state_questions(eligible: list[str], n_incomplete: int) -> set[str]:
    """The questions that get a counterfactual state.

    20% of the incomplete questions, rounded down, taken from the eligible ones
    in the order of sha256("dual20\\n" + qid).
    """
    n = int(COUNTERFACTUAL_FRACTION * n_incomplete)
    if len(eligible) < n:
        raise RuntimeError(f"{len(eligible)} questions can take a counterfactual "
                           f"state but {n} are needed")
    ranked = sorted(eligible, key=lambda q: (sha256_text("dual20\n" + q), q))
    return set(ranked[:n])


def training_states(states: dict[str, dict], first_pass: FirstPass, corpus,
                    recipe: str, k_doc: int = K_DOC):
    """``(qid, state id) -> state`` and ``qid -> state ids`` of a recipe.

    A state holds its C0, the gold documents, those missing from that C0 and
    its weight in the loss of the question.
    """
    qids = incomplete(states, first_pass.qids["train"])
    swaps: dict[str, np.ndarray] = {}
    two: set[str] = set()
    if recipe == "counterfactual":
        for q in qids:
            c0 = counterfactual_c0(first_pass.docs[q], states[q]["gold"], corpus, k_doc)
            if c0 is not None:
                swaps[q] = c0
        two = two_state_questions(sorted(swaps), len(qids))
    table, ids = {}, {}
    for q in qids:
        gold = states[q]["gold"]
        if q in two:
            ids[q] = ["A", "B"]
            table[(q, "A")] = _state(first_pass.docs[q], gold, 0.5)
            table[(q, "B")] = _state(swaps[q], gold, 0.5)
        else:
            ids[q] = ["nat"]
            table[(q, "nat")] = _state(first_pass.docs[q], gold, 1.0)
    return table, ids


# ---- schedule and negatives -------------------------------------------------
def schedule_rows(seed: int, qids: list[str], state_ids: dict[str, list[str]],
                  epochs: int = EPOCHS) -> list[dict]:
    """Question order of every epoch, from the seed alone."""
    n = len(qids)
    rng = np.random.default_rng(seed)
    rows = []
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n)
        for pos, idx in enumerate(perm.tolist()):
            q = qids[idx]
            rows.append({"epoch": epoch, "batch": pos // EFFECTIVE_BATCH, "qid": q,
                         "state_ids": state_ids[q]})
    return rows


def content_equivalents(states: dict, content_hash) -> dict[int, list[int]]:
    """Gold document -> every document with the same text."""
    gold = sorted({int(d) for st in states.values() for d in st["gold"]})
    wanted = {content_hash[d] for d in gold}
    by_hash: dict[object, list[int]] = defaultdict(list)
    for doc, h in enumerate(content_hash):
        if h in wanted:
            by_hash[h].append(int(doc))
    return {d: by_hash[content_hash[d]] for d in gold}


def exclusion_set(state: dict, equivalents: dict | None = None) -> set[int]:
    """Documents that are never a negative of this state."""
    excl = {int(d) for d in state["gold"]}
    if equivalents:
        for d in list(excl):
            excl.update(int(x) for x in equivalents.get(d, ()))
    return excl


def false_positives(searcher, keys: list[tuple], z0: np.ndarray,
                    states: dict) -> dict[tuple, list[int]]:
    """Top documents of the uncalibrated query that are neither gold nor in C0."""
    exclude = [np.array(sorted(set(states[k]["gold"]) | set(states[k]["c0"])),
                        dtype=np.int64) for k in keys]
    found = searcher.topk_docs(z0, QUOTAS["false_positive"], exclude=exclude)
    return {k: [int(d) for d in docs] for k, (docs, _scores) in zip(keys, found)}


def build_negatives(states: dict, schedule: list[dict], false_pos: dict, *,
                    n_docs: int, seed: int,
                    equivalents: dict | None = None) -> list[dict]:
    """48 negatives for every (epoch, state), fixed before training."""
    rng = np.random.default_rng([seed, 1])
    excl = {k: exclusion_set(st, equivalents) for k, st in states.items()}

    def random_outside(forbidden: set, k: int) -> list[int]:
        out: list[int] = []
        tries = 0
        while len(out) < k:
            for c in rng.integers(0, n_docs, size=4 * max(k, 2)).tolist():
                if c not in forbidden:
                    out.append(int(c))
                    forbidden.add(int(c))
                    if len(out) == k:
                        break
            tries += 1
            if tries > 1000:
                raise RuntimeError("corpus exhausted while sampling negatives")
        return out

    by_batch: dict[tuple, list[dict]] = {}
    order: list[tuple] = []
    for r in schedule:
        key = (r["epoch"], r["batch"])
        if key not in by_batch:
            by_batch[key] = []
            order.append(key)
        by_batch[key].append(r)

    rows = []
    for key in order:
        units = by_batch[key]
        batch_missing = {u["qid"]: {m for sid in u["state_ids"]
                                    for m in states[(u["qid"], sid)]["missing"]}
                         for u in units}
        for u in units:
            for sid in u["state_ids"]:
                q = u["qid"]
                st = states[(q, sid)]
                ex = excl[(q, sid)]
                forbidden_always = ex | set(st["missing"])
                neg: list[int] = []
                seen: set[int] = set()

                def add(cands) -> int:
                    n0 = len(neg)
                    for c in cands:
                        c = int(c)
                        if (c not in forbidden_always and c not in seen
                                and len(neg) < N_NEGATIVES):
                            neg.append(c)
                            seen.add(c)
                    return len(neg) - n0

                c0_docs = st["c0"]
                n_c0 = add([d for d in c0_docs if d not in ex][:QUOTAS["c0"]])
                n_rand = add(random_outside(set(ex) | set(c0_docs) | set(seen),
                                            QUOTAS["random"]))
                n_fp = add([d for d in false_pos.get((q, sid), [])
                            if int(d) not in ex][:QUOTAS["false_positive"]])
                others = sorted({m for q2, ms in batch_missing.items() if q2 != q
                                 for m in ms
                                 if m not in forbidden_always and m not in seen})
                k_ib = min(QUOTAS["in_batch"], len(others), N_NEGATIVES - len(neg))
                n_ib = 0
                if k_ib > 0:
                    pick = rng.choice(len(others), size=k_ib, replace=False)
                    n_ib = add([others[i] for i in sorted(pick.tolist())])
                n_top = 0
                if len(neg) < N_NEGATIVES:
                    n_top = add(random_outside(set(ex) | set(c0_docs) | set(seen),
                                               N_NEGATIVES - len(neg)))
                if len(neg) != N_NEGATIVES or len(set(neg)) != N_NEGATIVES:
                    raise RuntimeError(f"{q}: built {len(set(neg))} distinct negatives")
                if set(neg) & ex:
                    raise RuntimeError(f"{q}: a gold document became a negative")
                rows.append({"epoch": key[0], "qid": q, "state_id": sid,
                             "negatives": np.array(neg, dtype=np.int64),
                             "n_c0": n_c0, "n_random": n_rand,
                             "n_false_positive": n_fp, "n_in_batch": n_ib,
                             "n_top_up": n_top})
    return rows


# ---- loss -------------------------------------------------------------------
def question_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor,
                  tau: float = TAU) -> torch.Tensor:
    """Multi-positive InfoNCE of one state, averaged over its positives."""
    n_pos = pos_scores.shape[0]
    if n_pos == 0:
        raise ValueError("a state without a missing gold document has no loss")
    if neg_scores.shape[0] != N_NEGATIVES:
        raise ValueError(f"{neg_scores.shape[0]} negatives, expected {N_NEGATIVES}")
    pos = pos_scores / tau
    neg = neg_scores / tau
    stacked = torch.cat([pos.unsqueeze(1), neg.unsqueeze(0).expand(n_pos, -1)], dim=1)
    return -(pos - torch.logsumexp(stacked, dim=1)).mean()


def doc_scorer(index, doc_start: np.ndarray, device: str):
    """``score(z [R, 768], docs [X]) -> [R, X]``: best-sentence similarity."""

    def score(z: torch.Tensor, docs) -> torch.Tensor:
        docs = np.asarray(docs, dtype=np.int64)
        lens = [int(doc_start[d + 1] - doc_start[d]) for d in docs.tolist()]
        if min(lens) <= 0:
            bad = [int(d) for d, n in zip(docs.tolist(), lens) if n <= 0]
            raise RuntimeError(f"documents {bad[:4]} have no sentences")
        width = max(lens)
        idx = np.zeros((len(docs), width), dtype=np.int64)
        mask = np.zeros((len(docs), width), dtype=bool)
        for i, (d, n) in enumerate(zip(docs.tolist(), lens)):
            s0 = int(doc_start[d])
            idx[i, :n] = np.arange(s0, s0 + n)
            mask[i, :n] = True
        flat, used = idx.reshape(-1), mask.reshape(-1)
        uniq, inv = np.unique(flat[used], return_inverse=True)
        emb = np.zeros((len(flat), EMB_DIM), dtype=np.float32)
        emb[used] = index.gather(uniq)[inv]
        emb = torch.from_numpy(emb.reshape(len(docs), width, -1)).to(device)
        sc = torch.einsum("rd,xsd->rxs", z, emb)
        sc = sc.masked_fill(~torch.from_numpy(mask).to(device).unsqueeze(0),
                            float("-inf"))
        return sc.max(dim=2).values

    return score


def one_cycle(opt: torch.optim.Optimizer, total_steps: int):
    return torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=MAX_LR, total_steps=total_steps, pct_start=PCT_START,
        anneal_strategy="cos", cycle_momentum=False, div_factor=25,
        final_div_factor=1e4)


# ---- validation metrics -----------------------------------------------------
def _calibrate(model: Calibrator, z0: np.ndarray, device: str) -> np.ndarray:
    out = []
    with torch.no_grad():
        for a in range(0, len(z0), _EVAL_BATCH):
            zb = torch.from_numpy(np.ascontiguousarray(z0[a:a + _EVAL_BATCH]))
            out.append(model(zb.to(device)).cpu().numpy())
    return np.concatenate(out)


class Em70Eval:
    """Share of validation questions whose gold set is inside C0 and C1."""

    name = "validation_em70"

    def __init__(self, searcher, qids: list[str], z0: np.ndarray, c0: dict,
                 gold: dict, k1: int, device: str):
        self.searcher, self.qids, self.z0 = searcher, qids, z0
        self.c0, self.gold, self.k1, self.device = c0, gold, k1, device

    def __call__(self, model: Calibrator) -> float:
        found = self.searcher.topk_docs(_calibrate(model, self.z0, self.device),
                                        self.k1, exclude=[self.c0[q] for q in self.qids])
        hits = 0
        for q, (docs, _scores) in zip(self.qids, found):
            union = set(self.c0[q].tolist()) | set(docs.tolist())
            hits += int(set(self.gold[q]) <= union)
        return hits / len(self.qids)


def exact_doc_scores(index, corpus, vec: np.ndarray, docs) -> np.ndarray:
    """Best-sentence similarity of each document to one query vector."""
    rows = [corpus.doc_rows(int(d)) for d in docs]
    sims = index.gather(np.concatenate(rows)) @ vec
    out, off = [], 0
    for r in rows:
        assert len(r) > 0
        out.append(float(sims[off:off + len(r)].max()))
        off += len(r)
    return np.array(out, dtype=np.float32)


def build_s12(c0_doc, c0_score, c1_doc, c1_qscore, k: int = S12_K) -> list[int]:
    """A ``k``-document selection from C0 and C1.

    The first document of C1 is always kept. The other places go to the
    documents of C0 and the rest of C1 with the highest similarity to the
    question; ties go to the smaller document index.
    """
    if len(c1_doc) >= 1:
        reserve = int(c1_doc[0])
        rest = [(float(s), int(d)) for d, s in zip(c0_doc, c0_score)] + \
               [(float(s), int(d)) for d, s in zip(c1_doc[1:], c1_qscore[1:])]
        n_rest = k - 1
    else:
        reserve = None
        rest = [(float(s), int(d)) for d, s in zip(c0_doc, c0_score)]
        n_rest = k
    rest.sort(key=lambda t: (-t[0], t[1]))
    s12 = ([] if reserve is None else [reserve]) + [d for _, d in rest[:n_rest]]
    assert len(s12) == len(set(s12)) == k
    return s12


class Em12Eval:
    """Share of validation questions whose gold set is inside ``build_s12``."""

    name = "validation_em12"

    def __init__(self, retriever, first_pass: FirstPass, qids: list[str],
                 z0: np.ndarray, gold: dict, k1: int):
        self.rt, self.fp, self.qids, self.z0 = retriever, first_pass, qids, z0
        self.gold, self.k1 = gold, k1
        self.c0_scores = {q: self._scores(q, first_pass.docs[q]) for q in qids}
        self._cache: dict[tuple, float] = {}

    def _scores(self, qid: str, docs) -> np.ndarray:
        return exact_doc_scores(self.rt.index, self.rt.corpus, self.fp.vector(qid), docs)

    def _question_scores(self, qid: str, docs: np.ndarray) -> np.ndarray:
        new = [int(d) for d in docs if (qid, int(d)) not in self._cache]
        if new:
            for d, s in zip(new, self._scores(qid, np.array(new, dtype=np.int64))):
                self._cache[(qid, d)] = float(s)
        return np.array([self._cache[(qid, int(d))] for d in docs], dtype=np.float32)

    def __call__(self, model: Calibrator) -> float:
        found = self.rt.searcher.topk_docs(
            _calibrate(model, self.z0, self.rt.device), self.k1,
            exclude=[self.fp.docs[q] for q in self.qids])
        hits = 0
        for q, (docs, _scores) in zip(self.qids, found):
            s12 = build_s12(self.fp.docs[q], self.c0_scores[q], docs,
                            self._question_scores(q, docs))
            hits += int(set(self.gold[q]) <= set(s12))
        return hits / len(self.qids)


# ---- the trainer ------------------------------------------------------------
class CalibratorTrainer:
    """One training run. ``z0`` holds one row per state, in the order of ``keys``."""

    def __init__(self, seed: int, states: dict, keys: list[tuple], z0: np.ndarray,
                 schedule: list[dict], negatives: list[dict], score_docs, evaluate,
                 device: str, epochs: int = EPOCHS):
        self.seed, self.states, self.device, self.epochs = seed, states, device, epochs
        self.row_of = {k: i for i, k in enumerate(keys)}
        self.z0 = torch.from_numpy(np.asarray(z0, dtype=np.float32))
        self.negatives = {(r["epoch"], r["qid"], r["state_id"]): r["negatives"]
                          for r in negatives}
        self.score_docs, self.evaluate = score_docs, evaluate
        self.by_epoch: dict[int, list[dict]] = {}
        for r in schedule:
            self.by_epoch.setdefault(r["epoch"], []).append(r)

        torch.manual_seed(seed)
        self.model = Calibrator()
        self.model.to(device).float()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=MAX_LR,
                                     weight_decay=WEIGHT_DECAY)
        self.total_steps = epochs * math.ceil(len(self.by_epoch[1]) / EFFECTIVE_BATCH)
        self.sched = one_cycle(self.opt, self.total_steps)
        self.curve: list[dict] = []
        self.best = {"epoch": None, "value": None, "alpha": None}
        self.start_epoch = 1

    def unit_losses(self, epoch: int, units: list[dict]) -> list[torch.Tensor]:
        """One loss per question; a question with two states averages them."""
        keys = [(u["qid"], sid) for u in units for sid in u["state_ids"]]
        rows = torch.tensor([self.row_of[k] for k in keys], dtype=torch.long)
        z = self.model(self.z0[rows].to(self.device))
        state_loss = []
        for i, key in enumerate(keys):
            pos = np.asarray(self.states[key]["missing"], dtype=np.int64)
            docs = np.concatenate([pos, self.negatives[(epoch, *key)]])
            scores = self.score_docs(z[i:i + 1], docs)[0]
            state_loss.append(question_loss(scores[:len(pos)], scores[len(pos):]))
        out, i = [], 0
        for u in units:
            if len(u["state_ids"]) == 1:
                out.append(state_loss[i])
                i += 1
            else:
                out.append(0.5 * (state_loss[i] + state_loss[i + 1]))
                i += 2
        return out

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        units = self.by_epoch[epoch]
        total, n_seen = 0.0, 0
        for a in range(0, len(units), EFFECTIVE_BATCH):
            eb = units[a:a + EFFECTIVE_BATCH]
            n_eff = len(eb)
            self.opt.zero_grad(set_to_none=True)
            for b in range(0, n_eff, MICRO_BATCH):
                per_q = self.unit_losses(epoch, eb[b:b + MICRO_BATCH])
                loss = torch.stack(per_q).sum() / n_eff
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss in epoch {epoch}")
                loss.backward()
                total += float(torch.stack(per_q).detach().sum())
                n_seen += len(per_q)
            nn.utils.clip_grad_norm_(self.model.parameters(), GRAD_CLIP)
            self.opt.step()
            self.sched.step()
        return total / max(n_seen, 1)

    def save_state(self, epoch: int, path: Path) -> None:
        tmp = path.with_name(path.name + ".tmp")
        torch.save({"epoch": epoch, "model": self.model.state_dict(),
                    "opt": self.opt.state_dict(), "sched": self.sched.state_dict(),
                    "best": self.best, "curve": self.curve}, tmp)
        tmp.replace(path)

    def resume(self, path: Path) -> bool:
        """Continue after the last finished epoch of an interrupted run."""
        if not path.exists():
            return False
        st = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(st["model"])
        self.model.to(self.device)
        self.opt.load_state_dict(st["opt"])
        self.sched.load_state_dict(st["sched"])
        self.best, self.curve = st["best"], st["curve"]
        self.start_epoch = st["epoch"] + 1
        print(f"[calibrator] resuming at epoch {self.start_epoch}", flush=True)
        return True

    def train(self, weights: Path, state: Path) -> dict:
        """Train, keep the best epoch in ``weights`` and return the record."""
        for epoch in range(self.start_epoch, self.epochs + 1):
            t0 = time.time()
            train_loss = self.train_epoch(epoch)
            self.model.eval()
            value = self.evaluate(self.model)
            alpha = float(self.model.alpha.detach())
            self.curve.append({"epoch": epoch, "train_loss": train_loss,
                               "alpha": alpha, "lr": self.opt.param_groups[0]["lr"],
                               self.evaluate.name: value})
            print(f"[calibrator] seed {self.seed} epoch {epoch}/{self.epochs}: "
                  f"loss {train_loss:.4f}, alpha {alpha:.4f}, "
                  f"{self.evaluate.name} {value:.4f} ({time.time() - t0:.0f}s)",
                  flush=True)
            if self.best["value"] is None or value > self.best["value"]:
                self.best = {"epoch": epoch, "value": value, "alpha": alpha}
                save_weights(self.model, weights)
            self.save_state(epoch, state)
            for p in self.model.parameters():
                if not torch.isfinite(p).all():
                    raise RuntimeError(f"non-finite parameter after epoch {epoch}")
        return {"seed": self.seed, "epochs": self.epochs,
                "optimizer_updates": self.total_steps,
                "selected_epoch": self.best["epoch"],
                self.evaluate.name: self.best["value"], "alpha": self.best["alpha"],
                "curve": self.curve}


# ---- feedback vectors -------------------------------------------------------
def feedback_cache(path: Path, retriever, first_pass: FirstPass, selector, tokenizer,
                   items: list[tuple], recipe: str, k_doc: int = K_DOC) -> np.ndarray:
    """z0 of every ``(qid, C0)`` item with the frozen selector, cached in ``path``."""
    if path.exists():
        return np.load(path)
    z = np.empty((len(items), EMB_DIM), dtype=np.float32)
    if recipe == "natural":
        # Selection, packing and encoding of one question at a time, as at inference.
        system = LSFR(retriever, selector=selector, selector_tokenizer=tokenizer,
                      k_doc=k_doc)
        for i, (qid, c0) in enumerate(items):
            question = first_pass.questions[qid]
            rows = system.select(question, first_pass.vector(qid), [int(d) for d in c0])
            z[i], _ = retriever.feedback_vector(question, rows)
            if i and i % 2000 == 0:
                print(f"[calibrator] feedback vectors {i}/{len(items)}", flush=True)
    else:
        # Eight questions per selector batch; the packed query carries no query
        # instruction and the eight queries are encoded together.
        builder = WindowBuilder(tokenizer, retriever.corpus)
        selector.eval()
        for a in range(0, len(items), 8):
            batch = items[a:a + 8]
            questions = [first_pass.questions[qid] for qid, _ in batch]
            pools = [Pool(retriever.corpus, c0, k_doc) for _, c0 in batch]
            assert all(len(p) >= L_FEEDBACK for p in pools)
            with torch.inference_mode():
                scored = batch_logits(selector, builder, questions, pools,
                                      retriever.device)
            picked = [(question, by_score(lo.float().cpu().numpy(), pool, L_FEEDBACK))
                      for question, pool, lo in zip(questions, pools, scored)]
            z[a:a + len(batch)] = feedback_vectors(retriever, picked, instruction=False)
            if a % 4000 == 0:
                print(f"[calibrator] feedback vectors {a}/{len(items)}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, z)
    tmp.replace(path)
    return z


# ---- stage ------------------------------------------------------------------
def train_calibrator(retriever, first_pass: FirstPass, states: dict[str, dict],
                     seed: int, *, recipe: str = "natural", epochs: int = EPOCHS,
                     k_doc: int = K_DOC, k1: int = K1) -> dict:
    """Train the calibrator of one seed on top of the selector of the same seed."""
    if recipe not in RECIPES:
        raise ValueError(f"recipe must be one of {RECIPES}")
    dataset, key = retriever.dataset, retriever.encoder.key
    out = output_dir(key, dataset, seed)
    weights = out / "calibrator.safetensors"
    record = training_record(key, dataset, seed).get("calibrator")
    if record and record["recipe"] == recipe and weights.exists():
        print(f"[calibrator] {dataset}/{key} seed {seed}: already trained", flush=True)
        return record
    if not (out / "selector.safetensors").exists():
        raise FileNotFoundError(f"no selector in {out}; run the selector stage")
    val_qids = first_pass.qids["validation"]
    if not val_qids:
        raise RuntimeError("the dataset has no validation questions")

    set_determinism(seed)
    corpus, device = retriever.corpus, retriever.device
    tokenizer, selector = load_selector(out / "selector.safetensors", device)
    table, state_ids = training_states(states, first_pass, corpus, recipe, k_doc)
    keys = sorted(table)
    work = seed_dir(dataset, key, seed) / f"calibrator_{recipe}"
    tag = sha256_file(out / "selector.safetensors")[:12]     # ties the cache to the selector
    z_train = feedback_cache(work / f"train_z0.{tag}.npy", retriever, first_pass,
                             selector, tokenizer, [(q, table[(q, sid)]["c0"])
                                                   for q, sid in keys], recipe, k_doc)
    z_val = feedback_cache(work / f"validation_z0.{tag}.npy", retriever, first_pass,
                           selector, tokenizer, [(q, first_pass.docs[q])
                                                 for q in val_qids], recipe, k_doc)

    schedule = schedule_rows(seed, sorted(state_ids), state_ids, epochs)
    hashes = [corpus.text_sha256(d) for d in range(corpus.n_docs)]
    negatives = build_negatives(
        table, schedule, false_positives(retriever.searcher, keys, z_train, table),
        n_docs=corpus.n_docs, seed=seed,
        equivalents=content_equivalents(table, hashes))
    gold = {q: states[q]["gold"] for q in val_qids}
    if recipe == "natural":
        evaluate = Em70Eval(retriever.searcher, val_qids, z_val, first_pass.docs, gold,
                            k1, device)
    else:
        evaluate = Em12Eval(retriever, first_pass, val_qids, z_val, gold, k1)

    trainer = CalibratorTrainer(seed, table, keys, z_train, schedule, negatives,
                                doc_scorer(retriever.index, corpus.doc_start, device),
                                evaluate, device, epochs)
    state = work / f"state.{tag}.pt"
    trainer.resume(state)
    record = trainer.train(weights, state)
    sources = ("n_c0", "n_random", "n_false_positive", "n_in_batch", "n_top_up")
    record.update({
        "recipe": recipe, "n_train_questions": len(state_ids),
        "n_train_states": len(keys), "n_validation_questions": len(val_qids),
        "negatives_per_state": {s: float(np.mean([r[s] for r in negatives]))
                                for s in sources}})
    update_training_record(key, dataset, seed, "calibrator", record)
    state.unlink()
    return record
