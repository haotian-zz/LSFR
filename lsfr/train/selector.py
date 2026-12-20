"""Training of the sentence scorers.

Two models read the windows of ``lsfr.windows`` and score every pool sentence
of a question:

* the teacher, BERT-base, fits the probe labels with a binary cross-entropy
  whose positive class is weighted by (n - n_pos) / n_pos over all labels;
* the selector, TinyBERT, is distilled from it: per question, the KL divergence
  from the teacher's softmax over the pool to the selector's, at temperature 1.

Both train for 5 epochs on the train questions whose first pass misses gold,
16 questions per optimizer step (teacher: 2 questions x 8 accumulation steps
with gradient checkpointing; selector: 4 x 4). AdamW, learning rate 3e-5 for
the encoder and 1e-4 for the head, weight decay 0.01 except on biases and
LayerNorm, gradient clipping at 1.0, linear warm-up over the first 10% of the
updates and linear decay after. The head starts from N(0, 0.02).

After every epoch the model picks 3 sentences for each validation question with
an incomplete first pass, the packed query retrieves 20 documents outside C0
without a calibrator, and the mean share of missing gold documents recovered
(PR@20) decides the checkpoint: a later epoch replaces the kept one only
when it is strictly better.

  data/<dataset>/train/<encoder>/seed<S>/teacher.safetensors
  data/<dataset>/train/<encoder>/seed<S>/teacher_logits/shard_XXXXX.parquet
  outputs/train/<encoder>/<dataset>/seed<S>/selector.safetensors
  outputs/train/<encoder>/<dataset>/seed<S>/training.json
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import K1, K_DOC, L_FEEDBACK
from ..packer import pack
from ..pool import Pool
from ..rules import by_score
from ..selector import SentenceScorer, load_selector, load_tokenizer, pad_windows
from ..utils import read_json, set_determinism, write_json
from ..windows import WindowBuilder
from .first_pass import FirstPass, output_dir, seed_dir
from .labels import incomplete, load_labels

EPOCHS = 5
EFFECTIVE_BATCH = 16          # questions per optimizer step
ENCODER_LR, HEAD_LR, WEIGHT_DECAY = 3e-5, 1e-4, 0.01
GRAD_CLIP = 1.0
WARMUP = 0.10
# ``micro`` questions share one forward pass; 16 / micro passes are accumulated.
ARMS = {
    "teacher": {"micro": 2, "grad_checkpointing": True, "loss": "labels",
                "eval_batch": 4},
    "selector": {"micro": 4, "grad_checkpointing": False, "loss": "teacher",
                 "eval_batch": 8},
}
LOGITS_SCHEMA = pa.schema([("qid", pa.string()),
                           ("sentence_rows", pa.list_(pa.int64())),
                           ("logits", pa.list_(pa.float32()))])
_LOGITS_SHARD, _LOGITS_BATCH = 512, 4


# ---- pieces -----------------------------------------------------------------
def linear_warmup_decay(total_updates: int):
    """Learning-rate factor per update and the number of warm-up updates."""
    warmup = math.ceil(WARMUP * total_updates)

    def lam(step: int) -> float:
        if step < warmup:
            return step / max(1, warmup)
        return max(0.0, (total_updates - step) / max(1, total_updates - warmup))

    return lam, warmup


def make_optimizer(model: nn.Module) -> torch.optim.AdamW:
    enc_decay, enc_nodecay = [], []
    for name, p in model.encoder.named_parameters():
        if name.endswith("bias") or "LayerNorm" in name:
            enc_nodecay.append(p)
        else:
            enc_decay.append(p)
    return torch.optim.AdamW([
        {"params": enc_decay, "lr": ENCODER_LR, "weight_decay": WEIGHT_DECAY},
        {"params": enc_nodecay, "lr": ENCODER_LR, "weight_decay": 0.0},
        {"params": [model.head.weight], "lr": HEAD_LR, "weight_decay": WEIGHT_DECAY},
        {"params": [model.head.bias], "lr": HEAD_LR, "weight_decay": 0.0},
    ], betas=(0.9, 0.999), eps=1e-8)


def distillation_loss(logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
    """KL(teacher || selector) over the pool of one question, temperature 1."""
    log_ps = F.log_softmax(logits.float(), dim=0)
    log_pt = F.log_softmax(teacher_logits, dim=0)
    return (log_pt.exp() * (log_pt - log_ps)).sum()


def batch_logits(model: SentenceScorer, builder: WindowBuilder, questions: list[str],
                 pools: list[Pool], device: str) -> list[torch.Tensor]:
    """Logits of several pools from one padded batch of all their windows."""
    ids_all, tt_all, spans = [], [], []
    for question, pool in zip(questions, pools):
        ids, tt, markers = builder.build(question, pool)
        base = len(ids_all)
        ids_all.extend(ids)
        tt_all.extend(tt)
        spans.append([(base + w, p) for w, p in markers])
    ids, att, tt = pad_windows(ids_all, tt_all, builder.pad_id, device)
    hidden = model.window_hidden(ids, att, tt)
    return [model.logits_from_hidden(
                hidden, torch.tensor(markers, dtype=torch.long, device=device))
            for markers in spans]


def feedback_vectors(retriever, items: list[tuple[str, tuple]], *,
                     instruction: bool, batch_size: int = 128) -> np.ndarray:
    """Encode the packed queries of ``(question, sentence rows)`` items together."""
    enc, corpus = retriever.encoder, retriever.corpus
    prefix = enc.instruction if instruction else ""
    ids = [pack(enc.tokenizer, prefix + question,
                [corpus.sentence(int(r)) for r in rows]).input_ids
           for question, rows in items]
    vecs = enc.encode_ids(ids, batch_size=batch_size).numpy()
    return np.ascontiguousarray(vecs, dtype=np.float32)


def save_weights(model: nn.Module, path: Path) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    save_file({k: v.detach().cpu().contiguous()
               for k, v in model.state_dict().items()}, str(tmp))
    tmp.replace(path)


def training_record(encoder: str, dataset: str, seed: int) -> dict:
    """The contents of ``training.json``: one entry per trained part."""
    path = output_dir(encoder, dataset, seed) / "training.json"
    return read_json(path) if path.exists() else {}


def update_training_record(encoder: str, dataset: str, seed: int, part: str,
                           record: dict) -> None:
    full = training_record(encoder, dataset, seed)
    full[part] = record
    write_json(output_dir(encoder, dataset, seed) / "training.json", full)


# ---- the trainer ------------------------------------------------------------
class ScorerTrainer:
    """One training run of the teacher or of the selector."""

    def __init__(self, arm: str, seed: int, retriever, first_pass: FirstPass,
                 states: dict[str, dict], labels: dict[str, dict], pos_weight: float, *,
                 teacher_logits: dict | None = None, epochs: int = EPOCHS,
                 k_doc: int = K_DOC, k1: int = K1):
        set_determinism(seed)
        self.arm, self.seed, self.cfg = arm, seed, ARMS[arm]
        self.rt, self.fp, self.states = retriever, first_pass, states
        self.device = retriever.device
        self.labels, self.teacher_logits = labels, teacher_logits
        self.pos_weight = pos_weight
        self.epochs, self.k_doc, self.k1 = epochs, k_doc, k1
        self.train_qids = [q for q in incomplete(states, first_pass.qids["train"])
                           if q in labels]
        self.val_qids = incomplete(states, first_pass.qids["validation"])
        if not self.train_qids or not self.val_qids:
            raise RuntimeError(
                f"{len(self.train_qids)} train and {len(self.val_qids)} validation "
                "questions have an incomplete first pass; both are needed")

        self.model = SentenceScorer(arm)
        self.builder = WindowBuilder(load_tokenizer(arm), retriever.corpus)
        torch.manual_seed(seed)
        self.model.init_head()
        self.model.to(self.device).float()
        if self.cfg["grad_checkpointing"]:
            self.model.encoder.config.use_cache = False
            self.model.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})

        self.opt = make_optimizer(self.model)
        self.total_updates = epochs * math.ceil(len(self.train_qids) / EFFECTIVE_BATCH)
        lam, self.warmup = linear_warmup_decay(self.total_updates)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lam)
        self.bce = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(pos_weight, dtype=torch.float32,
                                    device=self.device), reduction="none")
        self.gen = torch.Generator().manual_seed(seed)    # epoch permutations
        self._pools: dict[str, Pool] = {}
        self._z0: dict[tuple, np.ndarray] = {}
        self.curve: list[dict] = []
        self.best = {"epoch": None, "value": -1.0}
        self.start_epoch = 1

    def pool(self, qid: str) -> Pool:
        p = self._pools.get(qid)
        if p is None:
            p = self._pools[qid] = Pool(self.rt.corpus, self.fp.docs[qid], self.k_doc)
        return p

    def logits(self, qids: list[str], train: bool) -> list[torch.Tensor]:
        questions = [self.fp.questions[q] for q in qids]
        pools = [self.pool(q) for q in qids]
        if train:
            self.model.train()
            return batch_logits(self.model, self.builder, questions, pools, self.device)
        self.model.eval()
        with torch.inference_mode():
            return [lo.clone() for lo in batch_logits(
                self.model, self.builder, questions, pools, self.device)]

    def question_loss(self, qid: str, logits: torch.Tensor) -> torch.Tensor:
        rows = self.pool(qid).rows
        if self.cfg["loss"] == "labels":
            lab = self.labels[qid]
            assert np.array_equal(lab["rows"], rows), f"{qid}: labels and pool differ"
            y = torch.from_numpy(lab["y"]).to(self.device)
            return self.bce(logits, y).mean()
        t_logits, t_rows = self.teacher_logits[qid]
        assert np.array_equal(t_rows, rows), f"{qid}: teacher logits and pool differ"
        return distillation_loss(logits, torch.from_numpy(t_logits).to(self.device))

    def train_batch(self, qids: list[str]) -> float:
        """One optimizer step over up to 16 questions; returns their mean loss."""
        n_eff, micro = len(qids), self.cfg["micro"]
        self.opt.zero_grad(set_to_none=True)
        total = 0.0
        for a in range(0, n_eff, micro):
            mb = qids[a:a + micro]
            per_q = [self.question_loss(q, lo)
                     for q, lo in zip(mb, self.logits(mb, train=True))]
            loss = torch.stack(per_q).sum() / n_eff
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at question {mb[0]}")
            loss.backward()
            total += float(loss.detach())
        nn.utils.clip_grad_norm_(self.model.parameters(), GRAD_CLIP)
        self.opt.step()
        self.sched.step()
        return total

    def validate(self) -> float:
        """PR@20 of the incomplete validation questions, calibrator off."""
        plan = []
        for a in range(0, len(self.val_qids), self.cfg["eval_batch"]):
            qb = self.val_qids[a:a + self.cfg["eval_batch"]]
            for qid, lo in zip(qb, self.logits(qb, train=False)):
                rows = by_score(lo.float().cpu().numpy(), self.pool(qid), L_FEEDBACK)
                plan.append((qid, tuple(int(r) for r in rows)))
        new = [k for k in dict.fromkeys(plan) if k not in self._z0]
        if new:
            # The validation query packs the question without the encoder's query
            # instruction, also for BGE.
            vecs = feedback_vectors(
                self.rt, [(self.fp.questions[q], rows) for q, rows in new],
                instruction=False)
            self._z0.update(zip(new, vecs))
        found = self.rt.searcher.topk_docs(
            np.stack([self._z0[k] for k in plan]), self.k1,
            exclude=[self.fp.docs[q] for q, _ in plan])
        shares = []
        for (qid, _), (docs, _scores) in zip(plan, found):
            missing = set(self.states[qid]["missing"])
            shares.append(len(missing & set(docs.tolist())) / len(missing))
        return float(np.mean(shares))

    # ---- resuming ------------------------------------------------------------
    def save_state(self, epoch: int, path: Path) -> None:
        tmp = path.with_name(path.name + ".tmp")
        torch.save({"epoch": epoch, "model": self.model.state_dict(),
                    "opt": self.opt.state_dict(), "sched": self.sched.state_dict(),
                    "gen": self.gen.get_state(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": (torch.cuda.get_rng_state_all()
                                 if torch.cuda.is_available() else None),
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
        self.gen.set_state(st["gen"])
        torch.set_rng_state(st["torch_rng"])
        if st["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        self.best, self.curve = st["best"], st["curve"]
        self.start_epoch = st["epoch"] + 1
        print(f"[{self.arm}] resuming at epoch {self.start_epoch}", flush=True)
        return True

    # ---- the loop ------------------------------------------------------------
    def train(self, weights: Path, state: Path) -> dict:
        """Train, keep the best epoch in ``weights`` and return the record."""
        if not self.curve:
            # The untrained model is scored for reference; it is never kept.
            self.curve.append({"epoch": 0, "validation_pr20": self.validate()})
        n = len(self.train_qids)
        for epoch in range(self.start_epoch, self.epochs + 1):
            t0 = time.time()
            perm = torch.randperm(n, generator=self.gen)
            total = 0.0
            for a in range(0, n, EFFECTIVE_BATCH):
                qb = [self.train_qids[int(i)] for i in perm[a:a + EFFECTIVE_BATCH]]
                total += self.train_batch(qb) * len(qb)
            value = self.validate()
            self.curve.append({"epoch": epoch, "train_loss": total / n,
                               "validation_pr20": value,
                               "lr": self.opt.param_groups[0]["lr"]})
            print(f"[{self.arm}] seed {self.seed} epoch {epoch}/{self.epochs}: "
                  f"loss {total / n:.4f}, validation PR@20 {value:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if value > self.best["value"]:
                self.best = {"epoch": epoch, "value": value}
                save_weights(self.model, weights)
            self.save_state(epoch, state)
            for p in self.model.parameters():
                if not torch.isfinite(p).all():
                    raise RuntimeError(f"non-finite parameter after epoch {epoch}")
        return {"seed": self.seed, "epochs": self.epochs,
                "n_train_questions": n, "n_validation_questions": len(self.val_qids),
                "positive_weight": self.pos_weight,
                "optimizer_updates": self.total_updates, "warmup_updates": self.warmup,
                "selected_epoch": self.best["epoch"],
                "validation_pr20": self.best["value"], "curve": self.curve}


# ---- teacher logits ---------------------------------------------------------
def cache_teacher_logits(retriever, first_pass: FirstPass, states: dict[str, dict],
                         seed: int, weights: Path, out: Path,
                         k_doc: int = K_DOC) -> None:
    """Score the pool of every incomplete train question with the kept teacher."""
    qids = incomplete(states, first_pass.qids["train"])
    shards = [qids[a:a + _LOGITS_SHARD] for a in range(0, len(qids), _LOGITS_SHARD)]
    paths = [out / f"shard_{si:05d}.parquet" for si in range(len(shards))]
    if all(p.exists() for p in paths):
        return
    set_determinism(seed)
    tokenizer, model = load_selector(weights, retriever.device, kind="teacher")
    builder = WindowBuilder(tokenizer, retriever.corpus)
    out.mkdir(parents=True, exist_ok=True)
    for si, (shard, path) in enumerate(zip(shards, paths)):
        if path.exists():
            continue
        rows = []
        for a in range(0, len(shard), _LOGITS_BATCH):
            qb = shard[a:a + _LOGITS_BATCH]
            pools = [Pool(retriever.corpus, first_pass.docs[q], k_doc) for q in qb]
            with torch.inference_mode():
                scored = batch_logits(model, builder,
                                      [first_pass.questions[q] for q in qb], pools,
                                      retriever.device)
            for qid, pool, lo in zip(qb, pools, scored):
                rows.append({"qid": qid, "sentence_rows": pool.rows.tolist(),
                             "logits": lo.float().cpu().numpy().tolist()})
        tmp = path.with_name(path.name + ".tmp")
        pq.write_table(pa.Table.from_pylist(rows, schema=LOGITS_SCHEMA), tmp)
        tmp.replace(path)
        print(f"[teacher] seed {seed}: logits shard {si + 1}/{len(shards)}", flush=True)


def load_teacher_logits(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """``qid -> (logits float32 [J], sentence rows int64 [J])``."""
    out = {}
    for p in sorted(Path(path).glob("shard_*.parquet")):
        for r in pq.read_table(p).to_pylist():
            out[r["qid"]] = (np.array(r["logits"], dtype=np.float32),
                             np.array(r["sentence_rows"], dtype=np.int64))
    if not out:
        raise FileNotFoundError(f"no teacher logits under {path}; run the teacher stage")
    return out


# ---- stages -----------------------------------------------------------------
def _train_arm(arm: str, retriever, first_pass: FirstPass, states: dict[str, dict],
               seed: int, weights: Path, *, epochs: int, k_doc: int, k1: int) -> dict:
    dataset, key = retriever.dataset, retriever.encoder.key
    record = training_record(key, dataset, seed).get(arm)
    if record and weights.exists():
        print(f"[{arm}] {dataset}/{key} seed {seed}: already trained", flush=True)
        return record
    labels, pos_weight = load_labels(dataset, key)
    teacher_logits = None
    if ARMS[arm]["loss"] == "teacher":
        teacher_logits = load_teacher_logits(
            seed_dir(dataset, key, seed) / "teacher_logits")
    trainer = ScorerTrainer(arm, seed, retriever, first_pass, states, labels,
                            pos_weight, teacher_logits=teacher_logits, epochs=epochs,
                            k_doc=k_doc, k1=k1)
    state = seed_dir(dataset, key, seed) / f"{arm}_state.pt"
    state.parent.mkdir(parents=True, exist_ok=True)
    trainer.resume(state)
    record = trainer.train(weights, state)
    update_training_record(key, dataset, seed, arm, record)
    state.unlink()
    return record


def train_teacher(retriever, first_pass: FirstPass, states: dict[str, dict], seed: int,
                  *, epochs: int = EPOCHS, k_doc: int = K_DOC, k1: int = K1) -> dict:
    """Train the teacher, then cache its logits for the selector."""
    work = seed_dir(retriever.dataset, retriever.encoder.key, seed)
    weights = work / "teacher.safetensors"
    record = _train_arm("teacher", retriever, first_pass, states, seed, weights,
                        epochs=epochs, k_doc=k_doc, k1=k1)
    cache_teacher_logits(retriever, first_pass, states, seed, weights,
                         work / "teacher_logits", k_doc)
    return record


def train_selector(retriever, first_pass: FirstPass, states: dict[str, dict], seed: int,
                   *, epochs: int = EPOCHS, k_doc: int = K_DOC, k1: int = K1) -> dict:
    """Distil the selector from the cached teacher logits."""
    weights = output_dir(retriever.encoder.key, retriever.dataset,
                         seed) / "selector.safetensors"
    return _train_arm("selector", retriever, first_pass, states, seed, weights,
                      epochs=epochs, k_doc=k_doc, k1=k1)
