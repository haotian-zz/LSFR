"""Feedback text packing.

The second-pass query is the question followed by the selected sentences,
encoded as one sequence of at most 384 tokens (special tokens included). The
sequence is assembled at token level:

* the question is always kept whole;
* the sentences share the remaining budget. When they do not fit, the overflow
  is removed from the right end of each sentence in proportion to its length
  (largest-remainder rounding, earlier sentence first on ties), and every
  sentence keeps at least one token;
* the pieces are concatenated without a separator and wrapped in one
  [CLS] ... [SEP] pair.

For BGE the question passed in already starts with the query instruction.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import FEEDBACK_MAX_LEN
from .utils import sha256_bytes


class PackingError(RuntimeError):
    pass


def proportional_deletions(lengths: list[int], overflow: int) -> list[int]:
    """Tokens to remove from each sentence so that ``overflow`` tokens go in total."""
    n = len(lengths)
    assert overflow >= 0
    if overflow == 0:
        return [0] * n
    cap = [length - 1 for length in lengths]      # most that can go from each sentence
    if overflow > sum(cap):
        raise PackingError(f"cannot delete {overflow} tokens: capacity {sum(cap)}")
    deletions = [0] * n
    active = [i for i in range(n) if cap[i] > 0]
    remaining = overflow
    while remaining > 0:
        total_len = sum(lengths[i] for i in active)
        quota = {i: remaining * lengths[i] / total_len for i in active}
        add = {i: min(int(quota[i]), cap[i] - deletions[i]) for i in active}
        rest = remaining - sum(add.values())
        # largest remainder first, earlier sentence on ties; one token each
        order = sorted(active, key=lambda i: (-(quota[i] - int(quota[i])), i))
        for i in order:
            if rest == 0:
                break
            if deletions[i] + add[i] < cap[i]:
                add[i] += 1
                rest -= 1
        for i in active:
            deletions[i] += add[i]
        remaining = overflow - sum(deletions)
        active = [i for i in range(n) if deletions[i] < cap[i]]
        if remaining > 0 and not active:
            raise PackingError("reallocation exhausted")
    assert sum(deletions) == overflow
    return deletions


@dataclass
class PackedInput:
    input_ids: list[int]
    question_tokens: int
    sentence_tokens: list[int]         # before truncation
    sentence_tokens_kept: list[int]
    input_ids_sha256: str


def _finish(tokenizer, q_ids, kept_ids, lens) -> PackedInput:
    body = list(q_ids)
    for ids in kept_ids:
        body.extend(ids)
    input_ids = [tokenizer.cls_token_id] + body + [tokenizer.sep_token_id]
    assert len(input_ids) <= FEEDBACK_MAX_LEN
    assert input_ids[1:1 + len(q_ids)] == q_ids, "the question must stay intact"
    digest = sha256_bytes(b",".join(str(t).encode() for t in input_ids))
    return PackedInput(input_ids, len(q_ids), lens, [len(x) for x in kept_ids], digest)


def pack(tokenizer, question: str, sentences: list[str]) -> PackedInput:
    """Pack a question with zero or more feedback sentences."""
    for s in sentences:
        if not s:
            raise PackingError("empty feedback sentence")
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    s_ids = [tokenizer.encode(s, add_special_tokens=False) for s in sentences]
    k = len(s_ids)
    budget = FEEDBACK_MAX_LEN - 2 - len(q_ids)
    if budget < k:
        raise PackingError(f"{budget} tokens left for {k} sentences")
    lens = [len(x) for x in s_ids]
    assert all(length >= 1 for length in lens)
    deletions = proportional_deletions(lens, max(0, sum(lens) - budget))
    kept = [ids[:length - d] for ids, length, d in zip(s_ids, lens, deletions)]
    assert sum(len(x) for x in kept) <= budget
    return _finish(tokenizer, q_ids, kept, lens)
