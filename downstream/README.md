# Downstream evaluation and latency

This package takes the candidates of a retrieval run, reranks them with a frozen cross-encoder, gives the top 10 documents to a frozen reader, and scores the answers. It backs Table 4 of the paper and the downstream tables of the appendix. The latency measurements of Table 1 and of the appendix are in `lsfr/timing.py` and `downstream/timing.py`, and the paired bootstrap behind every interval is in `lsfr/bootstrap.py`.

## Status

The numbers in `results/` come from the runs of the paper. From this tree we ran the reranker and the window scores on MuSiQue. EM@10 of Top-70 and of LSFR with each of the three seeds equals the stored value (`results/table4_downstream.json`; the LSFR rows use `--calibrator counterfactual`, see below). `lsfr.timing` ran on the same data. The reader was not re-run; `tests/test_downstream.py` covers its prompt, the cleaning of its predictions and the answer scores.

## Models

| Role | Model | Revision | Settings |
|---|---|---|---|
| Reranker | `BAAI/bge-reranker-base` | `2cfc18c9415c912f9d8155881c133215df768a70` | FP16, 512 tokens, batch 128, only the passage is truncated |
| Reader | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | bfloat16, greedy, at most 64 new tokens, context 8,192 tokens |

The reranker sees the pair (question, `title: text`), where the text is the document's sentences joined by spaces.

## Environment

Reranking, scoring and the bootstrap run in the main environment (`requirements.txt`, or the Docker image).

The reader ran under vLLM 0.34.0 in a separate Python 3.12 environment, because vLLM pins its own torch:

```
python3.12 -m venv .venv-reader
.venv-reader/bin/pip install vllm==0.34.0 pyarrow
```

Run `python -m downstream read` with that interpreter from the repository root. It reads the prepared dataset (`data/<dataset>/`) for the questions and document texts, and the score file written by `rerank`.

`--backend transformers` generates with Hugging Face `generate` instead, one prompt at a time, greedy. It runs in the main environment and is slow. The paper did not use it, and its answers can differ from vLLM's on some questions.

## Commands

Candidates come from the retrieval commands of the main package:

```
python -m lsfr retrieve --dataset hotpotqa --encoder bge --seed 42 --calibrator counterfactual
python -m lsfr one-pass --dataset hotpotqa --encoder bge
```

The downstream tables of the paper evaluate LSFR (BGE) with the calibrators of the earlier recipe, which is what `--calibrator counterfactual` loads; the run directory is then `selector_seed42_counterfactual`. Without the flag the calibrator of the main results is used; the three-seed mean of EM@70 then differs by at most 0.16 points (`results/appendix_calibration.json`).

Each writes a `candidates.jsonl` with one row per question (`qid`, `c0`, `c1`). The one-pass control stores documents 1 to 50 as `c0` and 51 to 70 as `c1`.

```
RUN=outputs/hotpotqa/bge/dev/selector_seed42_counterfactual

# 1. reranker logits for every document in C0 or C1
python -m downstream rerank --dataset hotpotqa --candidates $RUN/candidates.jsonl

# 2. reading windows, prompts and answers (reader environment)
python -m downstream read --dataset hotpotqa --candidates $RUN/candidates.jsonl \
    --rule protected --k 10

# 3. scores (the only step that reads gold documents and gold answers)
python -m downstream score --dataset hotpotqa --candidates $RUN/candidates.jsonl \
    --rule protected --k 10

# or the three steps in one process, when vLLM is installed next to the main packages
python -m downstream all --dataset hotpotqa --candidates $RUN/candidates.jsonl \
    --rule protected --k 10
```

Other options:

- `--c0-only` reads the same run from its first 50 documents alone ("First 50 documents" in the appendix). Outputs go to `downstream_c0/`; the reranker scores are shared with the full run.
- `--scores FILE` names the score file. `rerank` accepts several candidate files and scores the union of their documents once, which is how the systems that share a first pass were scored for the paper.
- `--reuse FILE` copies logits from an earlier score file instead of computing them again.
- `--questions timing` (for `score`) restricts the scores to the 200 timing questions, as in the table of native agent runs.
- `--limit N` (for `read`) reads the first N questions only.
- A candidate row may hold a single list `docs` instead of `c0` and `c1`. This is the form of the pool an LLM agent keeps under its own stopping rule. Such a row has no second pass, so both rules reduce to `pure`.

## Window rules

`--rule protected` is the rule of Table 4 and of the full downstream table. For a window of K documents it takes the K - 2 documents of C0 with the highest logits and the 2 documents of C1 with the highest logits, and orders the K documents by logit.

`--rule pure` takes the K documents with the highest logits from C0 and C1 together. The native-run table and the end-to-end latency use it.

Two documents with the same logit keep their order in the candidate list, C0 before C1. If C1 is empty, both rules return the top K of C0. If C0 has fewer than K - 2 documents or C1 fewer than 2, the window is shorter than K.

## Reader prompt

One user turn, formatted with the model's chat template and no system message:

```
Answer the question using the documents below. Reply with only the answer as a short phrase, with no explanation.

Document [1] (Title: <title>) <text>
...
Document [10] (Title: <title>) <text>

Question: <question>
Answer:
```

Documents appear in window order. Each text is cut to its first 200 whitespace-separated words. The prediction is the first line of the generated text, without a leading `Answer:` and without one trailing period.

## Scoring

Answer EM and F1 use the SQuAD normalisation (lower case, no punctuation, no articles, single spaces). F1 is token-level; when either side normalises to `yes`, `no` or `noanswer`, it is 1 for an exact match and 0 otherwise. A question's score is the maximum over its gold answers:

| Dataset | Gold answers |
|---|---|
| HotpotQA | the single `answer` |
| 2WikiMultiHopQA | the single `answer` (the alias file of the dataset is not used) |
| MuSiQue | `answer` and every entry of `answer_aliases` |

`lsfr.data.prepare.load_answers` returns exactly these lists.

The window metrics are EM@K and Recall@K for K in {5, 10, 20}, NDCG@20 and MRR@20, computed on the window that the rule produces for each K. EM@10 is the fraction of questions whose 10-document window holds every gold document.

For systems with three seeds, run the three steps per seed and average the three `metrics` files; the paper reports that mean.

## Output files

All under `<run>/downstream/` (or `downstream_c0/`), where `<run>` is the directory of the candidate file. `<tag>` is `<rule>.k<k>`, for example `protected.k10`.

| File | Content |
|---|---|
| `rerank.jsonl` | one row per question: `qid`, `docs` (C0 then C1) and `scores`, the reranker logit of each document |
| `prompts.<tag>.jsonl` | one row per question: `pid` (hash of the question id and the window), `qid`, `docs` (the window, in order), `user` (the prompt text) |
| `answers.<tag>.jsonl` | one row per prompt: `pid`, `qid`, `raw` (generated text), `pred` (cleaned prediction), token counts, `backend` |
| `metrics.<tag>.json` | means over the questions, overall and by first-pass state (`by_state`) and, for MuSiQue, by hop count (`by_hop`); `n_missing_predictions` counts prompts without an answer |
| `per_question.<tag>.jsonl` | one row per question: `qid`, `state`, the window metrics, `answer_em`, `answer_f1` |

`rerank` and `read` resume from their output file. Delete the file to start again. With `--questions timing` the last two files carry the suffix `.timing`.

## Paired contrasts

```
python -m downstream contrast --dataset hotpotqa --metric answer_f1 --by-state \
    --a outputs/hotpotqa/bge/dev/selector_seed{13,42,87}_counterfactual/downstream/per_question.protected.k10.jsonl \
    --b outputs/hotpotqa/bge/dev/one_pass/downstream/per_question.protected.k10.jsonl
```

This is the contrast of the by-state table in the appendix. Per-question values are averaged over the files on each side. Gold-document components are then resampled 10,000 times with seed 42, and the interval is the 2.5th to 97.5th percentile of the difference. `--by-state` repeats the contrast inside each first-pass state of system B. `--family-size m` adds a Bonferroni interval for m contrasts.

`python -m lsfr.bootstrap` does the same for retrieval metrics (`--metric em70`, on the `per_question.jsonl` of a retrieval run). Its `--two-layer` flag also resamples the three training seeds, and `--separate-seed-stream` draws the seeds from a second generator, as the contrasts between calibrator variants did. The module docstring describes the generators.

## Latency

```
python -m lsfr.timing --dataset hotpotqa --encoder bge --seed 42
python -m downstream.timing --dataset hotpotqa --encoder bge --seed 42
```

Both time 200 development questions after 20 warm-up questions, one question at a time, three times over. The 220 question ids per dataset are stored in `lsfr/timing_questions.json`. The original runs picked them by sorting the development questions by a salted hash of their ids. For a dataset without a stored list, the code applies the same rule with the salt `lsfr-timing`.

`lsfr.timing` measures retrieval only, for the one-pass control and for LSFR, with three clocks:

- full request: from the question text to the candidates C, with the GPU synchronised at the two ends only. Table 1 reports this latency.
- feedback construction: from the start of sentence selection to the end of calibration, without either index search.
- stages: every stage synchronised and timed separately. The synchronisation adds time, so these values are a breakdown and do not sum to the full request.

Each repeat is summarised by its mean, median and 95th percentile, and the three summaries are averaged. The timed path calls the same methods as `LSFR.retrieve`, and every timed request is checked against the C0 and C1 that `LSFR.retrieve` returns. The output also has the peak GPU memory of the process as torch reports it and the memory in use on the device.

`downstream.timing` measures one request from the question text to the cleaned answer: retrieval, reranking of the 70 documents, the top-10 window (`pure` rule) and generation, all in one process. The reader is loaded with 55% of the GPU memory and without prefix caching. Per-question times are averaged over the three repeats before the mean, median and 95th percentile are taken.

The paper's timings ran on one NVIDIA L40S, with the process pinned to eight CPU cores (`taskset -c 0-7`) and the thread counts of the numerical libraries set to 8. Timings from other hardware are not comparable with the paper's.

## Differences from the runs in the paper

- FP16 logits depend slightly on which passages share a batch. The paper scored the union of the documents of several systems per question, so logits computed from one candidate file can differ from the paper's in the last bits, and a window can change where two documents are almost tied.
- The paper's peak-memory figures came from sampling the device memory during a separate replay of the requests. `lsfr.timing` reports the torch peak counters and the device memory at the end of the run instead.
- The original stage breakdown ran once per configuration. Here it runs as often as the other two clocks.
- Outputs are not rounded.
