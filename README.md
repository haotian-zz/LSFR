# LSFR: Lightweight Selective Feedback Retrieval

Code, result files and trained weights for the paper *Select Sentences, Not Reasoning Chains: Efficient Evidence Completion via Lightweight Selective Feedback Retrieval* by Hui Huang\*, Haotian Zhu\* and Julien Velcin (\* equal contribution).

Paper: [arXiv:2612.02064](https://arxiv.org/abs/2612.02064) ([PDF](https://arxiv.org/pdf/2612.02064)). Weights: [haotian-zz/LSFR-weights](https://github.com/haotian-zz/LSFR-weights).

LSFR adds one retrieval step to a dense retriever. The first pass returns 50 documents. A 14M-parameter selector reads the sentences of the top 16 documents and picks three. The question and these three sentences are encoded again by the same frozen encoder, a 1.2M-parameter calibrator adjusts the vector, and a second exact search returns 20 documents the first pass did not return. The paper compares the resulting 70 documents with one-pass retrieval of 70 documents and with feedback and agent baselines held to the same 50 + 20 budget.

## Contents

| Path | Content |
|---|---|
| `lsfr/` | The method: data preparation, sentence index, selector, calibrator, the two-pass pipeline, metrics, training, latency measurement, bootstrap |
| `experiments/` | One script per retrieval experiment of the paper |
| `downstream/` | Reranking, reading and answer scoring |
| `results/` | The values behind every table; `scripts/make_tables.py` prints the tables from them |
| `checkpoints/` | Manifest and model card of the released weights |
| `tests/` | Unit tests; `tests/test_paper_tables.py` checks each table cell against `results/` |
| `Dockerfile`, `docker-compose.yml`, `Makefile` | The environment and its entry points |

## Quick start

You need Docker with the compose plugin. The GPU commands also need the NVIDIA container toolkit.

```
make smoke                        # CPU: every stage on a toy corpus
make tables                       # print the tables of the paper from results/
make test                         # unit tests
make reproduce DATASET=musique    # GPU: data, index, three seeds, comparison with the paper
```

`make smoke` needs no dataset and no released weights. It builds a 190-document corpus, embeds it with the BGE encoder, and runs one-pass retrieval, the training-free feedback rules, and the selector and calibrator path with untrained heads. It downloads the BGE encoder and TinyBERT from the Hugging Face hub (0.55 GB) and then takes under a minute on a laptop CPU.

`make reproduce` runs `scripts/reproduce.sh`:

1. download the weights of the dataset and check their SHA-256;
2. download the official dataset files, build the corpus, the gold documents and the splits, and compare their digests with those of the paper;
3. embed the corpus sentences with BGE;
4. run one-pass retrieval and LSFR with seeds 13, 42 and 87 on the development set;
5. print EM@70 and PR@20 next to the reported values.

On MuSiQue this takes about 25 minutes on an RTX 4090 (10 for the corpus, 7 for the index, 5 for retrieval) and ends with:

```
MuSiQue (bge), 2417 development questions; reported values in parentheses
                              EM@70    PR@20 partial       PR@20 zero
  one pass, top 70   36.20 ( 36.20)    8.57 (  8.57)    6.69 (  6.69)
  LSFR seed 13       42.99 ( 42.99)   20.51 ( 20.51)    5.60 (  5.60)
  LSFR seed 42       43.44 ( 43.44)   21.87 ( 21.87)    5.96 (  5.96)
  LSFR seed 87       44.23 ( 44.23)   23.03 ( 23.03)    4.81 (  4.81)
  LSFR mean          43.55 ( 43.55)   21.80 ( 21.80)    5.45 (  5.45)
  largest difference from the reported values: 0.00 points
```

`make reproduce-all` does the same for the three datasets, and `ENCODER=mpnet` switches the encoder. A GPU with 12 GB of memory is enough for all of them. Everything large is written to `./workspace` on the host (datasets, indexes, weights, model cache, outputs).

### Without Docker

Python 3.12 and the versions in `requirements.txt`:

```
python3.12 -m venv .venv && . .venv/bin/activate
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python scripts/smoke.py
python -m lsfr --help
```

`LSFR_DATA`, `LSFR_CHECKPOINTS` and `LSFR_OUTPUTS` move the three working directories; by default they are `data/`, `checkpoints/` and `outputs/` in the repository.

## Weights

The trained selectors and calibrators are hosted at

    https://github.com/haotian-zz/LSFR-weights

```
python -m lsfr weights                                  # everything, 1.15 GB
python -m lsfr weights --encoder bge --dataset musique  # one encoder and dataset, 0.2 GB
python -m lsfr weights --check                          # verify the files on disk
```

The page lists the files, and the command reads them from it. `--url` or `LSFR_WEIGHTS_URL` points the download at a mirror. Files that are already intact are skipped, so an interrupted download can be run again, and when the host limits the request rate the command waits and continues.

There are 45 `safetensors` files: one selector (57 MB) and one calibrator (4.7 MB) per encoder, dataset and seed, and for BGE a second calibrator from an earlier recipe that the downstream tables use. `checkpoints/manifest.json` lists size, SHA-256, selected epoch and validation score of each file, and `checkpoints/README.md` is the model card.

The frozen models are downloaded from the Hugging Face hub at fixed revisions (`lsfr/config.py`):

| Role | Model | Parameters |
|---|---|---|
| Encoder | `BAAI/bge-base-en-v1.5` | 109M, frozen |
| Encoder | `sentence-transformers/all-mpnet-base-v2` | 109M, frozen |
| Selector backbone | `huawei-noah/TinyBERT_General_4L_312D` | 14.3M, trained |
| Teacher (training only) | `google-bert/bert-base-uncased` | 108.9M, trained |
| Calibrator | two linear layers and one scalar | 1.2M, trained |
| Reranker (downstream) | `BAAI/bge-reranker-base` | frozen |
| Reader (downstream) | `Qwen/Qwen2.5-7B-Instruct` | frozen |

## Data

No dataset is redistributed. `python -m lsfr prepare --dataset <name>` downloads the official files, checks their SHA-256, and builds the corpus and the splits.

| Dataset | Source | License | Documents | Sentences | Train / validation / development |
|---|---|---|---|---|---|
| HotpotQA (distractor) | [hotpotqa.github.io](https://hotpotqa.github.io/), read from the dataset's Hugging Face repository at a fixed revision | CC BY-SA 4.0 | 509,115 | 1,891,753 | 45,219 / 5,024 / 7,405 |
| 2WikiMultihopQA | [Alab-NII/2wikimultihop](https://github.com/Alab-NII/2wikimultihop) | Apache-2.0 (repository) | 384,778 | 1,338,526 | 53,888 / 5,986 / 12,576 |
| MuSiQue-Ans | [StonyBrookNLP/musique](https://github.com/StonyBrookNLP/musique) | CC BY 4.0 | 101,962 | 349,266 | 18,014 / 1,924 / 2,417 |

The corpus of a dataset is the set of distinct paragraphs in the contexts of its questions. HotpotQA and 2WikiMultihopQA come with sentence boundaries; MuSiQue paragraphs are split with spaCy `en_core_web_sm` 3.8.0. The development questions are the official development set. Training and validation questions are drawn from the official training set after removing every question that shares a gold document with a development question, and no training question shares a gold document with a validation question. `lsfr/data/expected.json` holds the digests of the corpus and of the three question lists, and `prepare` fails if the rebuilt data differ.

The MuSiQue files are on the authors' Google Drive and the 2WikiMultihopQA archive on their Dropbox. If a download is blocked, put the files in `data/raw/<dataset>/` and run `prepare --no-download`.

Gold documents are written to `gold.parquet`, which only the training labels and the metrics read.

## Reproducing the paper

`python scripts/make_tables.py` prints every table from `results/`; `--table NAME` prints one and `--list` shows the names. The commands below recompute the values. All of them accept `--dataset` and `--limit N`.

| Paper | Values | Command |
|---|---|---|
| Table 1, LSFR and Top-70 | `table1_main.csv` | `python -m experiments.main_results --encoder bge` (or `mpnet`) |
| Table 1, other systems | `table1_main.csv` | stored values |
| Table 1, latency | `table1_main.csv` | `python -m lsfr.timing --dataset D --encoder bge --seed S` |
| Table 1, DTO | computed from `table1_main.csv` | `python scripts/make_tables.py --table dto_details` |
| Table 2, ablation | `table2_ablation.json` | `python -m experiments.ablation`; the EfficientRAG constructor row is a stored value |
| Table 3, recovery by first-pass state | `table3_states.json` | `python -m experiments.main_results` |
| Table 4 and the downstream tables | `table4_downstream.json`, `appendix_downstream_*.json` | `downstream/README.md` |
| Retrieval controls | `appendix_controls.csv` | `python -m experiments.main_results` for BGE and MPNet; stored values for the other retrievers |
| Paired contrasts | `appendix_contrasts.json` | `python -m lsfr.bootstrap` |
| Calibrator variants | `appendix_calibration.json` | `python -m lsfr retrieve --calibrator counterfactual`, `python -m lsfr.train calibrator` |
| Transfer between datasets and encoders | `appendix_transfer_datasets.json`, `text_numbers.json` | `python -m experiments.transfer datasets`, `python -m experiments.transfer encoders` |
| Sensitivity to L and K_doc | `appendix_sensitivity.json` | `python -m experiments.sensitivity sentences`, `... pool` |
| Budget (K0, K1) and matching one-pass depth | `appendix_budget.json` | `python -m experiments.sensitivity budget` |
| Native agent runs | `appendix_native_agents.json`, `appendix_native_f1.json` | stored values |

This package holds the code of LSFR and of its own controls. The rows of ANCE-PRF, ColBERT-PRF, EfficientRAG and the three LLM agents are the values measured for the paper, and the code that ran those systems is left out. `results/README.md` lists the repositories, commits and checkpoints they ran with.

Single runs:

```
python -m lsfr retrieve --dataset hotpotqa --encoder bge --seed 42      # LSFR
python -m lsfr retrieve --dataset hotpotqa --seed 42 --no-calibrator     # selector only
python -m lsfr retrieve --dataset hotpotqa --rule mmr --no-calibrator    # a training-free rule
python -m lsfr one-pass --dataset hotpotqa                               # top 70 in one pass
```

Each run writes `candidates.jsonl` (C0, C1 and the selected sentences of every question), `per_question.jsonl` and `metrics.json` to `outputs/<dataset>/<encoder>/<split>/<run>/`, and continues an interrupted run from the questions already written.

Metrics: EM@70 is the share of questions whose gold documents are all among the 70. PR@20 is the share of the gold documents missing from C0 that the 20 new documents recover, averaged over questions; `partial` and `zero` restrict it to questions whose C0 holds some or none of the gold documents.

## Training

```
python -m lsfr prepare --dataset musique
python -m lsfr index   --dataset musique --encoder bge
python -m lsfr.train all --dataset musique --encoder bge --seed 42
LSFR_CHECKPOINTS=outputs/train python -m lsfr retrieve --dataset musique --seed 42
```

`all` runs five stages, each of which can be called alone: `first-pass` (C0 for the training and validation questions), `labels` (a pool sentence is positive when appending it to the question retrieves a gold document that C0 missed), `teacher` (BERT-base), `selector` (TinyBERT distilled from the teacher) and `calibrator`. A finished stage is skipped on the next call.

| | Teacher and selector | Calibrator |
|---|---|---|
| Epochs | 5 | 30 |
| Batch | 16 questions per update | 64 questions per update |
| Optimizer | AdamW, weight decay 0.01, gradient clipping 1.0 | same |
| Learning rate | 3e-5 (encoder), 1e-4 (head); 10% linear warm-up, linear decay | one cycle, peak 1e-4 after 10% |
| Loss | binary cross-entropy on the labels (teacher); KL to the teacher at temperature 1 (selector) | InfoNCE at temperature 0.05, 48 negatives |
| Checkpoint | best validation PR@20, three sentences, no calibrator | best validation EM@70 |

Budgets and lengths: K0 = 50, K1 = 20, K_doc = 16, L = 3; windows of 256 tokens, packed feedback queries of 384 tokens. Seeds 13, 42 and 87; each seed trains its own teacher, selector and calibrator. `--recipe counterfactual` trains the calibrator with the earlier recipe of the MPNet weights (the calibration table of the appendix describes it).

## Hardware and run time

The experiments ran on one NVIDIA L40S (48 GB) with eight CPU cores, PyTorch 2.13.0 and CUDA 13.0. Training the three BGE pipelines with three seeds took 24.4 GPU hours, 18.6 of them for the teachers. LSFR with BGE peaks at 9.3 GiB of GPU memory on HotpotQA, index included. An index takes 3.1 kB per sentence on disk (5.8 GB for HotpotQA).

Latency in the paper is measured with `lsfr/timing.py`, one question at a time, on that machine; other hardware gives other absolute numbers.

## What was run from this repository

The values in `results/` come from the runs of the paper, and this repository is a cleaned-up copy of the code behind them. From this tree we ran:

- The corpus, the gold documents and the splits of the three datasets, rebuilt from the official files. Their digests equal those of the paper's data.
- Every released weight file, compared tensor by tensor with the training checkpoint it was converted from.
- MuSiQue from data preparation to scores, with BGE and with MPNet, on an RTX 4090. EM@70 and PR@20 of Top-70 and of the three LSFR seeds equal the reported values (the output above is the BGE run), and with BGE the selected sentences are those of the paper's runs for all 2,417 questions.
- Every script in `experiments/` on MuSiQue: the ablation column, the sensitivity to L and K_doc, the twelve (K0, K1) budgets with their matching one-pass depths, and transfer from the other two datasets and between the two encoders. All values equal those in `results/`.
- The reranker and EM@10 of the downstream table on MuSiQue (`downstream/README.md`).
- `lsfr.timing` on MuSiQue. The GPU is not the one of the paper, so its numbers are not comparable.
- `lsfr.train`: the five stages, then retrieval with the weights they wrote, on 1,500 MuSiQue questions with one epoch for the teacher and the selector and two for the calibrator.
- `make test`, `make tables` and `make smoke` in the Docker image built for CPU.

Not re-run from this tree: retrieval on HotpotQA and 2WikiMultihopQA, training at full size, and the reader. `make reproduce` ran as `scripts/reproduce.sh` outside Docker.

## Citation

```bibtex
@misc{huang2026select,
  title         = {Select Sentences, Not Reasoning Chains: Efficient Evidence Completion via Selective Feedback Retrieval},
  author        = {Huang, Hui and Zhu, Haotian and Velcin, Julien},
  year          = {2026},
  eprint        = {2612.02064},
  archivePrefix = {arXiv},
  primaryClass  = {cs.IR},
  url           = {https://arxiv.org/abs/2612.02064}
}
```

The arXiv record has the earlier title of the paper, which ends in "Selective Feedback Retrieval". LSFR is the current name of the same method.

Hui Huang ([YeloDriver](https://github.com/YeloDriver)) and Haotian Zhu ([haotian-zz](https://github.com/haotian-zz)) maintain this repository. Please open an issue for questions about the code or the weights.

## Licenses

The code is under the MIT license (`LICENSE`). The selectors are fine-tuned from TinyBERT (Apache-2.0 in its source repository) and released under Apache-2.0. `results/README.md` lists the code and checkpoints of the compared systems with their licenses. The datasets keep their own licenses (table above).
