# Released weights

The weights are hosted separately from the code:

    https://github.com/haotian-zz/LSFR-weights

Download and check them with

    python -m lsfr weights

or fetch only what you need, for example `--encoder bge --dataset musique`.
Every file is listed in `manifest.json` with its size and SHA-256, and
`python -m lsfr weights --check` verifies what is on disk. Files larger than
7 MiB may be stored in pieces named `<file>.part00`, `<file>.part01`, ...; the
command joins them and checks the result. By hand: `cat <file>.part* > <file>`.

## Contents

45 files, 1.15 GB in total, in `safetensors` format:

    <encoder>/<dataset>/seed<seed>/selector.safetensors                    57 MB
    <encoder>/<dataset>/seed<seed>/calibrator.safetensors                  4.7 MB
    bge/<dataset>/seed<seed>/calibrator_counterfactual.safetensors         4.7 MB

with `encoder` in {`bge`, `mpnet`}, `dataset` in {`hotpotqa`, `2wiki`,
`musique`} and `seed` in {13, 42, 87}. Seed *s* of the selector is always used
with seed *s* of the calibrator.

| Part | Architecture | Parameters |
|---|---|---|
| selector | TinyBERT (4 layers, 312 hidden) + Dropout(0.1) + Linear(312, 1) | 14,252,905 |
| calibrator | two Linear(768, 768) layers and one scalar | 1,181,185 |

Each selector and calibrator was trained for one encoder and one dataset. A
calibrator acts on the vectors of its encoder, so it cannot be used with the
other one.

## Training

Selectors are distilled from a BERT-base teacher trained on probe labels: a
pool sentence is positive when appending it to the question retrieves a gold
document that the first pass missed. The checkpoint is the epoch with the best
PR@20 on the validation questions, using three feedback sentences and no
calibrator.

`calibrator.safetensors` is the calibrator of the main results. For BGE it
follows the recipe of the paper: natural first-pass states, missing gold
documents as positives, checkpoint by validation EM@70. For MPNet it follows the
earlier recipe described in the appendix: 20% of the incomplete training
questions get an extra counterfactual first-pass state, and the checkpoint is
chosen by validation EM@12.

`calibrator_counterfactual.safetensors` is the BGE calibrator of that earlier
recipe. The downstream tables of the paper and one row of its calibration table
use it; `python -m lsfr retrieve --calibrator counterfactual` loads it.

`manifest.json` records the selected epoch and the validation score of every
file. `python -m lsfr.train` retrains all of them; see the main README.

## Intended use and limits

The weights reproduce the retrieval results of the paper on HotpotQA,
2WikiMultihopQA and MuSiQue with the two frozen encoders named above. They were
trained on English Wikipedia paragraphs from those benchmarks and have not been
evaluated elsewhere, apart from the cross-dataset transfer reported in the
appendix.

## Licenses

The selectors are fine-tuned from `huawei-noah/TinyBERT_General_4L_312D`. Its
model card declares no license; the TinyBERT directory of the upstream
repository is under Apache-2.0, and the selectors are released under the same
terms. The calibrators are trained from scratch and follow the MIT license of
the code.
