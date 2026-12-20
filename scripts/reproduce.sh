#!/usr/bin/env bash
# Reproduce the LSFR and Top-70 rows of the main table from the official
# dataset files and the released weights.
#
#   scripts/reproduce.sh                 # all three datasets, BGE
#   scripts/reproduce.sh musique         # one dataset
#   ENCODER=mpnet scripts/reproduce.sh
#
# Needs one GPU with 12 GB of memory. The weights come from the address in the
# README; LSFR_WEIGHTS_URL points the download somewhere else.
set -euo pipefail

ENCODER="${ENCODER:-bge}"
DATASETS=("$@")
if [ ${#DATASETS[@]} -eq 0 ]; then DATASETS=(hotpotqa 2wiki musique); fi

python -m lsfr weights --encoder "$ENCODER" --dataset "${DATASETS[@]}"

for ds in "${DATASETS[@]}"; do
  python -m lsfr prepare --dataset "$ds"
  python -m lsfr index --dataset "$ds" --encoder "$ENCODER"
done

python -m lsfr reproduce --encoder "$ENCODER" --dataset "${DATASETS[@]}"
