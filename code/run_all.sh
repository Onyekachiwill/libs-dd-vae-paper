#!/usr/bin/env bash
# Reproduces every result in the paper from scratch.
# Runtime on a 2-core CPU without GPU: roughly 3-4 hours, dominated by training.
set -euo pipefail
cd "$(dirname "$0")"

python3 make_data.py                         # simulated datasets (fixed seeds)
python3 tune_baselines.py                    # grid search for the classical pipelines

# main models (30 epochs, 16 000 training spectra)
python3 train.py --beta 1 --epochs 30 --warmup 5 --name vae_b1 --threads 2
python3 train.py --beta 0 --epochs 30 --warmup 0 --name dae    --threads 2

# beta ablation (same budget as the main model; main VAE = best validation beta)
for b in 0.1 10; do
  python3 train.py --beta $b --epochs 30 --warmup 5 --name vae_b$b --threads 2
done

python3 evaluate.py                          # all experiments -> results/results.json
python3 make_figures.py                      # figures, tables, results/numbers.tex
