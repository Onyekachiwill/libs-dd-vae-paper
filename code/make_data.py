"""
make_data.py
Generate all simulated datasets with fixed seeds (fully reproducible).

train  : 16 000 clean (L, B) pairs; noise is redrawn each epoch during training
val    :  1 000 noisy spectra (fixed noise), used for model selection and
          for tuning baseline hyper-parameters
test   :  2 000 noisy spectra, in-distribution
test_ood_lines : 1 000 spectra whose lines are all at random positions
                 (no element lines from the training line list)
snr_XXXX       : 400 spectra at fixed peak counts XXXX (100 ... 30 000);
                 100 and 300 are below the training range
bg_RRR         : 400 spectra at fixed background-to-peak ratio (0.1 ... 10);
                 ratios above 3 are outside the training range
"""
import os

import numpy as np

from libs_sim import make_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")
os.makedirs(D, exist_ok=True)

PEAK_LEVELS = [100, 300, 1000, 3000, 10000, 30000]
BG_LEVELS = [0.1, 0.3, 1.0, 3.0, 10.0]


def save(name, d):
    np.savez_compressed(os.path.join(D, name + ".npz"), **d)
    print(name, d["y"].shape)


if __name__ == "__main__":
    save("train", make_dataset(16000, seed=1))
    save("val", make_dataset(1000, seed=2))
    save("test", make_dataset(2000, seed=3))
    save("test_ood_lines", make_dataset(1000, seed=4, use_elements=False, n_extra_mean=40.0))
    for i, p in enumerate(PEAK_LEVELS):
        save(f"snr_{p}", make_dataset(400, seed=100 + i, peak_counts=float(p)))
    for i, r in enumerate(BG_LEVELS):
        save(f"bg_{r}", make_dataset(400, seed=200 + i, bg_ratio=float(r)))
