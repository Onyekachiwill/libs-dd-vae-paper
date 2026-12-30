"""
tune_baselines.py
Grid-search the hyper-parameters of every classical pipeline on the first
150 validation spectra, using the same criterion as VAE model selection
(median relative error of the line spectrum). Writes results/baseline_params.json.
"""
import itertools
import json
import os

import numpy as np

from baselines import run_pipeline
from metrics import rel_err

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_TUNE = 100

DN_GRID = {
    "SG": [{"window": w, "order": o} for w in (3, 5, 7, 11, 15) for o in (2, 3) if w > o + 1],
    "Wavelet": [{"wavelet": "sym8", "level": lv, "thr_scale": s} for lv in (4, 6) for s in (0.25, 0.5, 0.75, 1.0, 1.5)],
}
BG_GRID = {
    "ALS": [{"lam": l, "p": p} for l in (1e2, 1e3, 1e4, 1e5, 1e6, 1e7) for p in (0.001, 0.01, 0.05, 0.1, 0.2)],
    "airPLS": [{"lam": l, "n_iter": k} for l in (1e2, 1e3, 1e4, 1e5, 1e6, 1e7) for k in (1, 2, 3, 15)],
}


def score(Y, L, dn, bg, dkw, bkw):
    Lh = np.stack([run_pipeline(Y[i], dn, bg, dkw, bkw)[0] for i in range(len(Y))])
    return float(np.median(rel_err(Lh, L)))


if __name__ == "__main__":
    d = np.load(os.path.join(ROOT, "data", "val.npz"))
    Y = d["y"][:N_TUNE].astype(float)
    L = d["L"][:N_TUNE].astype(float)
    out = {}
    for dn, bg in itertools.product(DN_GRID, BG_GRID):
        best = (np.inf, None, None)
        for dkw, bkw in itertools.product(DN_GRID[dn], BG_GRID[bg]):
            s = score(Y, L, dn, bg, dkw, bkw)
            if s < best[0]:
                best = (s, dkw, bkw)
        out[f"{dn}+{bg}"] = {"denoiser": dn, "background": bg, "dn_kw": best[1], "bg_kw": best[2],
                             "val_median_rel_err_L": best[0]}
        print(dn, bg, out[f"{dn}+{bg}"], flush=True)
    with open(os.path.join(ROOT, "results", "baseline_params.json"), "w") as f:
        json.dump(out, f, indent=1)
