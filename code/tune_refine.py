"""
tune_refine.py
Second tuning stage for the classical pipelines. Starting from the grid-search
optimum (tune_baselines.py), a coordinate search moves each hyper-parameter one
step up or down an extended ordered list and keeps any move that lowers the
validation criterion, until no move helps. This removes optima that sit on the
edge of the original grid. A final exhaustive search over all +/-1-step
combinations around the optimum guards against path dependence. Same 100
validation spectra and the same criterion.
"""
import json
import os

import numpy as np

from tune_baselines import N_TUNE, score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "results", "baseline_params.json")

LISTS = {
    "lam": [10.0 ** k for k in range(0, 11)],
    "p": [0.0001, 0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5],
    "n_iter": [1, 2, 3, 4, 6, 10, 15],
    "window": [3, 5, 7, 9, 11, 15, 21, 31],
    "order": [1, 2, 3, 4],
    "thr_scale": [0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0],
    "level": [2, 3, 4, 5, 6, 7],
}


def valid(dkw):
    return "window" not in dkw or dkw["order"] < dkw["window"]


def neighbours(kw):
    for k, v in kw.items():
        if k not in LISTS:
            continue
        lst = LISTS[k]
        i = min(range(len(lst)), key=lambda j: abs(lst[j] - v))
        for j in (i - 1, i + 1):
            if 0 <= j < len(lst):
                new = dict(kw); new[k] = lst[j]
                yield new


if __name__ == "__main__":
    d = np.load(os.path.join(ROOT, "data", "val.npz"))
    Y = d["y"][:N_TUNE].astype(float); L = d["L"][:N_TUNE].astype(float)
    params = json.load(open(P))
    for key, p in params.items():
        dn, bg = p["denoiser"], p["background"]
        start = p.get("grid_best", p)            # always restart from the grid-search optimum
        dkw, bkw = dict(start["dn_kw"]), dict(start["bg_kw"])
        best = score(Y, L, dn, bg, dkw, bkw)
        p["grid_best"] = {"dn_kw": dict(dkw), "bg_kw": dict(bkw), "val_median_rel_err_L": best}
        improved = True
        while improved:
            improved = False
            for cand_d in [dkw] + [c for c in neighbours(dkw) if valid(c)]:
                for cand_b in ([bkw] + list(neighbours(bkw))) if cand_d is dkw else [bkw]:
                    if cand_d is dkw and cand_b is bkw:
                        continue
                    s = score(Y, L, dn, bg, cand_d, cand_b)
                    if s < best - 1e-6:
                        best, dkw, bkw, improved = s, cand_d, cand_b, True
        # Final stage: exhaustive search over all +/-1-step combinations of every
        # parameter around the current optimum, repeated until nothing improves.
        import itertools
        def steps(kw):
            out = {}
            for k, v in kw.items():
                if k in LISTS:
                    lst = LISTS[k]; i = min(range(len(lst)), key=lambda j: abs(lst[j] - v))
                    out[k] = [lst[j] for j in (i - 1, i, i + 1) if 0 <= j < len(lst)]
                else:
                    out[k] = [v]
            return out
        moved = True
        while moved:
            moved = False
            sd, sb = steps(dkw), steps(bkw)
            for vd in itertools.product(*sd.values()):
                cd = dict(zip(sd.keys(), vd))
                if not valid(cd):
                    continue
                for vb in itertools.product(*sb.values()):
                    cb = dict(zip(sb.keys(), vb))
                    s = score(Y, L, dn, bg, cd, cb)
                    if s < best - 1e-6:
                        best, dkw, bkw, moved = s, cd, cb, True
        p.update({"dn_kw": dkw, "bg_kw": bkw, "val_median_rel_err_L": best})
        print(key, p, flush=True)
    json.dump(params, open(P, "w"), indent=1)
