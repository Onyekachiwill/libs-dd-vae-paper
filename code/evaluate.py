"""
evaluate.py
Runs every experiment reported in the paper and writes results/results.json.

  1. In-distribution test set (2000 spectra): all methods, all metrics
  2. Out-of-distribution line positions (1000 spectra)
  3. Peak-count (SNR) sweep, 6 levels x 400 spectra
  4. Background-ratio sweep, 5 levels x 400 spectra
  5. Uncertainty calibration of the VAE (posterior sampling, K = 32)
  6. Univariate calibration curve for Cu I 324.754 nm (7 levels x 20 shots)
  7. Inference time per spectrum
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

from baselines import run_pipeline
from libs_sim import (WAVELENGTH, N_PIX, add_noise, sample_background, sample_lines)
from metrics import summarise, reference_peaks, window_area
from models import DualDecoderVAE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
torch.set_flush_denormal(True)

BASELINES = ["SG+ALS", "SG+airPLS", "Wavelet+ALS", "Wavelet+airPLS"]


def load(name: str) -> DualDecoderVAE:
    m = DualDecoderVAE()
    ck = torch.load(os.path.join(RES, "models", f"{name}.pt"), map_location="cpu")
    m.load_state_dict(ck["state"])
    m.eval()
    return m


def scale_of(Y: np.ndarray) -> np.ndarray:
    return np.maximum(Y.max(axis=1, keepdims=True), 1.0)


@torch.no_grad()
def predict(model, Y: np.ndarray, batch: int = 200):
    s = scale_of(Y)
    X = torch.from_numpy((Y / s).astype(np.float32))[:, None]
    Ls, Bs = [], []
    for i in range(0, len(X), batch):
        L, B, _, _ = model(X[i:i + batch], sample=False)
        Ls.append(L[:, 0].numpy()); Bs.append(B[:, 0].numpy())
    return np.concatenate(Ls) * s, np.concatenate(Bs) * s


@torch.no_grad()
def predict_samples(model, Y: np.ndarray, K: int = 32, seed: int = 0):
    """Posterior samples of the line spectrum, shape (K, n, N), in counts."""
    torch.manual_seed(seed)
    s = scale_of(Y)
    X = torch.from_numpy((Y / s).astype(np.float32))[:, None]
    out = np.empty((K, len(Y), N_PIX), np.float32)
    for k in range(K):
        for i in range(0, len(X), 200):
            out[k, i:i + 200] = model(X[i:i + 200], sample=True)[0][:, 0].numpy()
    return out * s[None]


CACHE = os.path.join(RES, "baseline_cache")


def run_baseline(key: str, params: dict, Y: np.ndarray, cache: str | None = None):
    """Classical pipeline on every spectrum; results cached per dataset (they do not depend on the networks)."""
    if cache is not None:
        import hashlib
        h = hashlib.md5(json.dumps(params[key], sort_keys=True).encode()).hexdigest()[:8]
        f = os.path.join(CACHE, f"{cache}__{key.replace('+', '_')}__{h}.npz")
        if os.path.exists(f):
            z = np.load(f)
            return z["L"], z["B"]
    p = params[key]
    Ls, Bs = zip(*[run_pipeline(y.astype(float), p["denoiser"], p["background"], p["dn_kw"], p["bg_kw"]) for y in Y])
    L, B = np.stack(Ls).astype(np.float32), np.stack(Bs).astype(np.float32)
    if cache is not None:
        os.makedirs(CACHE, exist_ok=True)
        np.savez_compressed(f, L=L, B=B)
    return L, B


def all_methods(models: dict, params: dict, Y: np.ndarray, cache: str | None = None):
    out = {}
    for name, m in models.items():
        out[name] = predict(m, Y)
    for key in BASELINES:
        out[key] = run_baseline(key, params, Y, cache)
    return out


@torch.no_grad()
def mean_kl(model, Y: np.ndarray) -> float:
    """Average KL(q(z|x) || N(0,I)) in nats per spectrum (the rate)."""
    s = scale_of(Y)
    X = torch.from_numpy((Y / s).astype(np.float32))[:, None]
    tot = 0.0
    for i in range(0, len(X), 200):
        mu, lv = model.enc(X[i:i + 200])
        tot += (0.5 * (mu.pow(2) + lv.exp() - 1.0 - lv)).sum().item()
    return tot / len(X)


def evaluate_set(models, params, path, keep_preds=False):
    d = np.load(path)
    preds = all_methods(models, params, d["y"], cache=os.path.basename(path).replace(".npz", ""))
    res = {k: summarise(Lh, Bh, d["L"], d["B"]) for k, (Lh, Bh) in preds.items()}
    return (res, preds, d) if keep_preds else res


# ---------------------------------------------------------------------------
# Uncertainty
# ---------------------------------------------------------------------------
LEVELS = [0.5, 0.8, 0.9, 0.95]


def interval_stats(samples: np.ndarray, L: np.ndarray):
    """Per-peak area samples -> mean, std of area; and true areas."""
    mu_a, sd_a, true_a = [], [], []
    for i in range(L.shape[0]):
        pk = reference_peaks(L[i])
        if pk.size == 0:
            continue
        a_s = np.stack([window_area(samples[k, i], pk) for k in range(samples.shape[0])])
        mu_a.append(a_s.mean(0)); sd_a.append(a_s.std(0, ddof=1)); true_a.append(window_area(L[i], pk))
    return np.concatenate(mu_a), np.concatenate(sd_a), np.concatenate(true_a)


def coverage(mu, sd, true, c=1.0):
    from scipy.stats import norm
    return {lv: float(np.mean(np.abs(true - mu) <= c * norm.ppf(0.5 + lv / 2) * sd)) for lv in LEVELS}


def calibrate_scale(mu, sd, true, level=0.9):
    """Smallest scalar c such that the central `level` interval covers `level` of the truths."""
    from scipy.stats import norm
    z = np.abs(true - mu) / np.maximum(sd, 1e-12)
    return float(np.quantile(z, level) / norm.ppf(0.5 + level / 2))


# ---------------------------------------------------------------------------
# Calibration curve (quantitative analysis of Cu I 324.754 nm)
# ---------------------------------------------------------------------------
CU_LINE = 324.754
CU_LEVELS = [0.0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08]
MATRIX = {"Ca": 0.5, "Na I": 0.3, "Mg": 0.2, "Fe I": 0.4, "Si I": 0.3, "Al I": 0.2, "K I": 0.1}
N_REP = 20


def make_calibration_set(seed: int = 777):
    rng = np.random.default_rng(seed)
    ref, _ = sample_lines(np.random.default_rng(0), n_extra_mean=0.0, use_elements=False,
                          forced=MATRIX, n_e=1e17, inst_fwhm=0.4)
    K = 5000.0 / ref.max()                      # strongest matrix line ~ 5000 counts
    Y, L, B, C = [], [], [], []
    for c in CU_LEVELS:
        for _ in range(N_REP):
            forced = dict(MATRIX); forced["Cu I"] = c
            lines, _ = sample_lines(rng, n_extra_mean=10.0, use_elements=False, forced=forced,
                                    n_e=1e17, inst_fwhm=0.4, line_jitter=0.05,
                                    extra_max_rel=0.3, exclude=(CU_LINE, 2.0))
            pulse = 1.0 + 0.05 * rng.normal()     # shot-to-shot laser-energy fluctuation
            Ls = K * pulse * lines
            Bs = pulse * sample_background(rng, 5000.0, bg_ratio=1.0)
            Y.append(add_noise(rng, Ls + Bs, 5000.0)); L.append(Ls); B.append(Bs); C.append(c)
    return np.array(Y), np.array(L), np.array(B), np.array(C)


def cu_area(x: np.ndarray) -> np.ndarray:
    pix = int(np.argmin(np.abs(WAVELENGTH - CU_LINE)))
    return x[:, pix - 3: pix + 4].sum(axis=1)


def raw_local_area(Y: np.ndarray) -> np.ndarray:
    """Classical net line area: raw counts minus a straight line through the window edges."""
    pix = int(np.argmin(np.abs(WAVELENGTH - CU_LINE)))
    lo, hi = pix - 3, pix + 3
    left = Y[:, lo - 3:lo].mean(1); right = Y[:, hi + 1:hi + 4].mean(1)
    base = np.stack([left + (right - left) * (j - (lo - 2)) / ((hi + 2) - (lo - 2)) for j in range(lo, hi + 1)], 1)
    return (Y[:, lo:hi + 1] - base).sum(1)


def calib_stats(area: np.ndarray, conc: np.ndarray) -> dict:
    A = np.vstack([conc, np.ones_like(conc)]).T
    (slope, icpt), *_ = np.linalg.lstsq(A, area, rcond=None)
    pred = A @ np.array([slope, icpt])
    r2 = 1 - np.sum((area - pred) ** 2) / np.sum((area - area.mean()) ** 2)
    sd_blank = area[conc == 0].std(ddof=1)
    mid = conc == 0.02
    means = [float(area[conc == c].mean()) for c in CU_LEVELS]
    sds = [float(area[conc == c].std(ddof=1)) for c in CU_LEVELS]
    s_res = np.sqrt(np.sum((area - pred) ** 2) / (len(area) - 2))
    return {"slope": float(slope), "intercept": float(icpt), "r2": float(r2),
            "lod": float(3 * sd_blank / slope),
            "lod_regression": float(3.3 * s_res / slope),
            "rsd_mid_pct": float(100 * area[mid].std(ddof=1) / area[mid].mean()),
            "means": means, "sds": sds}


def main():
    import sys
    params = json.load(open(os.path.join(RES, "baseline_params.json")))
    if "--baselines-only" in sys.argv:          # pre-compute and cache classical pipelines
        for f in sorted(os.listdir(os.path.join(ROOT, "data"))):
            if f.startswith(("test", "snr_", "bg_")):
                Y = np.load(os.path.join(ROOT, "data", f))["y"]
                for key in BASELINES:
                    run_baseline(key, params, Y, f.replace(".npz", ""))
                print("cached", f, flush=True)
        return
    # The main VAE is the beta with the lowest validation error among the full-budget runs.
    cands = {}
    for nm in ["vae_b0.1", "vae_b1", "vae_b10"]:
        p = os.path.join(RES, "models", f"{nm}_history.json")
        if os.path.exists(p):
            cands[nm] = json.load(open(p))["best_val_rel_err_L"]
    main_vae = min(cands, key=cands.get)
    print("main VAE:", main_vae, cands, flush=True)
    models = {"VAE": load(main_vae), "DAE": load("dae")}
    R = {"main_vae": main_vae, "val_errors": cands}

    # beta ablation on the test set (equal training budget for all runs)
    dtest0 = np.load(os.path.join(ROOT, "data", "test.npz"))
    R["ablation"] = {}
    for nm in list(cands) + ["dae"]:
        m = load(nm)
        Lh, Bh = predict(m, dtest0["y"])
        s = summarise(Lh, Bh, dtest0["L"], dtest0["B"]); s.pop("per_spectrum_rel_err_L")
        s["kl_nats_test"] = mean_kl(m, dtest0["y"]) if nm != "dae" else None
        s["beta"] = 0.0 if nm == "dae" else float(nm.split("_b")[1])
        s["best_val_rel_err_L"] = json.load(open(os.path.join(RES, "models", f"{nm}_history.json")))["best_val_rel_err_L"]
        R["ablation"][nm] = s

    print("test set ...", flush=True)
    R["test"], preds, dtest = evaluate_set(models, params, os.path.join(ROOT, "data", "test.npz"), keep_preds=True)
    np.savez_compressed(os.path.join(RES, "test_examples.npz"),
                        **{k.replace("+", "_") + "_L": v[0][:12] for k, v in preds.items()},
                        **{k.replace("+", "_") + "_B": v[1][:12] for k, v in preds.items()},
                        y=dtest["y"][:12], L=dtest["L"][:12], B=dtest["B"][:12])

    print("OOD lines ...", flush=True)
    R["ood_lines"] = evaluate_set(models, params, os.path.join(ROOT, "data", "test_ood_lines.npz"))

    print("SNR sweep ...", flush=True)
    R["snr"] = {}
    for p in [100, 300, 1000, 3000, 10000, 30000]:
        r = evaluate_set(models, params, os.path.join(ROOT, "data", f"snr_{p}.npz"))
        R["snr"][str(p)] = {k: {kk: vv for kk, vv in v.items() if kk != "per_spectrum_rel_err_L"} for k, v in r.items()}

    print("background sweep ...", flush=True)
    R["bg"] = {}
    for b in [0.1, 0.3, 1.0, 3.0, 10.0]:
        r = evaluate_set(models, params, os.path.join(ROOT, "data", f"bg_{b}.npz"))
        R["bg"][str(b)] = {k: {kk: vv for kk, vv in v.items() if kk != "per_spectrum_rel_err_L"} for k, v in r.items()}

    print("uncertainty ...", flush=True)
    dval = np.load(os.path.join(ROOT, "data", "val.npz"))
    sv = predict_samples(models["VAE"], dval["y"][:500], K=32, seed=1)
    mu_v, sd_v, tr_v = interval_stats(sv, dval["L"][:500])
    c = calibrate_scale(mu_v, sd_v, tr_v, 0.9)
    st = predict_samples(models["VAE"], dtest["y"][:1000], K=32, seed=2)
    mu_t, sd_t, tr_t = interval_stats(st, dtest["L"][:1000])
    pm = st.mean(0)
    np.savez_compressed(os.path.join(RES, "test_uncertainty_examples.npz"),
                        q05=np.quantile(st[:, :12], 0.05, axis=0), q95=np.quantile(st[:, :12], 0.95, axis=0),
                        mean=pm[:12])
    R["uncertainty"] = {"scale_c": c, "n_peaks_val": int(mu_v.size), "n_peaks_test": int(mu_t.size),
                        "coverage_raw": coverage(mu_t, sd_t, tr_t, 1.0),
                        "coverage_calibrated": coverage(mu_t, sd_t, tr_t, c),
                        "posterior_mean_vs_mu_rel_err_L": float(np.median(
                            np.linalg.norm(pm - dtest["L"][:1000], axis=1) / np.linalg.norm(dtest["L"][:1000], axis=1)))}
    del sv, st

    print("calibration curve ...", flush=True)
    Yc, Lc, Bc, Cc = make_calibration_set()
    cal = {"true_lines": calib_stats(cu_area(Lc), Cc), "Raw (local baseline)": calib_stats(raw_local_area(Yc), Cc)}
    for name, (Lh, _) in all_methods(models, params, Yc).items():
        cal[name] = calib_stats(cu_area(Lh), Cc)
    R["calibration"] = {"levels": CU_LEVELS, "n_rep": N_REP, "methods": cal}

    print("timing ...", flush=True)
    Yt = dtest["y"][:200]
    tim = {}
    for name, m in models.items():
        t = time.perf_counter(); predict(m, Yt); tim[name] = 1e3 * (time.perf_counter() - t) / len(Yt)
    for key in BASELINES:
        t = time.perf_counter(); run_baseline(key, params, Yt); tim[key] = 1e3 * (time.perf_counter() - t) / len(Yt)
    R["timing_ms_per_spectrum"] = tim

    with open(os.path.join(RES, "results.json"), "w") as f:
        json.dump(R, f, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
