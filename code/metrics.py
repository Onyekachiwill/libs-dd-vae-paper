"""
metrics.py
Evaluation metrics. All are computed per spectrum in counts and then
aggregated (median unless stated otherwise).

rel_err      : ||x_hat - x||_2 / ||x||_2   (lines or background)
snr_db       : 20 log10( ||L|| / ||L_hat - L|| )
peak areas   : reference peaks are local maxima of the noiseless line
               spectrum L higher than 2 % of max(L) (scipy find_peaks, with
               a minimum separation of 3 pixels); area = sum over +/- 3 pixels
               (+/- 0.82 nm). Relative area error |A_hat - A| / A; the signed
               version (A_hat - A) / A measures shrinkage (negative = too small).
detection    : peaks of L_hat higher than 2 % of max(L_hat) with prominence
               > 1 % of max(L_hat); a detection is a true positive if it lies
               within +/- 2 pixels of an unmatched reference peak.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

HALF_WIN = 3
REL_HEIGHT = 0.02


def rel_err(xh: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(xh - x, axis=-1) / np.maximum(np.linalg.norm(x, axis=-1), 1e-12)


def snr_db(Lh: np.ndarray, L: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.linalg.norm(L, axis=-1) / np.maximum(np.linalg.norm(Lh - L, axis=-1), 1e-12))


def reference_peaks(L: np.ndarray) -> np.ndarray:
    pk, _ = find_peaks(L, height=REL_HEIGHT * L.max(), distance=3)
    return pk


def window_area(x: np.ndarray, centres: np.ndarray, hw: int = HALF_WIN) -> np.ndarray:
    n = len(x)
    c = np.cumsum(np.concatenate([[0.0], x]))
    lo = np.clip(centres - hw, 0, n)
    hi = np.clip(centres + hw + 1, 0, n)
    return c[hi] - c[lo]


def area_errors(Lh: np.ndarray, L: np.ndarray):
    """Relative area errors at reference peaks, split by peak strength."""
    pk = reference_peaks(L)
    if pk.size == 0:
        return np.array([]), np.array([])
    A = window_area(L, pk)
    Ah = window_area(Lh, pk)
    signed = (Ah - A) / np.maximum(A, 1e-12)
    strength = L[pk] / L.max()
    return signed, strength


def detection_counts(Lh: np.ndarray, L: np.ndarray, tol: int = 2):
    ref = reference_peaks(L)
    m = max(Lh.max(), 1e-12)
    det, _ = find_peaks(Lh, height=REL_HEIGHT * m, prominence=0.01 * m, distance=3)
    used = np.zeros(ref.size, bool)
    tp = 0
    for d in det:
        if ref.size == 0:
            break
        dist = np.abs(ref - d)
        dist[used] = 10 ** 9
        j = int(np.argmin(dist))
        if dist[j] <= tol:
            used[j] = True
            tp += 1
    return tp, det.size - tp, ref.size - tp   # TP, FP, FN


def summarise(Lh: np.ndarray, Bh: np.ndarray, L: np.ndarray, B: np.ndarray) -> dict:
    rl = rel_err(Lh, L)
    rb = rel_err(Bh, B)
    sn = snr_db(Lh, L)
    areas, strengths = [], []
    TP = FP = FN = 0
    for i in range(L.shape[0]):
        a, s = area_errors(Lh[i], L[i])
        areas.append(a); strengths.append(s)
        tp, fp, fn = detection_counts(Lh[i], L[i])
        TP += tp; FP += fp; FN += fn
    signed = np.concatenate(areas); strengths = np.concatenate(strengths)
    areas = np.abs(signed)
    weak = strengths < 0.10
    prec = TP / max(TP + FP, 1)
    rec = TP / max(TP + FN, 1)
    return {
        "n": int(L.shape[0]),
        "rel_err_L_median": float(np.median(rl)),
        "rel_err_L_iqr": [float(np.percentile(rl, 25)), float(np.percentile(rl, 75))],
        "rel_err_B_median": float(np.median(rb)),
        "snr_db_median": float(np.median(sn)),
        "area_err_median_all": float(np.median(areas)),
        "area_err_median_strong": float(np.median(areas[~weak])),
        "area_err_median_weak": float(np.median(areas[weak])),
        "area_bias_median_weak": float(np.median(signed[weak])),
        "area_bias_median_strong": float(np.median(signed[~weak])),
        "n_peaks": int(areas.size), "n_weak": int(weak.sum()),
        "precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-12),
        "per_spectrum_rel_err_L": rl.tolist(),
    }
