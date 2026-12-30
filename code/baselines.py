"""
baselines.py
Classical denoising and background-removal pipelines used for comparison.

Denoisers
  * Savitzky-Golay smoothing (Savitzky & Golay 1964), scipy.signal.savgol_filter
  * Wavelet shrinkage (Donoho & Johnstone 1994): stationary-noise universal
    threshold, soft thresholding, noise level from the MAD of the finest
    detail coefficients; PyWavelets implementation.
Background estimators
  * Asymmetric least squares, ALS (Eilers & Boelens 2005)
  * Adaptive iteratively reweighted penalised least squares, airPLS
    (Zhang, Chen & Liang 2010)
A pipeline = denoiser followed by background estimation on the denoised
spectrum; the line estimate is max(denoised - background, 0).
"""
from __future__ import annotations

import numpy as np
import pywt
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.sparse.linalg import spsolve


# ----------------------------------------------------------------------------
# Denoisers
# ----------------------------------------------------------------------------
def denoise_none(y: np.ndarray, **_) -> np.ndarray:
    return y.copy()


def denoise_sg(y: np.ndarray, window: int = 7, order: int = 2) -> np.ndarray:
    return savgol_filter(y, window_length=window, polyorder=order, mode="interp")


def denoise_wavelet(y: np.ndarray, wavelet: str = "sym8", level: int = 4,
                    thr_scale: float = 1.0) -> np.ndarray:
    coeffs = pywt.wavedec(y, wavelet, level=level, mode="symmetric")
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    thr = thr_scale * sigma * np.sqrt(2.0 * np.log(len(y)))
    coeffs = [coeffs[0]] + [pywt.threshold(c, thr, mode="soft") for c in coeffs[1:]]
    return pywt.waverec(coeffs, wavelet, mode="symmetric")[: len(y)]


# ----------------------------------------------------------------------------
# Background estimators (second-difference penalised least squares)
# ----------------------------------------------------------------------------
_D_CACHE: dict[int, sparse.csc_matrix] = {}


def _DtD(n: int) -> sparse.csc_matrix:
    if n not in _D_CACHE:
        D = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(n, n - 2))
        _D_CACHE[n] = (D @ D.T).tocsc()
    return _D_CACHE[n]


def baseline_als(y: np.ndarray, lam: float = 1e6, p: float = 0.01, n_iter: int = 10) -> np.ndarray:
    """Eilers & Boelens (2005) asymmetric least squares."""
    n = len(y)
    H = lam * _DtD(n)
    w = np.ones(n)
    z = y
    for _ in range(n_iter):
        W = sparse.diags(w, 0, shape=(n, n))
        z = spsolve((W + H).tocsc(), w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def baseline_airpls(y: np.ndarray, lam: float = 1e6, n_iter: int = 15) -> np.ndarray:
    """Zhang, Chen & Liang (2010) airPLS (second-order difference penalty)."""
    n = len(y)
    H = lam * _DtD(n)
    w = np.ones(n)
    z = y
    for t in range(1, n_iter + 1):
        W = sparse.diags(w, 0, shape=(n, n))
        z = spsolve((W + H).tocsc(), w * y)
        d = y - z
        neg = d[d < 0]
        dssn = np.abs(neg.sum())
        if dssn < 1e-3 * np.abs(y).sum() or neg.size == 0:
            break
        w = np.zeros(n)
        w[d < 0] = np.exp(t * np.abs(d[d < 0]) / dssn)
        w[0] = np.exp(t * np.abs(neg).max() / dssn)
        w[-1] = w[0]
    return z


DENOISERS = {"none": denoise_none, "SG": denoise_sg, "Wavelet": denoise_wavelet}
BACKGROUNDS = {"ALS": baseline_als, "airPLS": baseline_airpls}


def run_pipeline(y: np.ndarray, denoiser: str, bg: str, dn_kw: dict, bg_kw: dict):
    """Return (lines_hat, background_hat) for one spectrum, in input units."""
    yd = DENOISERS[denoiser](y, **dn_kw)
    b = BACKGROUNDS[bg](yd, **bg_kw)
    return np.clip(yd - b, 0.0, None), b
