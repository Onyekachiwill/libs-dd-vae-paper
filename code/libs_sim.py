"""
libs_sim.py
Physics-informed simulator of single-shot LIBS emission spectra.

Each simulated spectrum is the sum of three parts:
    y = L + B + noise
L  : atomic/ionic emission lines with Voigt profiles (Gaussian instrument
     function convolved with Lorentzian Stark broadening),
B  : smooth continuum background (Planck-shaped bremsstrahlung/recombination
     continuum x spectrometer response x slow random distortion + dark offset),
noise : Poisson shot noise scaled by detector gain, Gaussian read noise,
     and occasional single-pixel spikes (cosmic rays / hot pixels).

L and B are returned separately so that supervised targets are known exactly.
Line wavelengths are air wavelengths of well-known strong transitions taken
from the NIST Atomic Spectra Database. Relative strengths within an element
are approximate and are randomly perturbed for every spectrum, so trained
models are not tied to any particular set of transition probabilities.
"""
from __future__ import annotations

import numpy as np
from scipy.special import voigt_profile

# ---------------------------------------------------------------------------
# Spectral grid
# ---------------------------------------------------------------------------
LAMBDA_MIN = 240.0   # nm
LAMBDA_MAX = 800.0   # nm
N_PIX = 2048
WAVELENGTH = np.linspace(LAMBDA_MIN, LAMBDA_MAX, N_PIX)
DLAMBDA = WAVELENGTH[1] - WAVELENGTH[0]          # ~0.274 nm per pixel

# ---------------------------------------------------------------------------
# Line list: element -> list of (air wavelength [nm], approximate relative strength)
# Wavelengths: NIST ASD. Strengths: illustrative, perturbed per spectrum.
# ---------------------------------------------------------------------------
LINE_LIST: dict[str, list[tuple[float, float]]] = {
    "C I":   [(247.856, 1.00)],
    "Si I":  [(251.611, 1.00), (288.158, 0.90)],
    "Mg":    [(279.553, 1.00), (280.270, 0.55), (285.213, 0.60), (518.360, 0.25)],
    "Al I":  [(308.215, 0.50), (309.271, 0.90), (394.401, 0.80), (396.152, 1.00)],
    "Cu I":  [(324.754, 1.00), (327.396, 0.55)],
    "Ti II": [(334.941, 1.00)],
    "Fe I":  [(371.994, 1.00), (373.486, 0.80), (404.581, 0.60), (438.354, 0.50)],
    "Ca":    [(393.366, 1.00), (396.847, 0.55), (422.673, 0.40)],
    "Mn I":  [(403.076, 1.00), (403.307, 0.80), (403.449, 0.60)],
    "Sr":    [(407.771, 1.00), (421.552, 0.50), (460.733, 0.40)],
    "Cr I":  [(425.433, 1.00), (427.480, 0.80), (428.972, 0.60)],
    "Ba II": [(455.403, 1.00), (493.408, 0.50)],
    "Na I":  [(588.995, 1.00), (589.592, 0.50)],
    "H I":   [(656.279, 1.00)],
    "Li I":  [(670.791, 1.00)],
    "F I":   [(685.603, 1.00), (690.248, 0.50)],
    "N I":   [(742.364, 0.40), (744.229, 0.70), (746.831, 1.00)],
    "K I":   [(766.490, 1.00), (769.896, 0.50)],
    "O I":   [(777.194, 1.00), (777.417, 0.80), (777.539, 0.60)],
}
ELEMENTS = list(LINE_LIST.keys())

# Per-line Stark width coefficient (Lorentzian FWHM in nm at n_e = 1e17 cm^-3).
# Hydrogen Balmer-alpha is strongly Stark broadened; other lines get a
# fixed pseudo-random coefficient in a typical range.
_rng_fixed = np.random.default_rng(12345)
STARK_W: dict[float, float] = {}
for _el, _lines in LINE_LIST.items():
    for _wl, _s in _lines:
        STARK_W[_wl] = 1.0 if _el == "H I" else float(_rng_fixed.uniform(0.005, 0.05))

H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
K_BOLTZ = 1.380649e-23


def planck_shape(wl_nm: np.ndarray, T: float) -> np.ndarray:
    """Planck spectral radiance shape B(lambda, T), normalised to max = 1."""
    lam = wl_nm * 1e-9
    x = H_PLANCK * C_LIGHT / (lam * K_BOLTZ * T)
    b = lam ** -5 / np.expm1(x)
    return b / b.max()


def _add_voigt(spec: np.ndarray, center: float, area: float, sigma: float,
               gamma: float, half_window_nm: float) -> None:
    """Add an area-normalised Voigt line to spec in place, on a local window."""
    lo = max(0, int((center - half_window_nm - LAMBDA_MIN) / DLAMBDA))
    hi = min(N_PIX, int((center + half_window_nm - LAMBDA_MIN) / DLAMBDA) + 2)
    if hi <= lo:
        return
    x = WAVELENGTH[lo:hi] - center
    # voigt_profile is area-normalised in wavelength units; multiply by
    # DLAMBDA so that the sum over pixels equals `area`.
    spec[lo:hi] += area * voigt_profile(x, sigma, gamma) * DLAMBDA


def sample_background(rng: np.random.Generator, peak_counts: float,
                      bg_ratio: float | None = None) -> np.ndarray:
    """Smooth continuum background in counts."""
    T_c = rng.uniform(8000.0, 20000.0)
    cont = planck_shape(WAVELENGTH, T_c)
    # Spectrometer/detector relative response
    lam0 = rng.uniform(380.0, 560.0)
    width = rng.uniform(250.0, 450.0)
    response = 0.25 + 0.75 * np.exp(-((WAVELENGTH - lam0) / width) ** 2)
    # Slow random distortion: sum of long-period sinusoids
    distort = np.ones(N_PIX)
    for _ in range(3):
        period = rng.uniform(150.0, 600.0)
        phase = rng.uniform(0, 2 * np.pi)
        distort += rng.uniform(0.0, 0.12) * np.sin(2 * np.pi * WAVELENGTH / period + phase)
    shape = cont * response * np.clip(distort, 0.3, None)
    shape /= shape.max()
    if bg_ratio is None:
        bg_ratio = float(np.exp(rng.uniform(np.log(0.05), np.log(3.0))))
    offset = rng.uniform(0.0, 0.05) * peak_counts
    return bg_ratio * peak_counts * shape + offset


def sample_lines(rng: np.random.Generator, n_extra_mean: float = 20.0,
                 use_elements: bool = True, forced: dict[str, float] | None = None,
                 n_e: float | None = None, inst_fwhm: float | None = None,
                 n_elements: int | None = None, line_jitter: float = 0.2,
                 extra_max_rel: float | None = None,
                 exclude: tuple[float, float] | None = None) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Emission-line spectrum (unscaled) and the list of (centre, area) lines.

    forced        : optional dict element -> concentration weight that is always
                    included (used by the calibration-curve experiment).
    line_jitter   : s.d. of the log-normal per-line strength perturbation.
    extra_max_rel : upper bound of unlisted-line areas relative to the strongest
                    listed line (default 0.3 with elements, 1.0 without).
    exclude       : (centre, half-width) in nm kept free of unlisted lines.
    """
    spec = np.zeros(N_PIX)
    lines: list[tuple[float, float]] = []
    if n_e is None:
        n_e = float(np.exp(rng.uniform(np.log(5e16), np.log(5e17))))     # cm^-3
    if inst_fwhm is None:
        inst_fwhm = rng.uniform(0.25, 0.60)                               # nm
    sigma = inst_fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    ne_scale = n_e / 1e17

    conc: dict[str, float] = {}
    if use_elements:
        k = n_elements if n_elements is not None else int(rng.integers(3, 9))
        for el in rng.choice(ELEMENTS, size=k, replace=False):
            conc[str(el)] = float(np.exp(rng.uniform(np.log(0.01), np.log(1.0))))
    if forced:
        conc.update(forced)

    for el, c in conc.items():
        for wl, s in LINE_LIST[el]:
            area = c * s * float(np.exp(rng.normal(0.0, line_jitter)))
            gamma = 0.5 * STARK_W[wl] * ne_scale          # Lorentzian HWHM
            hw = 40.0 if el == "H I" else 15.0
            _add_voigt(spec, wl, area, sigma, gamma, hw)
            lines.append((wl, area))

    # Unlisted / minor lines at random positions
    n_extra = int(rng.poisson(n_extra_mean))
    ref = max([a for _, a in lines], default=1.0)
    if extra_max_rel is None:
        extra_max_rel = 0.3 if use_elements else 1.0
    for _ in range(n_extra):
        wl = rng.uniform(LAMBDA_MIN + 1.0, LAMBDA_MAX - 1.0)
        if exclude is not None:
            while abs(wl - exclude[0]) < exclude[1]:
                wl = rng.uniform(LAMBDA_MIN + 1.0, LAMBDA_MAX - 1.0)
        area = ref * float(np.exp(rng.uniform(np.log(0.005), np.log(extra_max_rel))))
        gamma = 0.5 * rng.uniform(0.005, 0.05) * ne_scale
        _add_voigt(spec, wl, area, sigma, gamma, 15.0)
        lines.append((wl, area))
    return spec, lines


def add_noise(rng: np.random.Generator, clean: np.ndarray, peak_counts: float,
              spikes: bool = True) -> np.ndarray:
    """Poisson-Gaussian detector noise plus optional single-pixel spikes."""
    gain = rng.uniform(1.0, 4.0)                 # counts per photo-electron
    read_sigma = rng.uniform(3.0, 20.0)          # counts
    y = gain * rng.poisson(np.clip(clean, 0, None) / gain) + rng.normal(0.0, read_sigma, clean.shape)
    if spikes and rng.random() < 0.2:
        for _ in range(int(rng.integers(1, 4))):
            y[rng.integers(0, N_PIX)] += rng.uniform(0.2, 1.0) * peak_counts
    return y


def simulate_spectrum(rng: np.random.Generator, peak_counts: float | None = None,
                      bg_ratio: float | None = None, use_elements: bool = True,
                      n_extra_mean: float = 20.0) -> dict:
    """One complete simulated spectrum. Returns dict with y, L, B (counts)."""
    if peak_counts is None:
        peak_counts = float(np.exp(rng.uniform(np.log(500.0), np.log(50000.0))))
    L, lines = sample_lines(rng, n_extra_mean=n_extra_mean, use_elements=use_elements)
    L *= peak_counts / L.max()
    B = sample_background(rng, peak_counts, bg_ratio)
    y = add_noise(rng, L + B, peak_counts)
    return {"y": y, "L": L, "B": B, "peak": peak_counts}


def make_dataset(n: int, seed: int, **kw) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    Y = np.empty((n, N_PIX), np.float32)
    L = np.empty((n, N_PIX), np.float32)
    B = np.empty((n, N_PIX), np.float32)
    P = np.empty(n, np.float32)
    for i in range(n):
        s = simulate_spectrum(rng, **kw)
        Y[i], L[i], B[i], P[i] = s["y"], s["L"], s["B"], s["peak"]
    return {"y": Y, "L": L, "B": B, "peak": P}


if __name__ == "__main__":
    import time
    t = time.time()
    d = make_dataset(200, 0)
    print(f"200 spectra in {time.time() - t:.2f}s; grid step {DLAMBDA:.4f} nm")


def add_noise_batch(rng: np.random.Generator, clean: np.ndarray, peak: np.ndarray,
                    spikes: bool = True) -> np.ndarray:
    """Vectorised version of add_noise for a batch (n, N_PIX); same distributions."""
    n = clean.shape[0]
    gain = rng.uniform(1.0, 4.0, size=(n, 1))
    read_sigma = rng.uniform(3.0, 20.0, size=(n, 1))
    y = gain * rng.poisson(np.clip(clean, 0, None) / gain) + rng.normal(0.0, 1.0, clean.shape) * read_sigma
    if spikes:
        for i in np.nonzero(rng.random(n) < 0.2)[0]:
            for _ in range(int(rng.integers(1, 4))):
                y[i, rng.integers(0, N_PIX)] += rng.uniform(0.2, 1.0) * peak[i]
    return y.astype(np.float32)
