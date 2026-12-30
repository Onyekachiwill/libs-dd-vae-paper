"""
make_figures.py
Builds every figure (PDF) and table (LaTeX) of the paper from results/*.json,
and writes results/numbers.tex: LaTeX macros for every number quoted in the
text, so the manuscript can never disagree with the results files.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from libs_sim import WAVELENGTH, sample_lines, sample_background, add_noise

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
TAB = os.path.join(ROOT, "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})
# Fixed categorical order (validated default palette), plus marker/linestyle as
# a secondary channel so identity never depends on colour alone.
STYLE = {
    "VAE":            dict(color="#257de0", marker="o", ls="-",  label="DD-VAE (ours)"),
    "DAE":            dict(color="#f47230", marker="s", ls="--", label="DAE (ablation)"),
    "Wavelet+ALS":    dict(color="#00b894", marker="^", ls="-.", label="Wavelet + ALS"),
    "Wavelet+airPLS": dict(color="#f2a600", marker="v", ls=":",  label="Wavelet + airPLS"),
    "SG+ALS":         dict(color="#ee7fac", marker="D", ls="-.", label="SG + ALS"),
    "SG+airPLS":      dict(color="#008a17", marker="P", ls=":",  label="SG + airPLS"),
    "Raw (local baseline)": dict(color="#7a7a7a", marker="x", ls="--", label="Raw, local baseline"),
}
METHODS = ["VAE", "DAE", "Wavelet+ALS", "Wavelet+airPLS", "SG+ALS", "SG+airPLS"]


def fmt(x, nd=3):
    return f"{x:.{nd}f}"


# ---------------------------------------------------------------------------
def fig_simulator():
    rng = np.random.default_rng(11)
    L, _ = sample_lines(rng, n_elements=5)
    L *= 3000 / L.max()
    B = sample_background(rng, 3000, bg_ratio=0.8)
    y = add_noise(rng, L + B, 3000)
    fig, ax = plt.subplots(3, 1, figsize=(6.6, 4.6), sharex=True)
    ax[0].plot(WAVELENGTH, L, color="#257de0", lw=0.8); ax[0].set_ylabel("Lines $L$\n(counts)")
    ax[1].plot(WAVELENGTH, B, color="#f47230", lw=1.2); ax[1].set_ylabel("Continuum $B$\n(counts)")
    ax[2].plot(WAVELENGTH, y, color="#555555", lw=0.5); ax[2].set_ylabel("Observed $y$\n(counts)")
    ax[2].set_xlabel("Wavelength (nm)")
    for a, t in zip(ax, ["(a)", "(b)", "(c)"]):
        a.text(0.005, 0.85, t, transform=a.transAxes, fontweight="bold")
    fig.savefig(os.path.join(FIG, "fig_simulator.pdf")); plt.close(fig)


def fig_examples():
    d = np.load(os.path.join(RES, "test_examples.npz"))
    u = np.load(os.path.join(RES, "test_uncertainty_examples.npz"))
    idx = [0, 3]
    fig, axes = plt.subplots(len(idx), 2, figsize=(7.0, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
    for r, i in enumerate(idx):
        a = axes[r, 0]
        a.plot(WAVELENGTH, d["y"][i], color="#b0b0b0", lw=0.5, label="Observed $y$")
        a.plot(WAVELENGTH, d["B"][i], color="black", lw=1.0, label="True $B$")
        a.plot(WAVELENGTH, d["VAE_B"][i], color=STYLE["VAE"]["color"], lw=1.2, ls="-", label="DD-VAE $\\hat B$")
        a.plot(WAVELENGTH, d["Wavelet_ALS_B"][i], color=STYLE["Wavelet+ALS"]["color"], lw=1.2, ls="-.", label="Wavelet+ALS $\\hat B$")
        a.set_ylabel("Counts")
        if r == 0:
            a.legend(loc="upper right", ncol=2, frameon=False)
        a.text(0.005, 0.92, f"({chr(97 + 2 * r)})", transform=a.transAxes, fontweight="bold")
        # zoom on the strongest true line
        pk = int(np.argmax(d["L"][i]))
        lo, hi = max(pk - 30, 0), min(pk + 30, len(WAVELENGTH))
        b = axes[r, 1]
        w = WAVELENGTH[lo:hi]
        b.fill_between(w, u["q05"][i][lo:hi], u["q95"][i][lo:hi], color=STYLE["VAE"]["color"], alpha=0.25, lw=0,
                       label="DD-VAE 90% band")
        b.plot(w, d["L"][i][lo:hi], color="black", lw=1.0, label="True $L$")
        b.plot(w, d["VAE_L"][i][lo:hi], color=STYLE["VAE"]["color"], lw=1.2, label="DD-VAE $\\hat L$")
        b.plot(w, d["Wavelet_ALS_L"][i][lo:hi], color=STYLE["Wavelet+ALS"]["color"], lw=1.1, ls="-.",
               label="Wavelet+ALS $\\hat L$")
        b.text(0.02, 0.92, f"({chr(98 + 2 * r)})", transform=b.transAxes, fontweight="bold")
        if r == 0:
            b.legend(loc="upper right", frameon=False, fontsize=6.5)
    axes[-1, 0].set_xlabel("Wavelength (nm)"); axes[-1, 1].set_xlabel("Wavelength (nm)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_examples.pdf")); plt.close(fig)


def _sweep(ax, block, xs, key, methods, xlabel):
    for m in methods:
        ys = [block[str(x)][m][key] for x in xs]
        st = STYLE[m]
        ax.plot(xs, ys, color=st["color"], ls=st["ls"], marker=st["marker"], ms=4, label=st["label"])
    ax.set_xscale("log"); ax.set_xlabel(xlabel)


def fig_sweeps(R):
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
    xs = [100, 300, 1000, 3000, 10000, 30000]
    _sweep(ax[0], R["snr"], xs, "rel_err_L_median", METHODS, "Peak line intensity (counts)")
    ax[0].axvspan(500, 50000, color="#e9f2fc", zorder=0, lw=0)
    ax[0].text(560, 0.97, "training range", transform=ax[0].get_xaxis_transform(), fontsize=6.5, va="top")
    ax[0].set_ylabel("Median relative error of $\\hat L$")
    ax[0].text(0.01, 1.02, "(a)", transform=ax[0].transAxes, fontweight="bold")
    xb = [0.1, 0.3, 1.0, 3.0, 10.0]
    _sweep(ax[1], R["bg"], xb, "rel_err_L_median", METHODS, "Background-to-peak ratio $r$")
    ax[1].axvspan(0.05, 3.0, color="#e9f2fc", zorder=0, lw=0)
    ax[1].text(0.01, 1.02, "(b)", transform=ax[1].transAxes, fontweight="bold")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(FIG, "fig_sweeps.pdf")); plt.close(fig)


def fig_calibration(R):
    C = R["calibration"]
    lv = np.array(C["levels"])
    show = ["VAE", "Wavelet+ALS", "Raw (local baseline)"]
    fig, ax = plt.subplots(1, len(show), figsize=(7.0, 2.4), sharey=True)
    for a, m in zip(ax, show):
        s = C["methods"][m]; st = STYLE[m]
        a.errorbar(lv * 100, s["means"], yerr=s["sds"], fmt=st["marker"], color=st["color"], ms=4,
                   capsize=2, lw=1)
        xx = np.linspace(0, lv.max(), 50)
        a.plot(xx * 100, s["slope"] * xx + s["intercept"], color=st["color"], lw=1, ls="-")
        t = C["methods"]["true_lines"]
        a.plot(xx * 100, t["slope"] * xx + t["intercept"], color="black", lw=0.8, ls=":")
        a.set_title(f"{st['label']}\n$R^2$ = {s['r2']:.3f}, LOD = {100 * s['lod']:.2f}%", fontsize=7.5)
        a.set_xlabel("Cu concentration (% of reference)")
    ax[0].set_ylabel("Net area, Cu I 324.75 nm (counts)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_calibration.pdf")); plt.close(fig)


def fig_uncertainty(R):
    U = R["uncertainty"]
    lv = [0.5, 0.8, 0.9, 0.95]
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    ax.plot([0.4, 1], [0.4, 1], color="black", lw=0.8, ls=":", label="Ideal")
    ax.plot(lv, [U["coverage_raw"][str(x)] for x in lv], color="#f47230", marker="s", ls="--", ms=4,
            label="Raw posterior")
    ax.plot(lv, [U["coverage_calibrated"][str(x)] for x in lv], color="#257de0", marker="o", ms=4,
            label=f"Recalibrated (c = {U['scale_c']:.2f})")
    ax.set_xlabel("Nominal coverage"); ax.set_ylabel("Empirical coverage (test peaks)")
    ax.set_xlim(0.4, 1); ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(os.path.join(FIG, "fig_uncertainty.pdf")); plt.close(fig)


def fig_rate_distortion(R):
    A = R["ablation"]
    runs = sorted([(v["beta"], v["kl_nats_test"], v["rel_err_L_median"]) for k, v in A.items() if k != "dae"])
    if not runs:
        return None
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    ax.plot([r[1] for r in runs], [r[2] for r in runs], color="#257de0", marker="o", ms=5)
    for b, k, e in runs:
        ax.annotate(f"$\\beta$ = {b:g}", (k, e), textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
    tk = [200, 500, 1000, 2000]
    ax.xaxis.set_major_locator(FixedLocator(tk)); ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in tk]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(180, 2400)
    ax.set_xlabel("Rate: KL$(q(z|y)\\,\\|\\,p(z))$ (nats / spectrum)")
    ax.set_ylabel("Distortion: test median $\\epsilon_L$")
    d = A["dae"]["rel_err_L_median"]
    ax.axhline(d, color="#f47230", ls="--", lw=1)
    ax.text(ax.get_xlim()[0], d, " DAE ($\\beta=0$)", va="bottom", fontsize=7, color="#333333")
    fig.savefig(os.path.join(FIG, "fig_rate_distortion.pdf")); plt.close(fig)
    return runs


def fig_training():
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    main = json.load(open(os.path.join(RES, "results.json")))["main_vae"]
    for name, m in [(main, "VAE"), ("dae", "DAE")]:
        h = json.load(open(os.path.join(RES, "models", f"{name}_history.json")))["history"]
        st = STYLE[m]
        ax.plot([r["epoch"] for r in h], [r["val_rel_err_L"] for r in h], color=st["color"], ls=st["ls"],
                label=st["label"])
    ax.set_xlabel("Epoch"); ax.set_ylabel("Val. median rel. error of $\\hat L$")
    ax.legend(frameon=False)
    fig.savefig(os.path.join(FIG, "fig_training.pdf")); plt.close(fig)


# ---------------------------------------------------------------------------
def table_main(R):
    T = R["test"]; O = R["ood_lines"]
    best = {k: min(T[m][k] for m in METHODS) for k in ["rel_err_L_median", "rel_err_B_median", "area_err_median_all",
                                                        "area_err_median_weak"]}
    best_hi = {k: max(T[m][k] for m in METHODS) for k in ["snr_db_median", "f1"]}
    best_ood = min(O[m]["rel_err_L_median"] for m in METHODS)

    def cell(v, b, nd=3):
        s = fmt(v, nd)
        return f"\\textbf{{{s}}}" if abs(v - b) < 1e-12 else s
    rows = []
    for m in METHODS:
        t = T[m]
        rows.append(" & ".join([
            STYLE[m]["label"],
            cell(t["rel_err_L_median"], best["rel_err_L_median"]),
            cell(t["rel_err_B_median"], best["rel_err_B_median"]),
            cell(t["snr_db_median"], best_hi["snr_db_median"], 1),
            cell(t["area_err_median_all"], best["area_err_median_all"]),
            cell(t["area_err_median_weak"], best["area_err_median_weak"]),
            cell(t["f1"], best_hi["f1"]),
            cell(O[m]["rel_err_L_median"], best_ood),
        ]) + r" \\")
    tex = (r"\begin{tabular}{lccccccc}" "\n" r"\toprule" "\n"
           r" & \multicolumn{6}{c}{In-distribution test set ($n=" + str(T["VAE"]["n"]) + r"$)} & OOD lines \\"
           "\n" r"\cmidrule(lr){2-7}\cmidrule(lr){8-8}" "\n"
           r"Method & $\epsilon_L\downarrow$ & $\epsilon_B\downarrow$ & SNR (dB)$\uparrow$ & "
           r"$\delta_A$ all$\downarrow$ & $\delta_A$ weak$\downarrow$ & F1$\uparrow$ & $\epsilon_L\downarrow$ \\" "\n"
           r"\midrule" "\n" + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
    open(os.path.join(TAB, "tab_main.tex"), "w").write(tex)


def table_calibration(R):
    C = R["calibration"]["methods"]
    order = ["true_lines", "VAE", "DAE", "Wavelet+ALS", "Wavelet+airPLS", "SG+ALS", "SG+airPLS", "Raw (local baseline)"]
    names = {"true_lines": "Noiseless lines (reference)"}
    rows = []
    for m in order:
        s = C[m]
        nm = names[m] if m in names else STYLE[m]["label"]
        rows.append(f"{nm} & {s['r2']:.4f} & {s['slope']:.0f} & {100 * s['lod']:.3f} & {100 * s['lod_regression']:.2f} & {s['rsd_mid_pct']:.1f} \\\\")
        if m == "true_lines":
            rows.append(r"\midrule")
    tex = (r"\begin{tabular}{lccccc}" "\n" r"\toprule" "\n"
           r"Method & $R^2$ & Slope (counts per unit $c$) & LOD$_{\mathrm{blank}}$ (\%) & LOD$_{\mathrm{reg}}$ (\%) & RSD at $c=2\%$ (\%) \\" "\n" r"\midrule" "\n"
           + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
    open(os.path.join(TAB, "tab_calibration.tex"), "w").write(tex)


def table_baseline_params():
    P = json.load(open(os.path.join(RES, "baseline_params.json")))
    rows = []
    for k in ["SG+ALS", "SG+airPLS", "Wavelet+ALS", "Wavelet+airPLS"]:
        p = P[k]
        dn = ", ".join(f"{a}={b}" for a, b in p["dn_kw"].items()).replace("_", r"\_")
        bg = ", ".join(f"{a}={b:g}" if isinstance(b, float) else f"{a}={b}" for a, b in p["bg_kw"].items()).replace("_", r"\_")
        rows.append(f"{STYLE[k]['label']} & {dn} & {bg} & {p['val_median_rel_err_L']:.3f} \\\\")
    tex = (r"\begin{tabular}{llll}" "\n" r"\toprule" "\n"
           r"Pipeline & Denoiser settings & Background settings & Val. $\epsilon_L$ \\" "\n" r"\midrule" "\n"
           + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
    open(os.path.join(TAB, "tab_baseline_params.tex"), "w").write(tex)


def table_lines():
    from libs_sim import LINE_LIST, STARK_W
    stages = {"Mg": ["II", "II", "I", "I"], "Ca": ["II", "II", "I"], "Sr": ["II", "II", "I"]}
    rows = []
    for el, lines in LINE_LIST.items():
        sym, *st0 = el.split()
        stg = stages[el] if el in stages else [st0[0]] * len(lines)
        wl = ", ".join(f"{w:.3f} ({g})" for (w, _), g in zip(lines, stg))
        st = ", ".join(f"{s:.2f}" for _, s in lines)
        rows.append(f"{sym} & {wl} & {st} \\\\")
    tex = (r"\begin{tabular}{lp{0.42\linewidth}p{0.28\linewidth}}" "\n" r"\toprule" "\n"
           r"Element & Air wavelength, nm (ionisation stage) & Relative strength $s_k$ \\" "\n" r"\midrule" "\n"
           + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
    open(os.path.join(TAB, "tab_lines.tex"), "w").write(tex)
    return sum(len(v) for v in LINE_LIST.values()), len(LINE_LIST)


def table_ablation(R):
    A = R["ablation"]
    order = sorted(A, key=lambda k: A[k]["beta"])
    rows = []
    for k in order:
        a = A[k]
        kl = "--" if a["kl_nats_test"] is None else f"{a['kl_nats_test']:.0f}"
        name = "DAE ($\\beta=0$)" if k == "dae" else f"DD-VAE, $\\beta={a['beta']:g}$"
        if k == R["main_vae"]:
            name += "$^{\\ast}$"
        rows.append(f"{name} & {kl} & {a['best_val_rel_err_L']:.3f} & {a['rel_err_L_median']:.3f} & {a['rel_err_B_median']:.3f} & "
                    f"{a['area_err_median_weak']:.3f} & {100 * a['area_bias_median_weak']:+.1f} & {a['f1']:.3f} \\\\")
    tex = (r"\begin{tabular}{lccccccc}" "\n" r"\toprule" "\n"
           r"Model & Rate (nats) & Val. $\epsilon_L$ & $\epsilon_L$ & $\epsilon_B$ & $\delta_A$ weak & Bias weak (\%) & F1 \\" "\n"
           r"\midrule" "\n" + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
    open(os.path.join(TAB, "tab_ablation.tex"), "w").write(tex)


def numbers(R, rd):
    T = R["test"]; U = R["uncertainty"]; C = R["calibration"]["methods"]
    bestbase = min(["Wavelet+ALS", "Wavelet+airPLS", "SG+ALS", "SG+airPLS"], key=lambda m: T[m]["rel_err_L_median"])
    N = {}
    N["BestBaseName"] = STYLE[bestbase]["label"]
    N["MainBeta"] = f"{R['ablation'][R['main_vae']]['beta']:g}"
    for tag, m in [("VAE", "VAE"), ("DAE", "DAE"), ("Base", bestbase)]:
        t = T[m]
        N[f"{tag}RelL"] = fmt(t["rel_err_L_median"]); N[f"{tag}RelB"] = fmt(t["rel_err_B_median"])
        N[f"{tag}Snr"] = fmt(t["snr_db_median"], 1); N[f"{tag}Area"] = fmt(t["area_err_median_all"])
        N[f"{tag}AreaWeak"] = fmt(t["area_err_median_weak"]); N[f"{tag}Fone"] = fmt(t["f1"])
        N[f"{tag}Prec"] = fmt(t["precision"]); N[f"{tag}Rec"] = fmt(t["recall"])
        N[f"{tag}OodRelL"] = fmt(R["ood_lines"][m]["rel_err_L_median"])
        N[f"{tag}MsPerSpec"] = fmt(R["timing_ms_per_spectrum"][m], 2)
        N[f"{tag}CalRtwo"] = fmt(C[m]["r2"], 4); N[f"{tag}CalLod"] = fmt(100 * C[m]["lod"], 3)
        N[f"{tag}CalRsd"] = fmt(C[m]["rsd_mid_pct"], 1)
        N[f"{tag}CalLodReg"] = fmt(100 * C[m]["lod_regression"], 2)
        N[f"{tag}BiasWeak"] = fmt(100 * t["area_bias_median_weak"], 1)
        N[f"{tag}BiasStrong"] = fmt(100 * t["area_bias_median_strong"], 1)
        N[f"{tag}AreaStrong"] = fmt(t["area_err_median_strong"])
        N[f"{tag}SnrHundred"] = fmt(R["snr"]["100"][m]["rel_err_L_median"])
        N[f"{tag}SnrThirtyK"] = fmt(R["snr"]["30000"][m]["rel_err_L_median"])
        N[f"{tag}BgTen"] = fmt(R["bg"]["10.0"][m]["rel_err_L_median"])
    N["RawCalLodReg"] = fmt(100 * C["Raw (local baseline)"]["lod_regression"], 2)
    N["TrueCalLodReg"] = fmt(100 * C["true_lines"]["lod_regression"], 3)
    bases = ["Wavelet+ALS", "Wavelet+airPLS", "SG+ALS", "SG+airPLS"]
    for metric, nm in [("area_err_median_all", "AreaAll"), ("area_err_median_weak", "AreaWeak"),
                       ("rel_err_B_median", "RelB"), ("f1", "Fone")]:
        pick = (max if metric == "f1" else min)(bases, key=lambda b: T[b][metric])
        N[f"BaseBest{nm}"] = fmt(T[pick][metric]); N[f"BaseBest{nm}Name"] = STYLE[pick]["label"]
    pw = min(bases, key=lambda b: T[b]["area_err_median_weak"])
    N["BaseBestAreaWeakBias"] = fmt(100 * T[pw]["area_bias_median_weak"], 1)
    po = min(bases, key=lambda b: R["ood_lines"][b]["rel_err_L_median"])
    N["BaseBestOod"] = fmt(R["ood_lines"][po]["rel_err_L_median"]); N["BaseBestOodName"] = STYLE[po]["label"]
    pc = min(bases, key=lambda b: C[b]["lod"])
    N["BaseBestLod"] = fmt(100 * C[pc]["lod"], 3); N["BaseBestLodName"] = STYLE[pc]["label"]
    N["BaseBestLodReg"] = fmt(100 * min(C[b]["lod_regression"] for b in bases), 2)
    pr = max(bases, key=lambda b: C[b]["r2"])
    N["BaseBestRtwo"] = fmt(C[pr]["r2"], 4); N["BaseBestRtwoName"] = STYLE[pr]["label"]
    N["LodRatioBest"] = fmt(C[pc]["lod"] / C["VAE"]["lod"], 1)
    N["RawCalRtwo"] = fmt(C["Raw (local baseline)"]["r2"], 4); N["RawCalLod"] = fmt(100 * C["Raw (local baseline)"]["lod"], 3)
    N["TrueCalRtwo"] = fmt(C["true_lines"]["r2"], 4); N["TrueCalLod"] = fmt(100 * C["true_lines"]["lod"], 4)
    N["RelLReductionPct"] = fmt(100 * (1 - T["VAE"]["rel_err_L_median"] / T[bestbase]["rel_err_L_median"]), 0)
    N["RelBReductionPct"] = fmt(100 * (1 - T["VAE"]["rel_err_B_median"] / T[bestbase]["rel_err_B_median"]), 0)
    N["LodRatio"] = fmt(C[bestbase]["lod"] / C["VAE"]["lod"], 1)
    N["NTestPeaks"] = str(T["VAE"]["n_peaks"]); N["NTestWeak"] = str(T["VAE"]["n_weak"])
    N["UncC"] = fmt(U["scale_c"], 2)
    for lvl in ["0.5", "0.8", "0.9", "0.95"]:
        k = lvl.replace("0.", "").replace("95", "NinetyFive").replace("9", "Ninety").replace("8", "Eighty").replace("5", "Fifty")
        N[f"CovRaw{k}"] = fmt(100 * U["coverage_raw"][lvl], 1)
        N[f"CovCal{k}"] = fmt(100 * U["coverage_calibrated"][lvl], 1)
    N["UncNPeaksTest"] = str(U["n_peaks_test"]); N["UncNPeaksVal"] = str(U["n_peaks_val"])
    for p in ["100", "300", "30000"]:
        w = {"100": "Hundred", "300": "ThreeHundred", "30000": "ThirtyK"}[p]
        N[f"SnrVAE{w}"] = fmt(R["snr"][p]["VAE"]["rel_err_L_median"])
        N[f"SnrBase{w}"] = fmt(R["snr"][p][bestbase]["rel_err_L_median"])
    for b in ["10.0"]:
        N["BgTenVAE"] = fmt(R["bg"][b]["VAE"]["rel_err_L_median"]); N["BgTenBase"] = fmt(R["bg"][b][bestbase]["rel_err_L_median"])
    h = json.load(open(os.path.join(RES, "models", f"{R['main_vae']}_history.json")))
    N["VAEKl"] = fmt(h["history"][-1]["kl_nats"], 0)
    N["EpochSec"] = fmt(np.mean([r["sec"] for r in h["history"]]), 0)
    if rd:
        for b, k, e in rd:
            tag = {0.1: "PointOne", 1.0: "One", 10.0: "Ten"}[b]
            N[f"RdBeta{tag}"] = f"{b:g}"
            N[f"RdKl{tag}"] = fmt(k, 0); N[f"RdErr{tag}"] = fmt(e)
            key = f"vae_b{b:g}"
            N[f"RdBias{tag}"] = fmt(100 * R["ablation"][key]["area_bias_median_weak"], 1)
            N[f"RdAreaWeak{tag}"] = fmt(R["ablation"][key]["area_err_median_weak"])
    nl, ns = table_lines()
    N["NLines"] = str(nl); N["NSpecies"] = str(ns)
    with open(os.path.join(RES, "numbers.tex"), "w") as f:
        f.write("% Auto-generated by code/make_figures.py from results/*.json. Do not edit by hand.\n")
        for k, v in N.items():
            if v.startswith("-") and v[1:2].isdigit():
                v = "\\textminus " + v[1:]          # typographic minus in running text
            f.write(f"\\newcommand{{\\num{k}}}{{{v}}}\n")
    return N


if __name__ == "__main__":
    R = json.load(open(os.path.join(RES, "results.json")))
    fig_simulator(); fig_examples(); fig_sweeps(R); fig_calibration(R); fig_uncertainty(R); fig_training()
    rd = fig_rate_distortion(R)
    table_main(R); table_calibration(R); table_baseline_params(); table_ablation(R)
    N = numbers(R, rd)
    for k, v in N.items():
        print(k, v)
