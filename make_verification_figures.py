#!/usr/bin/env python
"""Figures for the verification-suite analyses (GPD GoF and low-FPR calibration).

  fig12_gpd_gof     Three panels: QQ plot of benign-tail exceedances vs the
                    fitted GPD, mean-excess curve, and GPD shape (xi) stability
                    across POT levels. Both regimes overlaid.
  fig13_low_fpr     Realized vs target false-alarm rate for the EVT (GPD/POT)
                    detector and the empirical percentile baseline at targets
                    0.01 / 0.001 / 0.0005, with the percentile's degenerate
                    region marked. Both regimes.

Renders colour and `_gray` variants, matching the make_figures.py house style
(Okabe-Ito, redundant marker/linestyle encodings).
"""
from __future__ import annotations
import glob
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent
FIGDIR = REPO / "paper" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

INK, MUTED = "#1a1a1a", "#6b7280"
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 12, "axes.titlecolor": INK,
    "axes.labelsize": 12, "axes.labelcolor": INK, "axes.labelweight": "medium",
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": MUTED, "ytick.labelcolor": MUTED,
    "legend.fontsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9aa0aa", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.alpha": 0.22, "grid.linewidth": 0.6,
    "axes.axisbelow": True,
})

C_COLOR = {"bal": "#0072B2", "imb": "#D55E00", "evt": "#009E73",
           "pct": "#E69F00", "line": "#444444"}
C_GRAY = {"bal": "#333333", "imb": "#9a9a9a", "evt": "#2b2b2b",
          "pct": "#8a8a8a", "line": "#6b6b6b"}
C, SUFFIX = dict(C_COLOR), ""

MARK = {"bal": "o", "imb": "s"}
LS = {"evt": "-", "pct": "--"}


def _titles(fig, main, sub, y_main=1.06, y_sub=1.00):
    fig.suptitle(main, fontsize=14, fontweight="bold", color=INK, y=y_main)
    fig.text(0.5, y_sub, sub, ha="center", va="top", fontsize=10.5, color=MUTED)


def _save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / f"{name}{SUFFIX}.{ext}")
    plt.close(fig)
    print(f"  wrote paper/figures/{name}{SUFFIX}.png (+.pdf)")


def load_latest(regime):
    files = sorted(glob.glob(str(REPO / "results" / f"verification_cic-ids2017_{regime}_2*.json")))
    if not files:
        raise SystemExit(f"no verification results for {regime}")
    return json.loads(Path(files[-1]).read_text())


def fig12(aggs):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    regimes = [("bal", "Balanced"), ("imb", "Natural imbalance")]

    ax = axes[0]
    lim = 0.0
    for key, label in regimes:
        seeds = aggs[key]["per_seed"]
        emp = np.mean([s["gof"]["qq_emp"] for s in seeds], axis=0)
        theo = np.mean([s["gof"]["qq_theo"] for s in seeds], axis=0)
        ax.plot(theo, emp, MARK[key], ms=4.5, color=C[key], alpha=0.9, label=label)
        lim = max(lim, float(theo.max()), float(emp.max()))
    ax.plot([0, lim * 1.05], [0, lim * 1.05], color=C["line"], lw=1.0, ls=":")
    ax.set_xlabel("GPD theoretical quantile")
    ax.set_ylabel("Empirical exceedance quantile")
    ax.set_title("QQ: benign tail vs fitted GPD")
    ax.legend(frameon=False)

    ax = axes[1]
    for key, label in regimes:
        seeds = aggs[key]["per_seed"]
        levels = np.array(seeds[0]["gof"]["mean_excess_levels"])
        curves = np.array([[np.nan if v is None else v for v in s["gof"]["mean_excess"]]
                           for s in seeds], dtype=float)
        mean = np.nanmean(curves, axis=0)
        sd = np.nanstd(curves, axis=0)
        ax.plot(levels, mean, MARK[key] + "-", ms=4, lw=1.4, color=C[key], label=label)
        ax.fill_between(levels, mean - sd, mean + sd, color=C[key], alpha=0.15, lw=0)
    ax.set_xlabel("Benign-quantile threshold u")
    ax.set_ylabel("Mean excess E[d − u | d > u]")
    ax.set_title("Mean-excess curve")

    ax = axes[2]
    for key, label in regimes:
        rows = aggs[key]["pot_sensitivity"]
        lv = [r["level"] for r in rows]
        xi = [r["xi"]["mean"] for r in rows]
        err = [r["xi"]["ci95_half"] for r in rows]
        ax.errorbar(lv, xi, yerr=err, fmt=MARK[key] + "-", ms=4.5, lw=1.4,
                    capsize=3, color=C[key], label=label)
    ax.axhline(0.0, color=C["line"], lw=0.9, ls=":")
    ax.set_xlabel("POT level (benign quantile)")
    ax.set_ylabel("Fitted GPD shape ξ")
    ax.set_title("Shape stability across POT levels")

    _titles(fig, "GPD goodness of fit on hyperbolic benign-tail distances",
            "CIC-IDS2017, 10 seeds; points/curves are seed means (band/bars: ±SD or 95% CI)")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save(fig, "fig12_gpd_gof")


def fig13(aggs):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, (key, label) in zip(axes, [("bal", "Balanced"), ("imb", "Natural imbalance")]):
        rows = aggs[key]["low_fpr"]
        t = np.array([r["target_fpr"] for r in rows])
        for det, name in (("evt", "EVT (GPD/POT)"), ("pct", "Percentile")):
            f = np.array([r[f"{det}_fpr"]["mean"] for r in rows])
            e = np.array([r[f"{det}_fpr"]["ci95_half"] for r in rows])
            shown = np.maximum(f, 2e-5)  # log floor for zero realizations
            ax.errorbar(t, shown, yerr=np.minimum(e, shown * 0.95), fmt=MARK[key] + LS[det],
                        ms=5, lw=1.5, capsize=3, color=C[det], label=name)
            for ti, fi in zip(t, f):
                if fi == 0.0:
                    ax.annotate("0", (ti, 2e-5), textcoords="offset points",
                                xytext=(0, -12), ha="center", fontsize=8.5, color=C[det])
        n_deg = {r["target_fpr"]: r["pct_degenerate_count"] for r in rows}
        seeds_n = len(aggs[key]["seeds"])
        for ti in t:
            if n_deg.get(ti, 0) > 0:
                ax.annotate(f"degenerate {n_deg[ti]}/{seeds_n}",
                            (ti, 2e-5), textcoords="offset points", xytext=(0, 24),
                            ha="center", fontsize=8.5, color=C["pct"])
        lo, hi = 1.5e-5, 4e-2
        ax.plot([lo, hi], [lo, hi], color=C["line"], lw=1.0, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(2.5e-4, 2e-2); ax.set_ylim(lo, hi)
        ax.set_xlabel("Target false-alarm rate q")
        ax.set_title(label)
    axes[0].set_ylabel("Realized false-alarm rate (test)")
    axes[0].legend(frameon=False, loc="upper left")
    _titles(fig, "Calibration at shrinking false-alarm targets",
            "CIC-IDS2017, hyperbolic scores, 10 seeds; dotted line = perfect calibration; "
            "\"0\" marks zero realized false alarms")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    _save(fig, "fig13_low_fpr")


def main():
    global C, SUFFIX
    aggs = {"bal": load_latest("balanced"), "imb": load_latest("imbalanced")}
    for palette, suffix in ((C_COLOR, ""), (C_GRAY, "_gray")):
        C.clear(); C.update(palette); SUFFIX = suffix
        fig12(aggs)
        fig13(aggs)


if __name__ == "__main__":
    main()
