#!/usr/bin/env python
"""
Generate publication-quality figures for the paper.

Figures (saved to paper/figures/ as both .png for Markdown and .pdf for LaTeX):
  fig1_prauc_ci        Grouped PR-AUC bars with 95% CI (balanced + imbalanced).
  fig2_paired_delta    Forest plot of paired hyperbolic-minus-Euclidean ΔPR-AUC.
  fig3_embedding_pca   PCA projection of hyperbolic test embeddings (benign vs attack).
  fig4_evt_gpd         EVT mechanism: benign/attack distance histograms + GPD tail + thresholds.
  fig5_roc_pr          ROC and PR curves, hyperbolic vs Euclidean EVT detector.

Design follows Gestalt principles: a single colour per geometry reused across every
figure (similarity), bars grouped by detector (proximity), panels per regime
(common region), de-emphasised spines/gridlines (figure-ground), and direct
labelling over legends where possible. Colours are the Okabe-Ito colour-blind-safe set.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_curve, roc_curve, auc

from src.data_loader import DataLoader
from src.evt import POTAnomalyDetector
from src.experiment import TrainConfig, _proba_and_embeddings, _train, set_seed
from src.models import EuclideanIDS, HyperbolicIDS

FIGDIR = REPO / "paper" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito palette (colour-blind safe), reused consistently.
C = {
    "hyper": "#0072B2",   # blue  = hyperbolic
    "eucl": "#E69F00",    # orange = Euclidean
    "benign": "#56B4E9",  # light blue
    "attack": "#D55E00",  # vermilion
    "gpd": "#009E73",     # green
    "line": "#444444",
}

INK = "#1a1a1a"      # darkest: axis labels (high in the hierarchy)
MUTED = "#6b7280"    # muted gray: tick numbers / subtitles (low in the hierarchy)

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "font.size": 11,
    # Visual hierarchy: bold large title (set per-figure) > dark axis labels >
    # muted, smaller tick numbers.
    "axes.titlesize": 12, "axes.titlecolor": INK,
    "axes.labelsize": 12, "axes.labelcolor": INK, "axes.labelweight": "medium",
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": MUTED, "ytick.labelcolor": MUTED,
    "legend.fontsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9aa0aa", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.alpha": 0.22, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "hatch.linewidth": 0.7,
})

# Redundant (grayscale-safe) encodings: every colour pairing is also distinguished
# by a hatch (bars), a line style + marker (curves), or a marker shape (points), so
# the figures read correctly in black-and-white print as well as in colour.
HATCH = {"hyperbolic": "", "euclidean": "///"}
BASELINE_HATCH = ["....", "xxxx", "\\\\\\"]   # Isolation Forest, OCSVM, raw POT

# Two palettes: the colour set (Okabe-Ito) and a pre-flattened grayscale set with
# distinct luminances. Figures are rendered twice so a colour version AND a
# print-safe `_gray` version exist; the redundant hatch/marker/line encodings carry
# the message in both.
C_COLOR = dict(C)
C_GRAY = {"hyper": "#333333", "eucl": "#9a9a9a", "benign": "#9a9a9a",
          "attack": "#2b2b2b", "gpd": "#404040", "line": "#6b6b6b"}
SUFFIX = ""

def _use_palette(palette, suffix):
    """Swap the active colour palette and output-name suffix in place."""
    global SUFFIX
    C.clear(); C.update(palette); SUFFIX = suffix

DET_LABELS = {"neural_classifier": "Classifier",
              "evt_gpd_detector": "EVT (GPD/POT)",
              "percentile_detector": "Percentile"}


def _titles(fig, main, sub, y_main=1.04, y_sub=0.99):
    """Bold figure title + lighter, smaller subtitle (visual hierarchy)."""
    fig.suptitle(main, fontsize=14, fontweight="bold", color=INK, y=y_main)
    fig.text(0.5, y_sub, sub, ha="center", va="top", fontsize=10.5, color=MUTED)


def _save(fig, name):
    name = name + SUFFIX
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote paper/figures/{name}.png (+.pdf)")


def _load_aggregates(dataset="cic-ids2017"):
    out = {}
    for mode in ("balanced", "imbalanced"):
        files = sorted(f for f in glob.glob(
            str(REPO / "results" / f"multiseed_{dataset}_{mode}_*.json"))
            if "_day_" not in Path(f).name)
        if files:
            out[mode] = json.load(open(files[-1]))
    return out


# --------------------------------------------------------------------------- #
def fig1_prauc_ci(agg):
    dets = ["neural_classifier", "evt_gpd_detector", "percentile_detector"]
    modes = [m for m in ("balanced", "imbalanced") if m in agg]
    fig, axes = plt.subplots(1, len(modes), figsize=(10.5, 4.2), sharey=True)
    if len(modes) == 1:
        axes = [axes]
    x = np.arange(len(dets)); w = 0.38
    for ax, mode in zip(axes, modes):
        m = agg[mode]["metrics"]
        for i, (geom, key) in enumerate([("Hyperbolic", "hyperbolic"), ("Euclidean", "euclidean")]):
            means = [m[key][d]["pr_auc"]["mean"] for d in dets]
            errs = [m[key][d]["pr_auc"]["ci95_half"] for d in dets]
            ax.bar(x + (i - 0.5) * w, means, w, yerr=errs, capsize=4,
                   color=C["hyper"] if key == "hyperbolic" else C["eucl"],
                   hatch=HATCH[key], edgecolor="white", linewidth=0.7, label=geom)
        # significance star on the EVT/percentile pairs
        for j, d in enumerate(dets):
            p = agg[mode]["paired_hyperbolic_minus_euclidean"][d]["pr_auc"].get("paired_t_p_value", 1)
            if p is not None and p < 0.05:
                top = max(m["hyperbolic"][d]["pr_auc"]["mean"], m["euclidean"][d]["pr_auc"]["mean"])
                ax.text(x[j], min(top + 0.06, 1.02), "*", ha="center", fontsize=15, color=C["line"])
        ax.set_xticks(x)
        ax.set_xticklabels([DET_LABELS[d] for d in dets], rotation=0, fontsize=9.5)
        ax.set_title(f"{mode.capitalize()} regime", color=MUTED, fontsize=11)
        ax.set_ylim(0.4, 1.05)
    axes[0].set_ylabel("PR-AUC (mean ± 95% CI)")
    handles, labels = axes[0].get_legend_handles_labels()
    # Figure-level legend BELOW the panels so it clears both the bars and the
    # per-panel regime titles.
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02),
               ncol=2, frameon=False)
    _titles(fig, "Detection quality by geometry and detector",
            "PR-AUC (mean ± 95% CI, 10 seeds); ★ marks a paired difference significant at p<0.05",
            y_main=1.02, y_sub=0.96)
    fig.subplots_adjust(bottom=0.18)
    _save(fig, "fig1_prauc_ci")


def fig2_paired_delta(agg):
    dets = ["neural_classifier", "evt_gpd_detector", "percentile_detector"]
    rows, labels, colors = [], [], []
    for mode in ("imbalanced", "balanced"):
        if mode not in agg:
            continue
        for d in reversed(dets):
            b = agg[mode]["paired_hyperbolic_minus_euclidean"][d]["pr_auc"]
            rows.append((b["mean_delta"], b["ci95_half"], b.get("ci_excludes_zero", False)))
            labels.append(f"{DET_LABELS[d]}  ({mode})")
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    y = np.arange(len(rows))
    for i, (mean, half, sig) in enumerate(rows):
        # Significance is encoded twice: colour (green) AND marker (filled circle vs
        # open square), so it survives grayscale printing.
        col = C["gpd"] if sig else C["line"]
        ax.errorbar(mean, y[i], xerr=half, color=col, ecolor=col, capsize=4, lw=2,
                    marker="o" if sig else "s", markersize=8,
                    markerfacecolor=col if sig else "white", markeredgecolor=col,
                    markeredgewidth=1.6)
    ax.axvline(0, color=C["attack"], ls="--", lw=1.2, alpha=0.8)
    ax.set_yticks(y); ax.set_yticklabels(labels, color=INK, fontsize=10)
    ax.set_xlabel("Paired ΔPR-AUC  (hyperbolic − Euclidean)")
    _titles(fig, "Hyperbolic advantage isolates to the EVT/percentile detectors",
            "Paired ΔPR-AUC; green = 95% CI excludes 0; dashed line = no difference",
            y_main=1.05, y_sub=0.99)
    _save(fig, "fig2_paired_delta")


def _train_one(ds, cfg, klass, **kw):
    set_seed(cfg.seed)
    model = klass(ds.n_features, cfg.hidden_dims, cfg.embedding_dim, **kw)
    model, _ = _train(model, ds, cfg)
    _, train_emb = _proba_and_embeddings(model, ds.X_train, cfg.device)
    proba, test_emb = _proba_and_embeddings(model, ds.X_test, cfg.device)
    with torch.no_grad():
        ref = model.centroid(train_emb[torch.as_tensor(ds.y_train == 0)])
        train_d = model.anomaly_distance(train_emb, ref).cpu().numpy().ravel()
        test_d = model.anomaly_distance(test_emb, ref).cpu().numpy().ravel()
    return {"proba": proba, "test_emb": test_emb.cpu().numpy(),
            "train_d": train_d, "test_d": test_d}


def fig3_embedding_pca(run, y_test):
    emb2 = PCA(n_components=2).fit_transform(run["test_emb"])
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    # Marker shape (circle vs triangle) + colour, so classes separate in grayscale.
    for lab, name, col, mk in [(0, "Benign", C["benign"], "o"), (1, "Attack", C["attack"], "^")]:
        pts = emb2[y_test == lab]
        ax.scatter(pts[:, 0], pts[:, 1], s=14, alpha=0.5, c=col, label=name,
                   marker=mk, edgecolors="none")
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, markerscale=1.6)
    _titles(fig, "Hyperbolic embedding separates benign and attack flows",
            "PCA projection of the 16-D Poincaré embeddings", y_main=1.02, y_sub=0.96)
    _save(fig, "fig3_embedding_pca")


def fig4_evt_gpd(run, y_train, y_test, cfg):
    det = POTAnomalyDetector(cfg.evt_init_level, cfg.evt_target_fpr).fit(run["train_d"][y_train == 0])
    d = run["test_d"]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    bins = np.linspace(d.min(), np.percentile(d, 99.5), 60)
    ax.hist(d[y_test == 0], bins=bins, density=True, color=C["benign"], alpha=0.75, label="Benign")
    ax.hist(d[y_test == 1], bins=bins, density=True, color=C["attack"], alpha=0.5,
            hatch="///", edgecolor=C["attack"], label="Attack")  # hatch ⇒ grayscale-distinct
    # GPD tail overlay (scaled by exceedance rate), on x > POT threshold t
    if det.fit_ok_:
        from scipy.stats import genpareto
        xs = np.linspace(det.t_, bins[-1], 200)
        rate = det.n_peaks_ / det.n_
        pdf = rate * genpareto.pdf(xs - det.t_, det.shape_, loc=0, scale=det.scale_)
        ax.plot(xs, pdf, color=C["gpd"], lw=2.4, label="Fitted GPD tail")
    ax.axvline(det.t_, color=C["line"], ls=":", lw=1.4, label=f"POT level (95th pct)")
    ax.axvline(det.threshold_, color=C["attack"], ls="--", lw=1.8,
               label=f"GPD threshold z_q (FPR={cfg.evt_target_fpr:g})")
    ax.set_xlabel("Distance to benign centroid (hyperbolic)")
    ax.set_ylabel("Density")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9)
    _titles(fig, "EVT sets a calibrated detection threshold",
            "A GPD fit to the benign-distance tail; target false-alarm rate 1%",
            y_main=1.04, y_sub=0.975)
    _save(fig, "fig4_evt_gpd")


def fig5_roc_pr(hyp, eucl, y_test):
    fig, (axr, axp) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    # Line style + marker per geometry (solid/circle vs dashed/square) so the two
    # curves are distinguishable without colour.
    styles = [(hyp, "Hyperbolic EVT", C["hyper"], "-", "o"),
              (eucl, "Euclidean EVT", C["eucl"], "--", "s")]
    for run, name, col, ls, mk in styles:
        s = run["test_d"]  # higher distance = more anomalous
        fpr, tpr, _ = roc_curve(y_test, s)
        axr.plot(fpr, tpr, color=col, lw=2.2, ls=ls, marker=mk, markevery=0.12,
                 markersize=5, label=f"{name} (AUC={auc(fpr,tpr):.3f})")
        prec, rec, _ = precision_recall_curve(y_test, s)
        axp.plot(rec, prec, color=col, lw=2.2, ls=ls, marker=mk, markevery=0.12,
                 markersize=5, label=f"{name} (AUC={auc(rec,prec):.3f})")
    axr.plot([0, 1], [0, 1], ls="--", color=C["line"], lw=1, alpha=0.6)
    axr.set_xlabel("False positive rate"); axr.set_ylabel("True positive rate")
    axr.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="0.8")
    base = float((y_test == 1).mean())
    axp.axhline(base, ls="--", color=C["line"], lw=1, alpha=0.6, label=f"Prevalence ({base:.2f})")
    axp.set_xlabel("Recall"); axp.set_ylabel("Precision")
    axp.set_ylim(0.0, 1.02)
    axp.set_title("Precision–Recall", color=MUTED, fontsize=11)
    # Lower-CENTER: the PR curves drop steeply at both recall≈0 and recall≈1, so the
    # left/right corners clash with the curves; the mid-recall, low-precision band is empty.
    axp.legend(loc="lower center", frameon=True, framealpha=0.92, edgecolor="0.8")
    axr.set_title("ROC", color=MUTED, fontsize=11)
    _titles(fig, "Hyperbolic geometry improves the benign-tail EVT detector",
            "ROC and precision-recall on test flows, hyperbolic vs Euclidean embedding distances",
            y_main=1.07, y_sub=1.0)
    _save(fig, "fig5_roc_pr")


def fig6_baselines(agg):
    """PR-AUC of hyperbolic/Euclidean EVT vs established raw-feature baselines."""
    modes = [m for m in ("balanced", "imbalanced") if m in agg]
    labels = ["Hyperbolic\nEVT", "Euclidean\nEVT", "Isolation\nForest", "One-Class\nSVM", "Raw-Eucl.\nPOT"]
    keys = ["hyp_evt", "euc_evt", "isolation_forest", "one_class_svm", "raw_euclidean_pot"]
    cols = [C["hyper"], C["eucl"], C["line"], C["line"], C["line"]]
    fig, axes = plt.subplots(1, len(modes), figsize=(11, 4.4), sharey=True)
    if len(modes) == 1:
        axes = [axes]
    for ax, mode in zip(axes, modes):
        d = agg[mode]
        vals = [d["metrics"]["hyperbolic"]["evt_gpd_detector"]["pr_auc"]["mean"],
                d["metrics"]["euclidean"]["evt_gpd_detector"]["pr_auc"]["mean"]]
        errs = [d["metrics"]["hyperbolic"]["evt_gpd_detector"]["pr_auc"]["ci95_half"],
                d["metrics"]["euclidean"]["evt_gpd_detector"]["pr_auc"]["ci95_half"]]
        for k in keys[2:]:
            vals.append(d["baselines"][k]["pr_auc"]["mean"])
            errs.append(d["baselines"][k]["pr_auc"]["ci95_half"])
        x = np.arange(len(keys))
        bars = ax.bar(x, vals, 0.62, yerr=errs, capsize=4, color=cols,
                      edgecolor="white", linewidth=0.7)
        for b, h in zip(bars, ["", "///"] + BASELINE_HATCH):  # grayscale-distinct fills
            b.set_hatch(h)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_title(f"{mode.capitalize()} regime", color=MUTED, fontsize=11)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("PR-AUC (mean ± 95% CI)")
    _titles(fig, "Hyperbolic-EVT vs established anomaly-detection baselines",
            "On raw flow features (10 seeds); the supervised-embedding EVT detector leads the standard one-class methods",
            y_main=1.02, y_sub=0.96)
    _save(fig, "fig6_baselines")


def fig7_day_holdout(rand_agg, day_agg):
    """PR-AUC under random vs leakage-resistant day-holdout splits."""
    dets = ["neural_classifier", "evt_gpd_detector", "percentile_detector"]
    names = ["Classifier", "EVT (GPD/POT)", "Percentile"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, agg, title in [(axes[0], rand_agg, "Random split"), (axes[1], day_agg, "Day-holdout split")]:
        x = np.arange(len(dets)); w = 0.38
        for i, (lab, key) in enumerate([("Hyperbolic", "hyperbolic"), ("Euclidean", "euclidean")]):
            means = [agg["metrics"][key][d]["pr_auc"]["mean"] for d in dets]
            errs = [agg["metrics"][key][d]["pr_auc"]["ci95_half"] for d in dets]
            ax.bar(x + (i - 0.5) * w, means, w, yerr=errs, capsize=4,
                   color=C["hyper"] if key == "hyperbolic" else C["eucl"],
                   hatch=HATCH[key], edgecolor="white", linewidth=0.7, label=lab)
        ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
        ax.set_title(title, color=MUTED, fontsize=11); ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("PR-AUC (mean ± 95% CI)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False)
    _titles(fig, "Leakage-resistant (day-holdout) evaluation",
            "Absolute PR-AUC drops on unseen days; the hyperbolic EVT advantage persists, but the classifier reverses to favour Euclidean",
            y_main=1.02, y_sub=0.96)
    fig.subplots_adjust(bottom=0.16)
    _save(fig, "fig7_day_holdout")


def fig8_hyperbolicity_sensitivity(agg):
    """delta_rel vs subsample size with a feature-shuffled control."""
    mode = "balanced" if "balanced" in agg else list(agg)[0]
    s = agg[mode]["hyperbolicity_sensitivity"]
    sizes = sorted(int(k) for k in s["by_size"])
    means = [s["by_size"][str(z)]["mean"] for z in sizes]
    errs = [s["by_size"][str(z)]["ci95_half"] for z in sizes]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.errorbar(sizes, means, yerr=errs, fmt="o-", color=C["hyper"], capsize=4,
                lw=2, label="CIC-IDS2017 (real)")
    ctrl = s["shuffled_control"]
    ax.axhline(ctrl["mean"], color=C["attack"], ls="--", lw=1.8,
               label=f"feature-shuffled control ({ctrl['mean']:.2f})")
    ax.fill_between([sizes[0], sizes[-1]], ctrl["mean"] - ctrl["ci95_half"],
                    ctrl["mean"] + ctrl["ci95_half"], color=C["attack"], alpha=0.12)
    ax.set_xlabel("Subsample size"); ax.set_ylabel(r"Gromov $\delta_{rel}$")
    ax.set_ylim(0, 0.6)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    _titles(fig, "Gromov hyperbolicity sensitivity and control",
            "delta_rel is low but similar to a feature-shuffled control, so it does not by itself prove hierarchical structure",
            y_main=1.04, y_sub=0.975)
    _save(fig, "fig8_hyperbolicity_sensitivity")


def fig9_cross_dataset(agg_cic, agg_unsw):
    """EVT hyperbolic vs Euclidean PR-AUC across both datasets and regimes."""
    conds = []
    for ds_name, agg in [("CIC-IDS2017", agg_cic), ("UNSW-NB15", agg_unsw)]:
        for reg in ("balanced", "imbalanced"):
            if reg in agg:
                b = agg[reg]["metrics"]
                p = agg[reg]["paired_hyperbolic_minus_euclidean"]["evt_gpd_detector"]["pr_auc"]
                conds.append((f"{ds_name}\n{reg}",
                              b["hyperbolic"]["evt_gpd_detector"]["pr_auc"],
                              b["euclidean"]["evt_gpd_detector"]["pr_auc"],
                              p.get("paired_t_p_value", 1)))
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    x = np.arange(len(conds)); w = 0.38
    ax.bar(x - w/2, [c[1]["mean"] for c in conds], w, yerr=[c[1]["ci95_half"] for c in conds],
           capsize=4, color=C["hyper"], hatch=HATCH["hyperbolic"], edgecolor="white", label="Hyperbolic")
    ax.bar(x + w/2, [c[2]["mean"] for c in conds], w, yerr=[c[2]["ci95_half"] for c in conds],
           capsize=4, color=C["eucl"], hatch=HATCH["euclidean"], edgecolor="white", label="Euclidean")
    for i, c in enumerate(conds):
        if c[3] is not None and c[3] < 0.05:
            ax.text(x[i], max(c[1]["mean"], c[2]["mean"]) + 0.04, "*", ha="center", fontsize=15, color=C["line"])
    ax.set_xticks(x); ax.set_xticklabels([c[0] for c in conds], fontsize=9)
    ax.set_ylabel("EVT PR-AUC (mean ± 95% CI)"); ax.set_ylim(0.4, 1.05)
    # Bars fill from the 0.4 floor, so the only clear space is BELOW the axes:
    # place a figure-level legend there to avoid overlapping the columns/labels.
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False)
    fig.subplots_adjust(bottom=0.26)
    _titles(fig, "Cross-dataset replication of the hyperbolic-EVT advantage",
            "Direction replicates on both benchmarks (★ = paired p<0.05); smaller and borderline on UNSW-balanced",
            y_main=1.03, y_sub=0.97)
    _save(fig, "fig9_cross_dataset")


def fig10_mechanism(hyp, eucl, y_test):
    """Why hyperbolic helps EVT: benign tail vs attack mass, both geometries."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, run, title in [(axes[0], hyp, "Hyperbolic"), (axes[1], eucl, "Euclidean")]:
        d = run["test_d"]; db, da = d[y_test == 0], d[y_test == 1]
        thr = np.quantile(db, 0.95)
        sep = np.median(da) / thr if thr > 0 else float("nan")
        hi = np.percentile(d, 99)
        bins = np.linspace(d.min(), hi, 50)
        ax.hist(db, bins=bins, density=True, color=C["benign"], alpha=0.75, label="Benign")
        ax.hist(da, bins=bins, density=True, color=C["attack"], alpha=0.5, hatch="///",
                edgecolor=C["attack"], label="Attack")
        ax.axvline(thr, color=C["line"], ls=":", lw=1.6, label="Benign 95th pct")
        ax.set_title(f"{title}  (attack-median / benign-95th = {sep:.2f})", color=MUTED, fontsize=11)
        ax.set_xlabel("Distance to benign centroid"); ax.set_xlim(d.min(), hi)
    axes[0].set_ylabel("Density")
    axes[1].legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="0.8")
    _titles(fig, "Mechanism: hyperbolic geometry pushes attacks further beyond the benign tail",
            "A larger attack-to-benign-tail separation ratio is what the POT detector exploits (one seed, illustrative)",
            y_main=1.04, y_sub=0.98)
    _save(fig, "fig10_mechanism")


def fig11_fpr_calibration(agg_cic, agg_unsw):
    """Realized vs target FPR deep in the tail: EVT (GPD extrapolation) vs percentile."""
    panels = [(agg_cic, "CIC-IDS2017"), (agg_unsw, "UNSW-NB15")]
    panels = [(a, t) for a, t in panels
              if a and "balanced" in a and a["balanced"].get("fpr_calibration_sweep")]
    if not panels:
        return
    floor = 2e-4  # log-axis floor so realized-FPR == 0 stays visible
    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 4.6),
                             sharey=True)
    if len(panels) == 1:
        axes = [axes]
    for ax, (agg, title) in zip(axes, panels):
        sw = agg["balanced"]["fpr_calibration_sweep"]
        qs = sorted((float(k) for k in sw), reverse=True)
        keys = [k for k in sw]
        keys.sort(key=lambda k: float(k), reverse=True)
        tgt = [sw[k]["target"] for k in keys]
        evt = [max(sw[k]["evt_realized"]["mean"], floor) for k in keys]
        pct = [max(sw[k]["pct_realized"]["mean"], floor) for k in keys]
        evt_e = [sw[k]["evt_realized"]["ci95_half"] for k in keys]
        pct_e = [sw[k]["pct_realized"]["ci95_half"] for k in keys]
        lo, hi = min(tgt) * 0.6, max(tgt) * 1.6
        ax.plot([lo, hi], [lo, hi], color=C["line"], ls=(0, (1, 1)), lw=1.3,
                label="Perfect calibration", zorder=1)
        ax.errorbar(tgt, evt, yerr=evt_e, color=C["hyper"], marker="o", ms=6,
                    ls="-", lw=1.8, capsize=3, label="EVT (GPD/POT)", zorder=3)
        ax.errorbar(tgt, pct, yerr=pct_e, color=C["eucl"], marker="s", ms=6,
                    ls="--", lw=1.8, capsize=3, label="Empirical percentile", zorder=2)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Target false-alarm rate")
        ax.set_title(title, color=MUTED, fontsize=11)
        ax.set_xlim(hi, lo)  # stricter targets to the right
    axes[0].set_ylabel("Realized false-alarm rate (mean ± 95% CI)")
    # Figure-level legend BELOW the panels so it never overlaps the descending
    # data lines / error bars (which fill the upper-left to lower-right diagonal).
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.04),
               ncol=3, frameon=False)
    _titles(fig, "Tail calibration: EVT and the empirical percentile track the target comparably",
            "Realized vs target false-alarm rate (closer to the diagonal is better); the two are statistically indistinguishable across the tail on both datasets",
            y_main=1.03, y_sub=0.97)
    fig.subplots_adjust(bottom=0.20)
    _save(fig, "fig11_fpr_calibration")


def main():
    print("Loading 10-seed aggregates...")
    agg = _load_aggregates("cic-ids2017")
    agg_unsw = _load_aggregates("unsw-nb15")
    day = sorted(glob.glob(str(REPO / "results" / "multiseed_cic-ids2017_balanced_day_*.json")))
    day = json.load(open(day[-1])) if day else None

    print("Training one seed for embedding/curve figures (once, reused for both palettes)...")
    cfg = TrainConfig(epochs=150, seed=42)
    ds = DataLoader(balanced=True, balanced_per_class=5000, random_state=42).load(
        data_dir=str(REPO / "data"))
    hyp = _train_one(ds, cfg, HyperbolicIDS, curvature=cfg.curvature, dropout=cfg.dropout)
    eucl = _train_one(ds, cfg, EuclideanIDS, dropout=cfg.dropout)

    def render_all():
        if agg:
            fig1_prauc_ci(agg)
            fig2_paired_delta(agg)
            fig6_baselines(agg)
            fig8_hyperbolicity_sensitivity(agg)
        if day and agg:
            fig7_day_holdout(agg.get("balanced"), day)
        if agg and agg_unsw:
            fig9_cross_dataset(agg, agg_unsw)
            fig11_fpr_calibration(agg, agg_unsw)
        fig3_embedding_pca(hyp, ds.y_test)
        fig4_evt_gpd(hyp, ds.y_train, ds.y_test, cfg)
        fig5_roc_pr(hyp, eucl, ds.y_test)
        fig10_mechanism(hyp, eucl, ds.y_test)

    print("Rendering COLOUR figures...")
    _use_palette(C_COLOR, ""); render_all()
    print("Rendering GRAYSCALE figures (*_gray.png / *_gray.pdf)...")
    _use_palette(C_GRAY, "_gray"); render_all()
    _use_palette(C_COLOR, "")  # restore
    print("Done.")


if __name__ == "__main__":
    main()
