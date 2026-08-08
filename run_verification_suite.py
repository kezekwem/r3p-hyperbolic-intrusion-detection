#!/usr/bin/env python
"""Verification suite for the analyses proposed on branch ``update/methodology-v2.5``.

The student branch proposed four additions from runs on a NON-canonical data
source (a 2.31M-row Kaggle mirror). Before anything enters the papers, this
suite re-derives each analysis on the canonical v1.4 protocol: the full
2,830,743-row MachineLearningCVE corpus, genuine per-seed resampling, ten
seeds, the real-data guard, and the v1.4 supervised hyperbolic representation.

Analyses (hyperbolic representation, CIC-IDS2017):
  1. GPD goodness-of-fit diagnostics on benign tail exceedances: QQ data,
     mean-excess curve, POT-level sensitivity (xi/beta stability), KS test and
     Anderson-Darling statistic against the fitted GPD.
  2. Per-attack-class recall at the calibrated ~1% FPR operating point
     (verifies the "Infiltration 0% recall" claim).
  3. Low-FPR calibration: EVT vs percentile at targets 0.01 / 0.001 / 0.0005
     (verifies the "percentile degenerates, EVT extrapolates" claim).

Dataset pinning (the fourth adoption) is ``scripts/verify_dataset.py``.

    python run_verification_suite.py --seeds 10
    python run_verification_suite.py --seeds 10 --imbalanced
"""
from __future__ import annotations
import argparse, json, sys, warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import genpareto
from sklearn.model_selection import train_test_split

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from src.data_loader import DataLoader, assert_real_data_source            # noqa: E402
from src.experiment import TrainConfig, _train, _proba_and_embeddings, set_seed  # noqa: E402
from src.models import HyperbolicIDS                                       # noqa: E402
from src.evt import POTAnomalyDetector                                     # noqa: E402
from run_experiments import _mc, write_run_log                             # noqa: E402

LOW_FPR_TARGETS = [1e-2, 1e-3, 5e-4]
POT_LEVELS = [0.90, 0.925, 0.95, 0.975, 0.99]


def load_cic_class_labels(data_dir: Path) -> np.ndarray:
    """Raw CIC-IDS2017 Label strings, row-aligned with DataLoader.load_raw."""
    csv_files = sorted(
        f for f in data_dir.glob("**/*.csv")
        if f.suffix == ".csv" and "network-intrusion-dataset" not in f.name
        and "unsw" not in str(f).lower())
    parts = []
    for f in csv_files:
        df = pd.read_csv(f, usecols=lambda c: "label" in c.lower(), low_memory=False)
        if df.shape[1] == 0:
            continue
        parts.append(df.iloc[:, 0].astype(str).str.strip().values)
    return np.concatenate(parts)


def replay_test_indices(loader: DataLoader, y: np.ndarray, seed: int) -> np.ndarray:
    """Reproduce prepare()'s row selection to recover original test-row indices.

    Replays _balance/_subsample (same numpy Generator calls) and the first
    train_test_split (same random_state/stratify), which together determine
    which original rows land in the test set. Verified against ds.y_test by
    the caller.
    """
    rng = np.random.default_rng(seed)
    if loader.balanced:
        b, a = np.where(y == 0)[0], np.where(y == 1)[0]
        n = min(loader.balanced_per_class, len(b), len(a))
        sel = np.concatenate([rng.choice(b, size=n, replace=False),
                              rng.choice(a, size=n, replace=False)])
        rng.shuffle(sel)
    elif loader.max_samples and len(y) > loader.max_samples:
        keep = []
        for cls in (0, 1):
            idx = np.where(y == cls)[0]
            take = max(1, round(loader.max_samples * len(idx) / len(y)))
            keep.append(rng.choice(idx, size=min(take, len(idx)), replace=False))
        sel = np.concatenate(keep)
        rng.shuffle(sel)
    else:
        sel = np.arange(len(y))
    pos = np.arange(len(sel))
    _, pos_test, _, _ = train_test_split(
        pos, y[sel], test_size=loader.test_size, random_state=seed, stratify=y[sel])
    return sel[pos_test]


def anderson_darling_gpd(exc: np.ndarray, xi: float, beta: float) -> float:
    """A^2 statistic of the exceedances against the fitted GPD (params estimated)."""
    z = np.sort(genpareto.cdf(exc, xi, loc=0.0, scale=max(beta, 1e-12)))
    z = np.clip(z, 1e-10, 1 - 1e-10)
    n = len(z)
    i = np.arange(1, n + 1)
    return float(-n - np.mean((2 * i - 1) * (np.log(z) + np.log1p(-z[::-1]))))


def gof_diagnostics(btd: np.ndarray, det: POTAnomalyDetector) -> dict:
    """Goodness-of-fit evidence for the GPD tail fit at the 0.95 POT level."""
    exc = btd[btd > det.t_] - det.t_
    xi, beta = det.shape_, det.scale_
    ks_stat, ks_p = stats.kstest(exc, lambda x: genpareto.cdf(x, xi, loc=0.0, scale=max(beta, 1e-12)))
    # QQ on a fixed 25-point probability grid so seeds can be averaged.
    p_grid = np.linspace(0.02, 0.98, 25)
    qq_emp = np.quantile(exc, p_grid)
    qq_theo = genpareto.ppf(p_grid, xi, loc=0.0, scale=max(beta, 1e-12))
    # Mean-excess curve over benign-quantile thresholds (linearity supports GPD).
    me_levels = np.linspace(0.80, 0.99, 12)
    me = []
    for lv in me_levels:
        u = float(np.quantile(btd, lv))
        e = btd[btd > u] - u
        me.append(float(e.mean()) if e.size >= 10 else None)
    return {
        "xi": xi, "beta": beta, "n_peaks": det.n_peaks_,
        "ks_stat": float(ks_stat), "ks_p_approx": float(ks_p),
        "ad_stat": anderson_darling_gpd(exc, xi, beta),
        "qq_emp": qq_emp.tolist(), "qq_theo": qq_theo.tolist(),
        "mean_excess_levels": me_levels.tolist(), "mean_excess": me,
    }


def pot_level_sensitivity(btd: np.ndarray, td: np.ndarray, y_test: np.ndarray,
                          target_fpr: float) -> list[dict]:
    out = []
    for lv in POT_LEVELS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = POTAnomalyDetector(lv, target_fpr).fit(btd)
        preds = d.predict(td)
        out.append({"level": lv, "xi": d.shape_, "beta": d.scale_,
                    "n_peaks": d.n_peaks_, "fit_ok": d.fit_ok_,
                    "fpr": float(preds[y_test == 0].mean()),
                    "tpr": float(preds[y_test == 1].mean())})
    return out


def low_fpr_calibration(btd: np.ndarray, td: np.ndarray, y_test: np.ndarray) -> list[dict]:
    """EVT vs percentile at shrinking false-alarm targets."""
    out = []
    n_cal = len(btd)
    for q in LOW_FPR_TARGETS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            evt = POTAnomalyDetector(0.95, q).fit(btd)
        pe = evt.predict(td)
        pct_thr = float(np.quantile(btd, 1.0 - q))
        # Degenerate when the requested quantile sits at/beyond the top order
        # statistic of the calibration sample (no data left to interpolate).
        degenerate = (n_cal * q) < 1.0 or pct_thr >= float(btd.max())
        pp = (td > pct_thr).astype(int)
        out.append({
            "target_fpr": q, "n_calibration": n_cal,
            "evt": {"threshold": evt.threshold_, "fpr": float(pe[y_test == 0].mean()),
                    "tpr": float(pe[y_test == 1].mean())},
            "percentile": {"threshold": pct_thr, "fpr": float(pp[y_test == 0].mean()),
                           "tpr": float(pp[y_test == 1].mean()),
                           "degenerate": bool(degenerate)},
        })
    return out


def per_class_recall(td: np.ndarray, y_test: np.ndarray, classes_test: np.ndarray,
                     det: POTAnomalyDetector) -> dict:
    preds = det.predict(td)
    out = {}
    for cls in sorted(set(classes_test[y_test == 1])):
        mask = (classes_test == cls) & (y_test == 1)
        if mask.sum() == 0:
            continue
        out[cls] = {"n": int(mask.sum()), "recall": float(preds[mask].mean())}
    out["_benign_fpr"] = float(preds[y_test == 0].mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--per-class", type=int, default=5000)
    ap.add_argument("--max-samples", type=int, default=40000)
    ap.add_argument("--imbalanced", action="store_true")
    ap.add_argument("--allow-synthetic", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.seeds, args.epochs, args.per_class, args.max_samples = 2, 40, 1500, 12000

    seeds = list(range(1, args.seeds + 1))
    regime = "imbalanced" if args.imbalanced else "balanced"
    print("=" * 80)
    print(f"VERIFICATION suite | cic-ids2017 | {regime} | seeds={seeds} | epochs={args.epochs}")
    print("=" * 80)

    loader = DataLoader(dataset_name="cic-ids2017", balanced=not args.imbalanced,
                        balanced_per_class=args.per_class, max_samples=args.max_samples)
    raw = loader.load_raw(data_dir=str(REPO / "data"))
    X, y = raw[0], raw[1]
    source = raw[3]
    if not args.allow_synthetic:
        assert_real_data_source(source)
    class_labels = load_cic_class_labels(REPO / "data")
    assert len(class_labels) == len(y), "class labels misaligned with load_raw rows"

    per_seed = []
    for seed in seeds:
        ds = loader.prepare(*raw, seed=seed)
        test_idx = replay_test_indices(loader, y, seed)
        assert np.array_equal(y[test_idx], ds.y_test), "index replay failed"
        classes_test = class_labels[test_idx]

        cfg = TrainConfig(epochs=args.epochs, seed=seed)
        set_seed(seed)
        model = HyperbolicIDS(ds.n_features, cfg.hidden_dims, cfg.embedding_dim,
                              cfg.curvature, cfg.dropout)
        _train(model, ds, cfg)
        import torch
        _, train_emb = _proba_and_embeddings(model, ds.X_train, cfg.device)
        _, test_emb = _proba_and_embeddings(model, ds.X_test, cfg.device)
        with torch.no_grad():
            bmask = torch.as_tensor(ds.y_train == 0)
            bte = train_emb[bmask]
            ref = model.centroid(bte)
            btd = model.anomaly_distance(bte, ref).cpu().numpy().ravel()
            td = model.anomaly_distance(test_emb, ref).cpu().numpy().ravel()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            det = POTAnomalyDetector(cfg.evt_init_level, cfg.evt_target_fpr).fit(btd)
        rec = {
            "seed": seed,
            "gof": gof_diagnostics(btd, det),
            "pot_sensitivity": pot_level_sensitivity(btd, td, ds.y_test, cfg.evt_target_fpr),
            "low_fpr": low_fpr_calibration(btd, td, ds.y_test),
            "per_class": per_class_recall(td, ds.y_test, classes_test, det),
        }
        per_seed.append(rec)
        g = rec["gof"]
        print(f"  seed {seed:>2}: xi={g['xi']:+.3f} beta={g['beta']:.3f} "
              f"KS={g['ks_stat']:.3f} (p~{g['ks_p_approx']:.3f}) AD={g['ad_stat']:.2f} | "
              f"Infiltration recall="
              f"{rec['per_class'].get('Infiltration', {}).get('recall', 'n/a')}")

    # ---- aggregates ----
    def agg_over_seeds(get, seeds_data):
        vals = [get(r) for r in seeds_data]
        vals = [v for v in vals if v is not None]
        return _mc(vals) if vals else None

    classes = sorted({c for r in per_seed for c in r["per_class"] if not c.startswith("_")})
    agg = {
        "study": "verification of update/methodology-v2.5 proposals on canonical protocol",
        "dataset": "cic-ids2017", "regime": regime, "data_source": source,
        "seeds": seeds, "epochs": args.epochs,
        "gof": {
            "xi": agg_over_seeds(lambda r: r["gof"]["xi"], per_seed),
            "beta": agg_over_seeds(lambda r: r["gof"]["beta"], per_seed),
            "ks_stat": agg_over_seeds(lambda r: r["gof"]["ks_stat"], per_seed),
            "ks_p_approx": agg_over_seeds(lambda r: r["gof"]["ks_p_approx"], per_seed),
            "ad_stat": agg_over_seeds(lambda r: r["gof"]["ad_stat"], per_seed),
            "ks_reject_at_05_count": sum(r["gof"]["ks_p_approx"] < 0.05 for r in per_seed),
        },
        "pot_sensitivity": [
            {"level": lv,
             "xi": agg_over_seeds(lambda r, lv=lv: next(s["xi"] for s in r["pot_sensitivity"] if s["level"] == lv), per_seed),
             "fpr": agg_over_seeds(lambda r, lv=lv: next(s["fpr"] for s in r["pot_sensitivity"] if s["level"] == lv), per_seed),
             "tpr": agg_over_seeds(lambda r, lv=lv: next(s["tpr"] for s in r["pot_sensitivity"] if s["level"] == lv), per_seed),
             "fit_ok_count": sum(next(s["fit_ok"] for s in r["pot_sensitivity"] if s["level"] == lv) for r in per_seed)}
            for lv in POT_LEVELS],
        "low_fpr": [
            {"target_fpr": q,
             "evt_fpr": agg_over_seeds(lambda r, q=q: next(s["evt"]["fpr"] for s in r["low_fpr"] if s["target_fpr"] == q), per_seed),
             "evt_tpr": agg_over_seeds(lambda r, q=q: next(s["evt"]["tpr"] for s in r["low_fpr"] if s["target_fpr"] == q), per_seed),
             "pct_fpr": agg_over_seeds(lambda r, q=q: next(s["percentile"]["fpr"] for s in r["low_fpr"] if s["target_fpr"] == q), per_seed),
             "pct_tpr": agg_over_seeds(lambda r, q=q: next(s["percentile"]["tpr"] for s in r["low_fpr"] if s["target_fpr"] == q), per_seed),
             "pct_degenerate_count": sum(next(s["percentile"]["degenerate"] for s in r["low_fpr"] if s["target_fpr"] == q) for r in per_seed)}
            for q in LOW_FPR_TARGETS],
        "per_class": {
            cls: {"n_mean": float(np.mean([r["per_class"][cls]["n"] for r in per_seed if cls in r["per_class"]])),
                  "recall": agg_over_seeds(lambda r, cls=cls: r["per_class"].get(cls, {}).get("recall"), per_seed),
                  "seeds_present": sum(cls in r["per_class"] for r in per_seed)}
            for cls in classes},
        "per_seed": per_seed,
    }

    tag = regime + ("_smoke" if args.smoke else "")
    out = REPO / "results" / f"verification_cic-ids2017_{tag}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(agg, indent=2))
    print(f"\nSaved: {out.name}")

    print("\nLow-FPR calibration (mean over seeds):")
    for row in agg["low_fpr"]:
        print(f"  target={row['target_fpr']:<7g} EVT fpr={row['evt_fpr']['mean']:.5f} "
              f"tpr={row['evt_tpr']['mean']:.3f} | PCT fpr={row['pct_fpr']['mean']:.5f} "
              f"tpr={row['pct_tpr']['mean']:.3f} degenerate={row['pct_degenerate_count']}/{len(seeds)}")
    print("\nPer-class recall (mean over seeds):")
    for cls in classes:
        c = agg["per_class"][cls]
        if c["recall"]:
            print(f"  {cls:35s} n~{c['n_mean']:7.0f} recall={c['recall']['mean']:.3f} "
                  f"+/-{c['recall']['ci95_half']:.3f} ({c['seeds_present']}/{len(seeds)} seeds)")


if __name__ == "__main__":
    main()
