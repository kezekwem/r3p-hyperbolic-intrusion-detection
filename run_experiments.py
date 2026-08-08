#!/usr/bin/env python
"""
Multi-seed experiment runner with confidence intervals.

Runs the full hyperbolic-vs-Euclidean / EVT-vs-percentile pipeline across several
seeds (each seed re-samples the data split AND re-initialises the models) and
reports mean ± 95% CI for every metric, plus a *paired* hyperbolic-minus-Euclidean
comparison. Supports both the balanced protocol and the natural (imbalanced)
distribution via ``--imbalanced``.

This is the response to the standing caveat that single-seed, single-sample,
balanced results cannot support a strong claim.

    python run_experiments.py --seeds 5                 # balanced, 5 seeds
    python run_experiments.py --seeds 5 --imbalanced    # natural class ratio
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from src.data_loader import DataLoader, assert_real_data_source   # noqa: E402
from src.experiment import TrainConfig, run                       # noqa: E402

DETECTORS = ("neural_classifier", "evt_gpd_detector", "percentile_detector")
METRICS = ("roc_auc", "pr_auc", "f1")


def _module_version(name: str):
    try:
        return __import__(name).__version__
    except Exception:
        return None


def write_run_log(raw, out_path, agg, args, seeds, mode) -> Path:
    """Write a per-run provenance JSON so every run is auditable at a glance.

    Captures which dataset/files were read, the data source (real vs synthetic),
    row/feature counts, class balance, sampler/split config, the aggregate file it
    produced, headline metrics, the git commit, and library versions. Saved under
    ``results/run_logs/``.
    """
    import platform
    import subprocess

    X, y, feature_names, source, files, _groups = raw
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO),
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        commit = None

    y = np.asarray(y)
    log = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset": args.dataset,
        "data_source": source,
        "mode": mode,
        "split": args.split,
        "imbalanced": bool(args.imbalanced),
        "allow_synthetic": bool(args.allow_synthetic),
        "seeds": seeds,
        "n_seeds": len(seeds),
        "epochs": args.epochs,
        "per_class": args.per_class,
        "max_samples": args.max_samples,
        "files_used": list(files) if files else [],
        "n_files": len(files) if files else 0,
        "n_rows_loaded": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "feature_names_head": list(feature_names[:8]) if feature_names else [],
        "class_counts": {"benign": int((y == 0).sum()), "attack": int((y == 1).sum())},
        "attack_fraction": round(float((y == 1).mean()), 4) if len(y) else None,
        "input_delta_rel_mean": (agg.get("input_delta_rel", {}) or {}).get("mean"),
        "aggregate_file": out_path.name,
        "aggregate_path": str(out_path),
        "headline_pr_auc": {
            "hyperbolic_evt": agg["metrics"]["hyperbolic"]["evt_gpd_detector"]["pr_auc"]["mean"],
            "euclidean_evt": agg["metrics"]["euclidean"]["evt_gpd_detector"]["pr_auc"]["mean"],
        },
        "git_commit": commit,
        "python": platform.python_version(),
        "versions": {m: _module_version(m) for m in ("numpy", "pandas", "torch", "sklearn", "scipy")},
    }
    log_dir = REPO / "results" / "run_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    tag = ("imbalanced" if args.imbalanced else "balanced") + ("_day" if args.split == "day" else "")
    log_path = log_dir / f"runlog_{args.dataset}_{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"📝 Run log saved to: results/run_logs/{log_path.name} "
          f"(source={source}, files={log['n_files']}, rows={log['n_rows_loaded']}, "
          f"features={log['n_features']})")
    return log_path


def _f1(block: dict, det: str) -> float:
    b = block[det]
    return (b["at_calibrated_threshold"]["f1_score"] if det == "neural_classifier"
            else b["metrics"]["f1_score"])


def _metric(block: dict, det: str, metric: str) -> float:
    return _f1(block, det) if metric == "f1" else block[det][metric]


def _ci95(values):
    """Mean and 95% CI half-width (Student-t). Returns (mean, half_width)."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    mean = float(v.mean())
    if n < 2:
        return mean, float("nan")
    sd = float(v.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n))
    return mean, half


def _mc(values):
    """Mean + CI as a small dict (with per-seed values), for serialisation."""
    m, h = _ci95(values)
    return {"mean": m, "ci95_half": h, "values": [round(float(v), 4) for v in values]}


def _paired_perm_p(deltas):
    """Exact paired sign-flip permutation test p-value (two-sided) on per-seed deltas.

    Under H0 (no difference) each per-seed delta's sign is exchangeable; enumerate
    all 2^n sign assignments and compare |mean| to the observed |mean|. Exact and
    distribution-free, appropriate for the small number of seeds.
    """
    d = np.asarray(deltas, float)
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(d.mean())
    count = 0
    for mask in range(1 << n):
        signs = np.array([1 if (mask >> i) & 1 else -1 for i in range(n)])
        if abs((d * signs).mean()) >= obs - 1e-12:
            count += 1
    return float(count / (1 << n))


def _agg_calibration(runs, getter):
    """Aggregate realized FPR, TPR, precision, recall, F1 for a detector across seeds."""
    blocks = [getter(r) for r in runs]
    return {
        "false_positive_rate": _mc([b["false_positive_rate"] for b in blocks]),
        "true_positive_rate": _mc([b["recall"] for b in blocks]),  # TPR == recall
        "precision": _mc([b["precision"] for b in blocks]),
        "recall": _mc([b["recall"] for b in blocks]),
        "f1": _mc([b["f1_score"] for b in blocks]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="cic-ids2017",
                    choices=["cic-ids2017", "unsw-nb15"])
    ap.add_argument("--seeds", type=int, default=5, help="number of seeds (1,2,3,...)")
    ap.add_argument("--seed-list", type=int, nargs="+", help="explicit seeds (overrides --seeds)")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--per-class", type=int, default=5000)
    ap.add_argument("--imbalanced", action="store_true",
                    help="use the natural (heavily imbalanced) class distribution")
    ap.add_argument("--max-samples", type=int, default=40000,
                    help="row cap for imbalanced mode (stratified, preserves ratio)")
    ap.add_argument("--split", default="random", choices=["random", "day"],
                    help="'day' holds out whole CIC-IDS2017 day-files for test (A3)")
    ap.add_argument("--test-days", nargs="+", default=["Friday"],
                    help="filename tokens whose day-files form the day-holdout test set")
    ap.add_argument("--allow-synthetic", action="store_true",
                    help="permit a synthetic-data run (non-reportable smoke test); "
                         "without this flag the run aborts if no real data is found")
    args = ap.parse_args()

    seeds = args.seed_list if args.seed_list else list(range(1, args.seeds + 1))
    regime = "imbalanced (natural ratio)" if args.imbalanced else "balanced"
    mode = f"{regime} | {args.split}-split"
    if args.split == "day":
        mode += f" (test days: {', '.join(args.test_days)})"
    print("=" * 80)
    print(f"Multi-seed study | mode={mode} | seeds={seeds}")
    print("=" * 80)

    loader = DataLoader(dataset_name=args.dataset, balanced=not args.imbalanced,
                        balanced_per_class=args.per_class, max_samples=args.max_samples,
                        split_mode=args.split, test_days=tuple(args.test_days))

    # Parse the CSVs ONCE; resample/split per seed.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raw = loader.load_raw(data_dir=str(REPO / "data"))
    for w in caught:
        print(f"  [warning] {w.message}")
    source = raw[3]
    if source == "synthetic":
        print("\n*** DATA SOURCE IS SYNTHETIC — results are not scientifically meaningful ***\n")
    # CI guard: never let a synthetic run become a reported aggregate.
    if not args.allow_synthetic:
        assert_real_data_source(source)

    runs = []
    for seed in seeds:
        ds = loader.prepare(*raw, seed=seed)
        results, _ = run(ds, TrainConfig(epochs=args.epochs, seed=seed))
        runs.append(results)
        nb = results["hyperbolic"]["neural_classifier"]
        print(f"  seed {seed:>3}: test n={ds.info()['test_samples']} "
              f"attack%={100*ds.info()['test_class_counts']['attack']/ds.info()['test_samples']:.1f} "
              f"| hyp NN PR-AUC={nb['pr_auc']:.4f} "
              f"| hyp EVT F1={results['hyperbolic']['evt_gpd_detector']['metrics']['f1_score']:.4f} "
              f"| δ_rel={results['hyperbolicity_of_input']['delta_rel']:.3f}")

    agg = _aggregate(runs, seeds, source, mode, args)
    _print_report(agg)

    tag = ("imbalanced" if args.imbalanced else "balanced") + (
        "_day" if args.split == "day" else "")
    out = REPO / "results" / (
        f"multiseed_{args.dataset}_{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        json.dump(agg, f, indent=2)
    print(f"\n✓ Aggregate saved to: {out.name}")
    write_run_log(raw, out, agg, args, seeds, mode)
    print("=" * 80)


def _aggregate(runs, seeds, source, mode, args) -> dict:
    per_metric = {}
    for geom in ("hyperbolic", "euclidean"):
        per_metric[geom] = {}
        for det in DETECTORS:
            per_metric[geom][det] = {}
            for m in METRICS:
                vals = [_metric(r[geom], det, m) for r in runs]
                mean, half = _ci95(vals)
                per_metric[geom][det][m] = {
                    "mean": mean, "ci95_half": half,
                    "values": [round(v, 4) for v in vals],
                }

    # Paired hyperbolic - euclidean comparison (more powerful than unpaired).
    paired = {}
    for det in DETECTORS:
        det_block = {}
        for m in METRICS:
            deltas = [_metric(r["hyperbolic"], det, m) - _metric(r["euclidean"], det, m)
                      for r in runs]
            mean, half = _ci95(deltas)
            sig = bool(len(deltas) >= 2 and (mean - half) * (mean + half) > 0)  # CI excludes 0
            entry = {"mean_delta": mean, "ci95_half": half,
                     "ci_excludes_zero": sig, "deltas": [round(d, 4) for d in deltas],
                     "paired_perm_p_value": _paired_perm_p(deltas)}
            if len(deltas) >= 2 and np.std(deltas) > 0:
                t, p = stats.ttest_rel(
                    [_metric(r["hyperbolic"], det, m) for r in runs],
                    [_metric(r["euclidean"], det, m) for r in runs])
                entry["paired_t_p_value"] = float(p)
            det_block[m] = entry
        paired[det] = det_block

    delta_rel = [r["hyperbolicity_of_input"]["delta_rel"] for r in runs]
    drm, drh = _ci95(delta_rel)

    # A2: threshold-level calibration table (realized FPR/TPR/precision/recall/F1)
    # for both tail detectors in both geometries, reported with equal detail.
    calibration = {}
    for geom in ("hyperbolic", "euclidean"):
        for det in ("evt_gpd_detector", "percentile_detector"):
            calibration[f"{geom}/{det}"] = _agg_calibration(
                runs, lambda r, g=geom, d=det: r[g][d]["metrics"])

    # A5: established baselines (raw features), same metric detail.
    baseline_names = list(runs[0].get("baselines", {}).keys())
    baselines = {}
    for name in baseline_names:
        baselines[name] = {
            "roc_auc": _mc([r["baselines"][name]["roc_auc"] for r in runs]),
            "pr_auc": _mc([r["baselines"][name]["pr_auc"] for r in runs]),
            "calibration": _agg_calibration(runs, lambda r, n=name: r["baselines"][n]["metrics"]),
        }

    # A4: per-seed raw supplementary table.
    per_seed = []
    for i, r in enumerate(runs):
        row = {"seed": seeds[i],
               "delta_rel": round(r["hyperbolicity_of_input"]["delta_rel"], 4)}
        for geom in ("hyperbolic", "euclidean"):
            for det in DETECTORS:
                row[f"{geom[:3]}_{det.split('_')[0]}_prauc"] = round(_metric(r[geom], det, "pr_auc"), 4)
                row[f"{geom[:3]}_{det.split('_')[0]}_f1"] = round(_metric(r[geom], det, "f1"), 4)
        per_seed.append(row)

    # Mechanism: tail-separation ratio across seeds (review note 5).
    mechanism = {g: _mc([r[g]["tail_separation_ratio"] for r in runs])
                 for g in ("hyperbolic", "euclidean")}

    # FPR-calibration sweep aggregated across seeds (review note 1): for each target
    # FPR, the realized FPR (mean ± CI) and mean |realized - target| for EVT vs the
    # empirical percentile, in hyperbolic space.
    sweep_targets = list(runs[0]["hyperbolic"]["fpr_sweep"].keys())
    fpr_sweep = {}
    for q in sweep_targets:
        tq = float(q)
        evt_r = [r["hyperbolic"]["fpr_sweep"][q]["evt_realized_fpr"] for r in runs]
        pct_r = [r["hyperbolic"]["fpr_sweep"][q]["pct_realized_fpr"] for r in runs]
        fpr_sweep[q] = {
            "target": tq,
            "evt_realized": _mc(evt_r), "pct_realized": _mc(pct_r),
            "evt_abs_calib_err": _mc([abs(v - tq) for v in evt_r]),
            "pct_abs_calib_err": _mc([abs(v - tq) for v in pct_r]),
        }

    return {
        "research_question": runs[0]["research_question"],
        "mode": mode,
        "mechanism_separation_ratio": mechanism,
        "fpr_calibration_sweep": fpr_sweep,
        "split_mode": runs[0].get("split_mode", "random"),
        "data_source": source,
        "seeds": seeds,
        "n_seeds": len(seeds),
        "config": {"epochs": args.epochs, "per_class": args.per_class,
                   "imbalanced": args.imbalanced, "max_samples": args.max_samples,
                   "split": args.split, "test_days": args.test_days},
        "test_attack_fraction_mean": float(np.mean(
            [r["data_info"]["test_class_counts"]["attack"] / r["data_info"]["test_samples"]
             for r in runs])),
        "input_delta_rel": {"mean": drm, "ci95_half": drh},
        "evt_hyperbolic_achieved_fpr": _mc(
            [r["hyperbolic"]["evt_gpd_detector"]["metrics"]["false_positive_rate"] for r in runs]),
        "evt_target_fpr": runs[0]["config"]["evt_target_fpr"],
        "metrics": per_metric,
        "paired_hyperbolic_minus_euclidean": paired,
        "multiple_comparisons_note": (
            f"{len(DETECTORS)} detectors compared per regime; apply a Bonferroni-style "
            f"correction (alpha/{len(DETECTORS)} = {0.05/len(DETECTORS):.4f}) when "
            "interpreting per-detector p-values jointly."),
        "calibration_table": calibration,
        "baselines": baselines,
        "hyperbolicity_sensitivity": runs[0].get("hyperbolicity_sensitivity"),
        "per_seed_table": per_seed,
    }


def _print_report(agg: dict) -> None:
    n = agg["n_seeds"]
    print("\n" + "=" * 80)
    print(f"AGGREGATE over {n} seeds — mode={agg['mode']}, source={agg['data_source']}")
    print("=" * 80)
    dr = agg["input_delta_rel"]
    print(f"Input δ_rel: {dr['mean']:.3f} ± {dr['ci95_half']:.3f}   "
          f"test attack fraction ≈ {agg['test_attack_fraction_mean']:.2f}")
    fpr = agg["evt_hyperbolic_achieved_fpr"]
    print(f"EVT(hyperbolic) achieved FPR: {fpr['mean']:.4f} ± {fpr['ci95_half']:.4f} "
          f"(target {agg['evt_target_fpr']})")

    print("\nMean ± 95% CI  (PR-AUC is the headline metric):")
    print(f"  {'detector':22s} {'geom':10s} {'ROC-AUC':>16s} {'PR-AUC':>16s} {'F1':>16s}")
    for det in DETECTORS:
        for geom in ("hyperbolic", "euclidean"):
            b = agg["metrics"][geom][det]
            cells = "".join(
                f"{b[m]['mean']:.3f}±{b[m]['ci95_half']:.3f}".rjust(17) for m in METRICS)
            print(f"  {det:22s} {geom:10s}{cells}")

    print("\nEstablished baselines on raw features (ROC-AUC / PR-AUC / F1):")
    for name, b in agg.get("baselines", {}).items():
        print(f"  {name:22s} ROC={b['roc_auc']['mean']:.3f}  PR={b['pr_auc']['mean']:.3f}  "
              f"F1={b['calibration']['f1']['mean']:.3f}")

    print("\nThreshold-level calibration (realized FPR | TPR | precision | F1):")
    for key, c in agg.get("calibration_table", {}).items():
        print(f"  {key:34s} FPR={c['false_positive_rate']['mean']:.4f}  "
              f"TPR={c['true_positive_rate']['mean']:.3f}  "
              f"P={c['precision']['mean']:.3f}  F1={c['f1']['mean']:.3f}")

    print("\nPaired hyperbolic − euclidean (Δ>0 favours hyperbolic):")
    for det in DETECTORS:
        d = agg["paired_hyperbolic_minus_euclidean"][det]["pr_auc"]
        verdict = "SIGNIFICANT (95% CI excludes 0)" if d["ci_excludes_zero"] else "not significant at 95%"
        pt = d.get("paired_t_p_value")
        pp = d.get("paired_perm_p_value")
        ptxt = f"{pt:.3g}" if pt is not None else "n/a"
        pptxt = f"{pp:.3g}" if pp is not None else "n/a"
        print(f"  {det:22s} ΔPR-AUC = {d['mean_delta']:+.4f} ± {d['ci95_half']:.4f}  → {verdict}"
              f"  (paired-t p={ptxt}, perm p={pptxt})")
    print(f"  note: {agg['multiple_comparisons_note']}")

    sep = agg.get("mechanism_separation_ratio")
    if sep:
        print("\nMechanism — tail-separation ratio  median(attack)/95th-pct(benign):")
        for g in ("hyperbolic", "euclidean"):
            print(f"  {g:11s} {sep[g]['mean']:.3f} ± {sep[g]['ci95_half']:.3f}")

    sweep = agg.get("fpr_calibration_sweep")
    if sweep:
        print("\nTarget-FPR calibration sweep (hyperbolic) — realized FPR (mean):")
        print(f"  {'target':>8s}  {'EVT':>9s}  {'percentile':>11s}")
        for q, s in sweep.items():
            print(f"  {s['target']:>8.4f}  {s['evt_realized']['mean']:>9.4f}  "
                  f"{s['pct_realized']['mean']:>11.4f}")


if __name__ == "__main__":
    main()
