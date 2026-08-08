#!/usr/bin/env python
"""
Run the full hyperbolic-vs-Euclidean / EVT-vs-percentile intrusion detection
experiment on CIC-IDS2017 and save results for the dashboard.

Paths are resolved relative to this file, so it runs from a fresh clone with no
edits. If the real dataset is absent the loader falls back to synthetic data
*with a loud warning*, and the output records ``data_source: synthetic``.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from src.data_loader import DataLoader          # noqa: E402
from src.experiment import TrainConfig, run     # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="cic-ids2017",
                    choices=["cic-ids2017", "unsw-nb15"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--per-class", type=int, default=5000,
                    help="rows per class in the balanced sample")
    ap.add_argument("--imbalanced", action="store_true",
                    help="use the natural class distribution instead of balancing")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-synthetic", action="store_true",
                    help="proceed silently if only synthetic data is available")
    args = ap.parse_args()

    print("=" * 80)
    print("Hyperbolic + EVT Intrusion Detection — full comparison experiment")
    print("=" * 80)

    loader = DataLoader(dataset_name=args.dataset, balanced=not args.imbalanced,
                        balanced_per_class=args.per_class, random_state=args.seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ds = loader.load(data_dir=str(REPO / "data"))
    for w in caught:
        print(f"  [warning] {w.message}")

    if ds.source == "synthetic" and not args.allow_synthetic:
        print("\n*** DATA SOURCE IS SYNTHETIC ***")
        print("Metrics below are NOT scientifically meaningful. Place the "
              "CIC-IDS2017 MachineLearningCVE CSVs in data/ for a real run, or "
              "re-run with --allow-synthetic to acknowledge this.\n")

    print(f"\nData source : {ds.source.upper()}")
    print(f"Split       : train={len(ds.X_train)}  val={len(ds.X_val)}  test={len(ds.X_test)}")
    print(f"Features    : {ds.n_features}")
    print(f"Test split  : benign={(ds.y_test == 0).sum()}  attack={(ds.y_test == 1).sum()}\n")

    cfg = TrainConfig(epochs=args.epochs, seed=args.seed)
    results, hyper_emb = run(ds, cfg)

    _print_summary(results)

    results_dir = REPO / "results"
    results_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = results_dir / f"hyperbolic_ids_results_{stamp}.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    np.save(results_dir / f"test_embeddings_{stamp}.npy", hyper_emb)
    np.save(results_dir / f"test_labels_{stamp}.npy", ds.y_test)

    print(f"\n✓ Results saved to:    {results_file.name}")
    print(f"✓ Embeddings saved to: test_embeddings_{stamp}.npy")
    print(f"✓ Labels saved to:     test_labels_{stamp}.npy")
    print("=" * 80)


def _print_summary(r: dict) -> None:
    print("=" * 80)
    print("RESULTS — does hyperbolic + EVT improve detection?")
    print("=" * 80)
    hyp = r["hyperbolicity_of_input"]
    print(f"\nInput hyperbolicity: delta_rel={hyp['delta_rel']:.3f} "
          f"({hyp['interpretation']})")

    def row(label, block, det):
        b = block[det]
        if det == "neural_classifier":
            f1 = b["at_calibrated_threshold"]["f1_score"]
        else:
            f1 = b["metrics"]["f1_score"]
        print(f"  {label:28s} ROC-AUC={b['roc_auc']:.4f}  "
              f"PR-AUC={b['pr_auc']:.4f}  F1={f1:.4f}")

    print("\nHyperbolic geometry:")
    for det in ("neural_classifier", "evt_gpd_detector", "percentile_detector"):
        row(det, r["hyperbolic"], det)
    print("Euclidean geometry:")
    for det in ("neural_classifier", "evt_gpd_detector", "percentile_detector"):
        row(det, r["euclidean"], det)

    print("\nNeural classifier @ default 0.5 vs calibrated threshold (hyperbolic):")
    nb = r["hyperbolic"]["neural_classifier"]
    print(f"  0.5        -> F1={nb['at_default_0.5']['f1_score']:.4f}  "
          f"recall={nb['at_default_0.5']['recall']:.4f}")
    print(f"  calibrated -> F1={nb['at_calibrated_threshold']['f1_score']:.4f}  "
          f"recall={nb['at_calibrated_threshold']['recall']:.4f} "
          f"(thr={nb['calibrated_threshold']:.3f})")

    c = r["comparison"]
    print("\nConclusions:")
    for det in ("neural_classifier", "evt_gpd_detector", "percentile_detector"):
        d = c[det]["pr_auc_delta_hyper_minus_eucl"]
        verdict = "hyperbolic ahead" if d > 0 else "euclidean ahead"
        print(f"  {det:28s} PR-AUC(hyper-eucl)={d:+.4f}  -> {verdict}")
    evt = c["evt_vs_percentile_hyperbolic"]
    print(f"  EVT-GPD vs percentile (hyper): F1 {evt['evt_gpd_f1']:.4f} vs "
          f"{evt['percentile_f1']:.4f} | FPR {evt['evt_gpd_fpr']:.4f} vs "
          f"{evt['percentile_fpr']:.4f}")


if __name__ == "__main__":
    main()
