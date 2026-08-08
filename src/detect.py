"""
Inference / evaluation CLI for the hyperbolic intrusion detector.

Trains a hyperbolic model on the loaded split, then reports the supervised
neural detector (at a validation-calibrated threshold) and the unsupervised
GPD-EVT detector on hyperbolic distances. Run as ``python -m src.detect``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.data_loader import DataLoader                              # noqa: E402
from src.evt import POTAnomalyDetector                             # noqa: E402
from src.experiment import (TrainConfig, _binary_metrics,          # noqa: E402
                            _best_f1_threshold, _proba_and_embeddings,
                            _train, set_seed)
from src.models import HyperbolicIDS                               # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="cic-ids2017",
                    choices=["cic-ids2017", "unsw-nb15"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--evt-target-fpr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = TrainConfig(epochs=args.epochs, seed=args.seed,
                      evt_target_fpr=args.evt_target_fpr)
    set_seed(cfg.seed)

    print("Loading dataset...")
    ds = DataLoader(dataset_name=args.dataset, random_state=cfg.seed).load(
        data_dir=str(REPO / "data"))
    print(f"  source={ds.source}  train={len(ds.X_train)}  test={len(ds.X_test)}  "
          f"features={ds.n_features}")
    if ds.source == "synthetic":
        print("  WARNING: running on SYNTHETIC data — results are not meaningful.")

    print("Training hyperbolic model...")
    model = HyperbolicIDS(ds.n_features, cfg.hidden_dims, cfg.embedding_dim,
                          cfg.curvature, cfg.dropout)
    model, epochs_run = _train(model, ds, cfg)

    import torch
    val_proba, _ = _proba_and_embeddings(model, ds.X_val, cfg.device)
    test_proba, test_emb_t = _proba_and_embeddings(model, ds.X_test, cfg.device)
    _, train_emb_t = _proba_and_embeddings(model, ds.X_train, cfg.device)

    # Supervised detector at a calibrated threshold.
    thr = _best_f1_threshold(ds.y_val, val_proba)
    nn_metrics = _binary_metrics(ds.y_test, (test_proba >= thr).astype(int))
    print("\nHyperbolic Neural Detector:")
    print(f"  ROC-AUC={roc_auc_score(ds.y_test, test_proba):.4f}  "
          f"PR-AUC={average_precision_score(ds.y_test, test_proba):.4f}")
    print(f"  @thr={thr:.3f}  precision={nn_metrics['precision']:.4f}  "
          f"recall={nn_metrics['recall']:.4f}  f1={nn_metrics['f1_score']:.4f}")

    # Unsupervised GPD-EVT detector on distance-to-benign-centroid.
    with torch.no_grad():
        benign_emb = train_emb_t[torch.as_tensor(ds.y_train == 0)]
        ref = model.centroid(benign_emb)
        benign_dist = model.anomaly_distance(benign_emb, ref).cpu().numpy().ravel()
        test_dist = model.anomaly_distance(test_emb_t, ref).cpu().numpy().ravel()

    evt = POTAnomalyDetector(cfg.evt_init_level, cfg.evt_target_fpr)
    evt.fit(benign_dist)
    evt_preds = evt.predict(test_dist)
    evt_scores = evt.score_samples(test_dist)
    evt_metrics = _binary_metrics(ds.y_test, evt_preds)
    p = evt.params()
    print("\nGPD-EVT Detector (Peaks-Over-Threshold):")
    print(f"  GPD shape xi={p['gpd_shape_xi']:.4f}  scale beta={p['gpd_scale_beta']:.4f}  "
          f"n_peaks={p['n_peaks']}  fit_ok={p['gpd_fit_ok']}")
    print(f"  detection threshold z_q={p['detection_threshold_zq']:.4f} "
          f"(target FPR={cfg.evt_target_fpr})")
    print(f"  ROC-AUC={roc_auc_score(ds.y_test, evt_scores):.4f}  "
          f"PR-AUC={average_precision_score(ds.y_test, evt_scores):.4f}")
    print(f"  precision={evt_metrics['precision']:.4f}  "
          f"recall={evt_metrics['recall']:.4f}  f1={evt_metrics['f1_score']:.4f}  "
          f"achieved FPR={evt_metrics['false_positive_rate']:.4f}")


if __name__ == "__main__":
    main()
