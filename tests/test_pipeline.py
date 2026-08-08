"""Fast regression tests for the rebuilt pipeline (no real data required)."""

import numpy as np
import pytest
import torch

from src.data_loader import DataLoader, assert_real_data_source
from src.evt import POTAnomalyDetector, PercentileAnomalyDetector
from src.experiment import TrainConfig, run
from src.hyperbolicity import delta_hyperbolicity
from src.models import EVTAnomalyDetector, HyperbolicIDS, Model_test, EuclideanIDS


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def test_hyperbolic_forward_shape_no_matmul_bug():
    """Regression for the original (32x17 @ 16x32) classifier-head crash."""
    model = HyperbolicIDS(input_dim=78, embedding_dim=16)
    logits, emb = model(torch.randn(8, 78))
    assert logits.shape == (8, 1)
    assert emb.shape == (8, 16)


def test_hyperbolicids_alias_is_module_level():
    assert Model_test is HyperbolicIDS  # original buried this inside a class body


def test_euclidean_baseline_matches_param_count_order():
    h = HyperbolicIDS(78, (128, 64), 16)
    e = EuclideanIDS(78, (128, 64), 16)
    # Identical learnable network capacity; the hyperbolic model additionally
    # carries the PoincareBall curvature scalar, so it differs by at most 1.
    assert abs(sum(p.numel() for p in h.parameters())
               - sum(p.numel() for p in e.parameters())) <= 1


# --------------------------------------------------------------------------- #
# EVT detector
# --------------------------------------------------------------------------- #
def test_pot_detector_fits_gpd_and_calibrates_fpr():
    rng = np.random.default_rng(0)
    benign = rng.standard_exponential(20000)        # heavy-ish right tail
    det = POTAnomalyDetector(init_level=0.95, target_fpr=0.02).fit(benign)
    assert det.fit_ok_ and det.is_evt
    assert det.threshold_ > det.t_                   # detection threshold beyond POT level
    # Achieved false-alarm rate on a fresh benign sample tracks the target.
    fresh = rng.standard_exponential(20000)
    achieved = det.predict(fresh).mean()
    assert abs(achieved - 0.02) < 0.01


def test_pot_is_not_just_a_percentile():
    """The GPD detection threshold should differ from the naive percentile."""
    rng = np.random.default_rng(1)
    benign = rng.standard_exponential(20000)
    pot = POTAnomalyDetector(init_level=0.95, target_fpr=1e-4).fit(benign)
    pct = PercentileAnomalyDetector(percentile=99.99).fit(benign)
    # Deep in the tail (1e-4) the empirical quantile is sample-capped; GPD extrapolates.
    assert pot.fit_ok_
    assert pot.threshold_ != pct.threshold_


def test_evt_alias_points_to_pot():
    assert EVTAnomalyDetector is POTAnomalyDetector


# --------------------------------------------------------------------------- #
# Hyperbolicity
# --------------------------------------------------------------------------- #
def test_delta_hyperbolicity_range():
    pts = np.random.default_rng(2).standard_normal((150, 8))
    out = delta_hyperbolicity(pts, sample_size=100)
    assert 0.0 <= out["delta_rel"] <= 1.0
    assert np.isfinite(out["delta"])


# --------------------------------------------------------------------------- #
# Data loader
# --------------------------------------------------------------------------- #
def test_synthetic_fallback_is_loud_and_flagged(recwarn):
    ds = DataLoader(balanced=True, balanced_per_class=200).load(data_dir="/tmp/__no_such_dir__")
    assert ds.source == "synthetic"
    assert ds.n_features == 78
    assert any("synthetic" in str(w.message).lower() for w in recwarn.list)


def test_no_train_test_leakage_split_disjoint():
    ds = DataLoader(balanced=True, balanced_per_class=300).load(data_dir="/tmp/__no_such_dir__")
    n = len(ds.X_train) + len(ds.X_val) + len(ds.X_test)
    assert n == len(set(map(tuple, np.vstack([ds.X_train, ds.X_val, ds.X_test]).round(6))))


# --------------------------------------------------------------------------- #
# End-to-end (synthetic, tiny)
# --------------------------------------------------------------------------- #
def test_experiment_runs_and_reports_comparison():
    ds = DataLoader(balanced=True, balanced_per_class=400).load(data_dir="/tmp/__no_such_dir__")
    results, emb = run(ds, TrainConfig(epochs=5, seed=0))
    for key in ("hyperbolic", "euclidean", "comparison", "hyperbolicity_of_input", "data_source"):
        assert key in results
    assert results["data_source"] == "synthetic"
    assert emb.shape[0] == len(ds.X_test)
    assert 0.0 <= results["hyperbolic"]["neural_classifier"]["pr_auc"] <= 1.0


# --------------------------------------------------------------------------- #
# CI guard: a synthetic run must never become a reported aggregate
# --------------------------------------------------------------------------- #
def test_synthetic_source_is_rejected():
    """run_experiments calls this before saving; synthetic must raise, real must pass."""
    with pytest.raises(RuntimeError, match="synthetic|real"):
        assert_real_data_source("synthetic")
    # real is the only accepted source and must not raise
    assert_real_data_source("real")
