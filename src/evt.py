"""
Extreme Value Theory anomaly detectors.

``POTAnomalyDetector`` implements a genuine Peaks-Over-Threshold (POT) model:
it fits a Generalised Pareto Distribution (GPD) to the tail of benign anomaly
scores and derives a detection threshold for a target false-alarm probability.
This follows Siffer et al., "Anomaly Detection in Streams with Extreme Value
Theory" (KDD 2017).

``PercentileAnomalyDetector`` is the naive percentile cut-off the project used
before (kept only as an ablation baseline — it is NOT extreme value theory).

Both operate on a 1-D array of scalar anomaly *scores* (here: distances from the
origin of the embedding space), so they are agnostic to whether the geometry is
hyperbolic or Euclidean.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import genpareto


class POTAnomalyDetector:
    """Peaks-Over-Threshold detector backed by a fitted GPD tail model.

    Args:
        init_level: quantile of the benign scores used as the POT threshold ``t``
            above which the GPD is fit (e.g. 0.95 -> top 5% are "peaks").
        target_fpr: desired probability of a false alarm ``q``; the detection
            threshold ``z_q`` is chosen so a benign score exceeds it with prob q.
        min_peaks: minimum number of exceedances required to trust the GPD fit;
            below this we warn and fall back to the plain ``init_level`` quantile.
    """

    def __init__(self, init_level: float = 0.95, target_fpr: float = 1e-3,
                 min_peaks: int = 50):
        if not 0 < init_level < 1:
            raise ValueError("init_level must be in (0, 1)")
        if not 0 < target_fpr < 1:
            raise ValueError("target_fpr must be in (0, 1)")
        self.init_level = init_level
        self.target_fpr = target_fpr
        self.min_peaks = min_peaks
        self.is_evt = True  # genuine GPD fit (vs. the percentile baseline)

        # Fitted state
        self.t_ = None          # POT threshold
        self.shape_ = None      # GPD shape xi
        self.scale_ = None      # GPD scale beta
        self.n_ = None          # number of calibration scores
        self.n_peaks_ = None    # number of exceedances
        self.threshold_ = None  # detection threshold z_q
        self._calib = None      # sorted benign scores (for empirical survival)
        self.fit_ok_ = False    # True if a real GPD was fit

    # ------------------------------------------------------------------ #
    def fit(self, benign_scores: np.ndarray) -> "POTAnomalyDetector":
        """Fit the GPD tail on benign anomaly scores."""
        s = np.asarray(benign_scores, dtype=np.float64).ravel()
        s = s[np.isfinite(s)]
        if s.size == 0:
            raise ValueError("No finite benign scores to fit on.")

        self.n_ = s.size
        self._calib = np.sort(s)
        self.t_ = float(np.quantile(s, self.init_level))

        peaks = s[s > self.t_] - self.t_
        self.n_peaks_ = int(peaks.size)

        if self.n_peaks_ < self.min_peaks:
            warnings.warn(
                f"Only {self.n_peaks_} exceedances over the "
                f"{self.init_level:.0%} threshold (< {self.min_peaks}); GPD fit "
                "is unreliable, falling back to a percentile threshold.",
                RuntimeWarning, stacklevel=2,
            )
            self.shape_, self.scale_ = 0.0, 0.0
            self.threshold_ = float(np.quantile(s, max(self.init_level, 1 - self.target_fpr)))
            self.fit_ok_ = False
            return self

        # MLE fit of the GPD to the exceedances (location pinned at 0).
        shape, _, scale = genpareto.fit(peaks, floc=0.0)
        self.shape_, self.scale_ = float(shape), float(scale)
        self.threshold_ = self._quantile_z(self.target_fpr)
        self.fit_ok_ = True
        return self

    # ------------------------------------------------------------------ #
    def _quantile_z(self, q: float) -> float:
        """POT detection threshold z_q for false-alarm probability q (Siffer eq.)."""
        ratio = q * self.n_ / self.n_peaks_
        if abs(self.shape_) < 1e-8:
            z = self.t_ - self.scale_ * np.log(ratio)
        else:
            z = self.t_ + (self.scale_ / self.shape_) * (ratio ** (-self.shape_) - 1.0)
        return float(z)

    def _survival(self, scores: np.ndarray) -> np.ndarray:
        """P(X >= score) under the fitted tail (empirical below ``t``)."""
        s = np.asarray(scores, dtype=np.float64).ravel()
        out = np.empty_like(s)

        above = s > self.t_
        # Tail: GPD survival scaled by the exceedance rate Nt/n.
        rate = self.n_peaks_ / self.n_
        out[above] = rate * genpareto.sf(s[above] - self.t_, self.shape_, loc=0.0,
                                         scale=max(self.scale_, 1e-12))
        # Body: empirical survival among calibration scores.
        if (~above).any():
            idx = np.searchsorted(self._calib, s[~above], side="left")
            out[~above] = 1.0 - idx / self.n_
        return np.clip(out, 0.0, 1.0)

    # ------------------------------------------------------------------ #
    def predict(self, scores: np.ndarray) -> np.ndarray:
        """1 = anomaly (score exceeds the calibrated detection threshold)."""
        if self.threshold_ is None:
            raise RuntimeError("Detector not fitted.")
        return (np.asarray(scores).ravel() > self.threshold_).astype(int)

    def score_samples(self, scores: np.ndarray) -> np.ndarray:
        """Calibrated anomaly score in [0, 1] (1 - tail survival), for ROC/PR."""
        return 1.0 - self._survival(scores)

    def params(self) -> dict:
        return {
            "method": "POT-GPD",
            "init_level": self.init_level,
            "target_fpr": self.target_fpr,
            "pot_threshold_t": self.t_,
            "gpd_shape_xi": self.shape_,
            "gpd_scale_beta": self.scale_,
            "n_calibration": self.n_,
            "n_peaks": self.n_peaks_,
            "detection_threshold_zq": self.threshold_,
            "gpd_fit_ok": self.fit_ok_,
        }


class PercentileAnomalyDetector:
    """Naive percentile threshold (the project's original 'EVT'). Ablation only."""

    def __init__(self, percentile: float = 95.0):
        self.percentile = percentile
        self.is_evt = False
        self.threshold_ = None
        self._calib = None
        self.n_ = None

    def fit(self, benign_scores: np.ndarray) -> "PercentileAnomalyDetector":
        s = np.asarray(benign_scores, dtype=np.float64).ravel()
        s = s[np.isfinite(s)]
        self._calib = np.sort(s)
        self.n_ = s.size
        self.threshold_ = float(np.percentile(s, self.percentile))
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        if self.threshold_ is None:
            raise RuntimeError("Detector not fitted.")
        return (np.asarray(scores).ravel() > self.threshold_).astype(int)

    def score_samples(self, scores: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(self._calib, np.asarray(scores).ravel(), side="left")
        return np.clip(idx / self.n_, 0.0, 1.0)

    def params(self) -> dict:
        return {
            "method": "percentile",
            "percentile": self.percentile,
            "detection_threshold": self.threshold_,
        }
