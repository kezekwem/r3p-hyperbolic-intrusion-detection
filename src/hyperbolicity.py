"""
Gromov delta-hyperbolicity estimator.

Measures how "tree-like" (hyperbolic) a metric space is via the 4-point
condition. We report the relative hyperbolicity ``delta_rel = 2*delta / diam``,
which lies in [0, 1]:

    delta_rel -> 0   : tree-like, strongly hyperbolic  (favours hyperbolic embeddings)
    delta_rel -> 1   : far from hyperbolic             (Euclidean is fine)

This directly tests the premise behind the research question — that network
traffic has hierarchical, heavy-tailed structure better served by hyperbolic
geometry. Computation is O(n^3) in the sample size, so we subsample.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist, squareform


def delta_hyperbolicity(points: np.ndarray, sample_size: int = 200,
                        random_state: int = 42) -> dict:
    """Estimate Gromov delta-hyperbolicity from a sample of points.

    Args:
        points: (n, d) array; pairwise Euclidean distances are used.
        sample_size: number of points to subsample for the O(n^3) computation.
        random_state: seed for subsampling.

    Returns:
        dict with ``delta``, ``diam``, ``delta_rel`` and the ``sample_size`` used.
    """
    rng = np.random.default_rng(random_state)
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n > sample_size:
        pts = pts[rng.choice(n, size=sample_size, replace=False)]
    m = len(pts)
    if m < 4:
        return {"delta": float("nan"), "diam": float("nan"),
                "delta_rel": float("nan"), "sample_size": m}

    D = squareform(pdist(pts, metric="euclidean"))
    diam = float(D.max())

    # Gromov product w.r.t. base point 0:  (x, y)_w = 1/2 (d(x,w)+d(y,w)-d(x,y))
    row0 = D[0:1, :]
    G = 0.5 * (row0 + row0.T - D)

    # delta = max_{i,j,k} [ min(G[i,k], G[k,j]) - G[i,j] ]  (4-point condition).
    # Computed as the (max,min) matrix "product" of G minus G, looping over k to
    # keep memory at O(m^2).
    maxmin = np.full_like(G, -np.inf)
    for k in range(m):
        np.maximum(maxmin, np.minimum(G[:, k][:, None], G[k, :][None, :]), out=maxmin)
    delta = float((maxmin - G).max())

    return {
        "delta": delta,
        "diam": diam,
        "delta_rel": float(2.0 * delta / diam) if diam > 0 else float("nan"),
        "sample_size": m,
    }


def delta_hyperbolicity_sensitivity(points: np.ndarray, sizes=(100, 200, 400),
                                    n_repeats: int = 5, random_state: int = 42) -> dict:
    """Sensitivity of delta_rel to subsample size and random draw, plus a control.

    For each subsample size we draw ``n_repeats`` independent random subsamples and
    report the mean and 95% CI of ``delta_rel``. We also compute a *shuffled control*:
    each feature column is permuted independently (destroying joint/hierarchical
    structure), which should push delta_rel upward (less tree-like) and confirm the
    measured hyperbolicity reflects real structure rather than an artifact.
    """
    rng = np.random.default_rng(random_state)
    pts = np.asarray(points, dtype=np.float64)

    def ci95(vals):
        v = np.asarray(vals, float)
        m = float(v.mean())
        if len(v) < 2:
            return m, float("nan")
        from scipy.stats import t
        h = float(t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
        return m, h

    by_size = {}
    for s in sizes:
        vals = [delta_hyperbolicity(pts, sample_size=s,
                                    random_state=int(rng.integers(1 << 31)))["delta_rel"]
                for _ in range(n_repeats)]
        m, h = ci95(vals)
        by_size[str(s)] = {"mean": m, "ci95_half": h,
                           "values": [round(v, 4) for v in vals]}

    # Shuffled control at the middle size.
    ctrl_size = sizes[len(sizes) // 2]
    ctrl_vals = []
    for _ in range(n_repeats):
        shuffled = pts.copy()
        for j in range(shuffled.shape[1]):
            shuffled[:, j] = shuffled[rng.permutation(len(shuffled)), j]
        ctrl_vals.append(delta_hyperbolicity(
            shuffled, sample_size=ctrl_size,
            random_state=int(rng.integers(1 << 31)))["delta_rel"])
    cm, ch = ci95(ctrl_vals)

    return {
        "by_size": by_size,
        "shuffled_control": {"size": ctrl_size, "mean": cm, "ci95_half": ch,
                             "values": [round(v, 4) for v in ctrl_vals]},
        "n_repeats": n_repeats,
    }


def interpret(delta_rel: float) -> str:
    if not np.isfinite(delta_rel):
        return "undetermined"
    if delta_rel < 0.25:
        return "strongly hyperbolic (tree-like) — favours hyperbolic embeddings"
    if delta_rel < 0.5:
        return "moderately hyperbolic"
    return "weakly/non-hyperbolic — Euclidean geometry likely sufficient"
