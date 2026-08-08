"""
STUB (Tier B / future work, item B1) — a genuinely label-free hyperbolic embedding.

NOT IMPLEMENTED AND NOT RUN. The current study trains the representation with
class-weighted BCE, so it is a *supervised* representation followed by a benign-tail
EVT detector; the paper makes no label-free claim. To substantiate a true label-free
result, the representation should be learned **without attack labels** and then scored
by the same benign-tail GPD/POT detector already in ``src/evt.py``.

Three candidate label-free objectives (train on benign traffic only):
  1. One-class compactness (Deep SVDD): minimise distance of benign embeddings to a
     fixed hyperbolic centre; anomalies fall far from it.
  2. Autoencoder reconstruction: reconstruct benign flows through a hyperbolic
     bottleneck; reconstruction error (or distance-to-centroid) is the anomaly score.
  3. Self-supervised / contrastive: augmentations of benign flows pulled together on
     the Poincaré ball; attacks land off-manifold.

Evaluation would reuse the existing harness (multi-seed CIs, paired tests, day-holdout,
baselines) and compare against the supervised representation reported in the paper.
"""

from __future__ import annotations

import torch.nn as nn

from src.models import HyperbolicIDS  # reuse the encoder; only the objective changes


class HyperbolicDeepSVDD(nn.Module):  # pragma: no cover - stub, not executed
    """Placeholder for a one-class (Deep SVDD-style) hyperbolic encoder.

    Intended training (benign only): minimise the mean hyperbolic distance of benign
    embeddings to a fixed reference centre ``c`` (computed from an initial forward pass),
    with no labels. Left unimplemented on purpose.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "Tier B (B1): label-free hyperbolic embedding is future work and is not "
            "implemented. See src/label_free_stub.py."
        )
