"""
Hyperbolic (Poincaré) and Euclidean neural network models for intrusion detection.

The two classifiers share an identical architecture except for the embedding
geometry, so any performance gap isolates the effect of hyperbolic geometry —
which is exactly what the research question asks.

Fixes over the original:
  * Classifier input width is ``embedding_dim + 1`` (embedding ++ distance), the
    original hard-coded ``embedding_dim`` and crashed with a 17-vs-16 matmul.
  * ``HyperbolicIDS`` is a real module-level alias (the original buried the
    assignment inside the EVT class body, so the name never existed).
  * A matching :class:`EuclideanIDS` baseline is provided for ablation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from geoopt import PoincareBall


class _DistanceClassifierMixin:
    """Shared classification head: [embedding ++ distance-from-origin] -> logit."""

    def _build_head(self, embedding_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(embedding_dim + 1, 32),   # +1 for the distance feature
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1),
        )


class HyperbolicIDS(nn.Module, _DistanceClassifierMixin):
    """Hyperbolic (Poincaré ball) neural network for intrusion detection.

    Returns raw logits (no sigmoid) so callers can use the numerically stable
    ``BCEWithLogitsLoss`` and apply class weighting.
    """

    def __init__(self, input_dim, hidden_dims=(128, 64), embedding_dim=16,
                 curvature=1.0, dropout=0.3):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.curvature = curvature
        self.manifold = PoincareBall(c=curvature)

        layers, in_dim = [], input_dim
        for out_dim in hidden_dims:
            layers += [nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = out_dim
        self.feature_extractor = nn.Sequential(*layers)
        self.to_embedding = nn.Linear(in_dim, embedding_dim)
        self.classifier = self._build_head(embedding_dim, dropout)

    def embed(self, x):
        """Map inputs onto the Poincaré ball."""
        h = self.feature_extractor(x)
        tangent = self.to_embedding(h)
        return self.manifold.expmap0(tangent)

    def distance(self, embeddings):
        """Geodesic distance from the origin of the ball."""
        return self.manifold.dist0(embeddings)

    def centroid(self, embeddings):
        """Approximate Fréchet mean: tangent-space mean mapped back to the ball."""
        tangent_mean = self.manifold.logmap0(embeddings).mean(dim=0, keepdim=True)
        return self.manifold.expmap0(tangent_mean)

    def anomaly_distance(self, embeddings, reference):
        """Geodesic distance from each embedding to a reference point (benign centroid)."""
        return self.manifold.dist(embeddings, reference.expand_as(embeddings))

    def forward(self, x):
        emb = self.embed(x)
        dist = self.distance(emb).unsqueeze(1)
        logits = self.classifier(torch.cat([emb, dist], dim=1))
        return logits, emb


class EuclideanIDS(nn.Module, _DistanceClassifierMixin):
    """Euclidean twin of :class:`HyperbolicIDS` (identical capacity, no manifold).

    Used as the control condition for the hyperbolic-vs-Euclidean comparison.
    """

    def __init__(self, input_dim, hidden_dims=(128, 64), embedding_dim=16,
                 dropout=0.3):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim

        layers, in_dim = [], input_dim
        for out_dim in hidden_dims:
            layers += [nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = out_dim
        self.feature_extractor = nn.Sequential(*layers)
        self.to_embedding = nn.Linear(in_dim, embedding_dim)
        self.classifier = self._build_head(embedding_dim, dropout)

    def embed(self, x):
        return self.to_embedding(self.feature_extractor(x))

    @staticmethod
    def distance(embeddings):
        """Euclidean distance from the origin (L2 norm)."""
        return torch.norm(embeddings, dim=1)

    @staticmethod
    def centroid(embeddings):
        return embeddings.mean(dim=0, keepdim=True)

    @staticmethod
    def anomaly_distance(embeddings, reference):
        """Euclidean distance from each embedding to a reference (benign centroid)."""
        return torch.norm(embeddings - reference, dim=1)

    def forward(self, x):
        emb = self.embed(x)
        dist = self.distance(emb).unsqueeze(1)
        logits = self.classifier(torch.cat([emb, dist], dim=1))
        return logits, emb


# Backward-compatible alias (the original used this name in saved results).
Model_test = HyperbolicIDS

# The EVT detector now lives in src/evt.py (it is a real GPD model, not a
# percentile cutoff). Re-exported here for import-path compatibility.
from src.evt import POTAnomalyDetector, PercentileAnomalyDetector  # noqa: E402

# Legacy name kept so old imports do not break.
EVTAnomalyDetector = POTAnomalyDetector

__all__ = [
    "HyperbolicIDS",
    "EuclideanIDS",
    "Model_test",
    "POTAnomalyDetector",
    "PercentileAnomalyDetector",
    "EVTAnomalyDetector",
]
