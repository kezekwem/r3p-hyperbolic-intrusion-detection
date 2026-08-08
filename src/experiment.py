"""
End-to-end experiment that answers the research question:

    "Can hyperbolic embeddings combined with EVT improve detection of
     heavy-tailed network intrusion patterns?"

To make any 'improve' claim falsifiable, every result is reported as a 2x...
comparison:

  * geometry:  Hyperbolic (Poincaré)  vs  Euclidean   -> isolates hyperbolic effect
  * detector:  supervised NN, GPD-EVT (unsupervised), percentile (ablation)

Supporting fixes baked in: full seeding, class-weighted loss, early stopping on a
held-out validation set, threshold calibration on validation (never on test),
and imbalance-aware metrics (PR-AUC alongside ROC-AUC).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.svm import OneClassSVM

from src.evt import POTAnomalyDetector, PercentileAnomalyDetector
from src.hyperbolicity import delta_hyperbolicity, interpret
from src.models import EuclideanIDS, HyperbolicIDS


@dataclass
class TrainConfig:
    epochs: int = 200
    lr: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 20
    embedding_dim: int = 16
    hidden_dims: tuple = (128, 64)
    dropout: float = 0.3
    curvature: float = 1.0
    seed: int = 42
    evt_init_level: float = 0.95
    evt_target_fpr: float = 1e-2   # target false-alarm rate for both tail detectors
    device: str = "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _binary_metrics(y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _best_f1_threshold(y_val, val_scores) -> float:
    """Threshold on validation scores that maximises F1 (handles the 0.5 collapse)."""
    prec, rec, thr = precision_recall_curve(y_val, val_scores)
    f1 = np.divide(2 * prec * rec, prec + rec,
                   out=np.zeros_like(prec), where=(prec + rec) > 0)
    # precision_recall_curve returns len(thr) = len(prec) - 1
    best = int(np.nanargmax(f1[:-1])) if len(thr) else 0
    return float(thr[best]) if len(thr) else 0.5


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _train(model, ds, cfg: TrainConfig):
    device = cfg.device
    model = model.to(device)
    Xtr = torch.as_tensor(ds.X_train, dtype=torch.float32, device=device)
    ytr = torch.as_tensor(ds.y_train, dtype=torch.float32, device=device).unsqueeze(1)
    Xva = torch.as_tensor(ds.X_val, dtype=torch.float32, device=device)
    yva = torch.as_tensor(ds.y_val, dtype=torch.float32, device=device).unsqueeze(1)

    # Class-weighted loss for imbalance (pos_weight = n_neg / n_pos).
    n_pos = max(int((ds.y_train == 1).sum()), 1)
    n_neg = max(int((ds.y_train == 0).sum()), 1)
    pos_weight = torch.tensor([n_neg / n_pos], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                                 weight_decay=cfg.weight_decay)

    best_val, best_state, wait, epochs_run = float("inf"), None, 0, 0
    for epoch in range(cfg.epochs):
        epochs_run = epoch + 1
        model.train()
        optimizer.zero_grad()
        logits, _ = model(Xtr)
        loss = criterion(logits, ytr)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits, _ = model(Xva)
            val_loss = criterion(val_logits, yva).item()

        if val_loss < best_val - 1e-5:
            best_val, best_state, wait = val_loss, {
                k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, epochs_run


def _proba_and_embeddings(model, X, device):
    """Return (sigmoid probabilities, embedding tensor) for inputs X."""
    model.eval()
    with torch.no_grad():
        logits, emb = model(torch.as_tensor(X, dtype=torch.float32, device=device))
        proba = torch.sigmoid(logits).cpu().numpy().ravel()
    return proba, emb


# --------------------------------------------------------------------------- #
# Established baselines (A5): geometry-independent, computed on raw features.
# Each is fit on benign training rows only (one-class style) and thresholded at
# the SAME target false-alarm rate as the EVT/percentile detectors, so the
# hyperbolic-EVT result is positioned against standard methods, not only its twin.
# --------------------------------------------------------------------------- #
def _fpr_threshold(benign_scores, target_fpr):
    """Score cutoff whose benign exceedance rate matches the target FPR."""
    return float(np.quantile(np.asarray(benign_scores).ravel(), 1.0 - target_fpr))


def _detector_block(y_test, scores, preds):
    return {
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "pr_auc": float(average_precision_score(y_test, scores)),
        "metrics": _binary_metrics(y_test, preds),
    }


def baseline_detectors(ds, cfg: TrainConfig, max_ocsvm_fit: int = 5000) -> dict:
    """Isolation Forest, One-Class SVM, and Euclidean POT on the raw features."""
    rng = np.random.default_rng(cfg.seed)
    Xtr_benign = ds.X_train[ds.y_train == 0]
    Xte = ds.X_test
    q = cfg.evt_target_fpr
    out = {}

    # Isolation Forest (higher score_samples = more normal; negate for anomaly).
    iso = IsolationForest(n_estimators=200, random_state=cfg.seed, n_jobs=-1).fit(Xtr_benign)
    s_tr = -iso.score_samples(Xtr_benign)
    s_te = -iso.score_samples(Xte)
    thr = _fpr_threshold(s_tr, q)
    out["isolation_forest"] = _detector_block(ds.y_test, s_te, (s_te > thr).astype(int))

    # One-Class SVM (RBF). Subsample benign fit for tractability on large train.
    fit_idx = (rng.choice(len(Xtr_benign), size=min(max_ocsvm_fit, len(Xtr_benign)), replace=False))
    ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(Xtr_benign[fit_idx])
    s_tr = -ocsvm.decision_function(Xtr_benign).ravel()
    s_te = -ocsvm.decision_function(Xte).ravel()
    thr = _fpr_threshold(s_tr, q)
    out["one_class_svm"] = _detector_block(ds.y_test, s_te, (s_te > thr).astype(int))

    # Euclidean POT on raw features: distance to benign centroid, then GPD/POT.
    centroid = Xtr_benign.mean(axis=0, keepdims=True)
    d_tr = np.linalg.norm(Xtr_benign - centroid, axis=1)
    d_te = np.linalg.norm(Xte - centroid, axis=1)
    det = POTAnomalyDetector(cfg.evt_init_level, cfg.evt_target_fpr).fit(d_tr)
    out["raw_euclidean_pot"] = _detector_block(
        ds.y_test, det.score_samples(d_te), det.predict(d_te))

    # Supervised tabular baseline (uses labels, unlike the one-class methods above):
    # Random Forest on raw features, thresholded at the same target FPR via its
    # benign-train score quantile, for a like-for-like operating point.
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=200, random_state=cfg.seed, n_jobs=-1,
                                class_weight="balanced").fit(ds.X_train, ds.y_train)
    s_tr = rf.predict_proba(Xtr_benign)[:, 1]
    s_te = rf.predict_proba(Xte)[:, 1]
    out["random_forest_supervised"] = _detector_block(
        ds.y_test, s_te, (s_te > _fpr_threshold(s_tr, q)).astype(int))
    return out


# --------------------------------------------------------------------------- #
# Per-geometry evaluation
# --------------------------------------------------------------------------- #
def _evaluate_geometry(name, model, ds, cfg: TrainConfig) -> dict:
    model, epochs_run = _train(model, ds, cfg)

    val_proba, _ = _proba_and_embeddings(model, ds.X_val, cfg.device)
    test_proba, test_emb_t = _proba_and_embeddings(model, ds.X_test, cfg.device)
    _, train_emb_t = _proba_and_embeddings(model, ds.X_train, cfg.device)
    test_emb = test_emb_t.cpu().numpy()

    # ---- Supervised neural classifier ----
    thr = _best_f1_threshold(ds.y_val, val_proba)
    nn_block = {
        "roc_auc": float(roc_auc_score(ds.y_test, test_proba)),
        "pr_auc": float(average_precision_score(ds.y_test, test_proba)),
        "calibrated_threshold": thr,
        "at_calibrated_threshold": _binary_metrics(ds.y_test, (test_proba >= thr).astype(int)),
        "at_default_0.5": _binary_metrics(ds.y_test, (test_proba >= 0.5).astype(int)),
        "epochs_trained": epochs_run,
        "total_parameters": int(sum(p.numel() for p in model.parameters())),
    }

    # ---- Unsupervised detectors ----
    # Anomaly score = distance to the BENIGN centroid in embedding space, so the
    # "tail = anomaly" assumption holds (benign concentrates, attacks fall far).
    with torch.no_grad():
        benign_mask = torch.as_tensor(ds.y_train == 0)
        benign_train_emb = train_emb_t[benign_mask]
        ref = model.centroid(benign_train_emb)
        benign_train_dist = model.anomaly_distance(benign_train_emb, ref).cpu().numpy().ravel()
        test_dist = model.anomaly_distance(test_emb_t, ref).cpu().numpy().ravel()

    def run_detector(det):
        det.fit(benign_train_dist)
        scores = det.score_samples(test_dist)
        preds = det.predict(test_dist)
        out = {
            "roc_auc": float(roc_auc_score(ds.y_test, scores)),
            "pr_auc": float(average_precision_score(ds.y_test, scores)),
            "metrics": _binary_metrics(ds.y_test, preds),
            "params": det.params(),
        }
        return out

    # Both tail detectors aim for the SAME target FPR so the comparison is fair:
    # EVT extrapolates the threshold via the fitted GPD, the baseline uses the
    # empirical quantile (unreliable deep in the tail with few benign samples).
    evt = run_detector(POTAnomalyDetector(cfg.evt_init_level, cfg.evt_target_fpr))
    pct = run_detector(PercentileAnomalyDetector(percentile=100 * (1 - cfg.evt_target_fpr)))

    # Mechanism (per geometry): how far attacks sit beyond the benign tail.
    benign_test = test_dist[ds.y_test == 0]
    attack_test = test_dist[ds.y_test == 1]
    sep_ratio = (float(np.median(attack_test) / np.quantile(benign_test, 0.95))
                 if len(attack_test) and len(benign_test) else float("nan"))

    # Target-FPR calibration sweep (review note 1): does EVT's GPD-extrapolated
    # threshold track the target deep in the tail better than the empirical
    # percentile, where few benign training points exist? Realized FPR is measured
    # on held-out benign test flows.
    sweep = {}
    for q in (0.01, 0.005, 0.001, 0.0005):
        z_evt = POTAnomalyDetector(cfg.evt_init_level, q).fit(benign_train_dist).threshold_
        z_pct = float(np.quantile(benign_train_dist, 1 - q))
        sweep[str(q)] = {
            "target": q,
            "evt_realized_fpr": float(np.mean(benign_test > z_evt)),
            "pct_realized_fpr": float(np.mean(benign_test > z_pct)),
        }

    return {
        "neural_classifier": nn_block,
        "evt_gpd_detector": evt,
        "percentile_detector": pct,
        "tail_separation_ratio": sep_ratio,
        "fpr_sweep": sweep,
        "_test_embeddings": test_emb,   # popped before serialisation
    }


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def run(ds, cfg: TrainConfig | None = None) -> dict:
    cfg = cfg or TrainConfig()
    set_seed(cfg.seed)

    hyper = HyperbolicIDS(ds.n_features, cfg.hidden_dims, cfg.embedding_dim,
                          cfg.curvature, cfg.dropout)
    eucl = EuclideanIDS(ds.n_features, cfg.hidden_dims, cfg.embedding_dim, cfg.dropout)

    hyper_res = _evaluate_geometry("hyperbolic", hyper, ds, cfg)
    set_seed(cfg.seed)  # identical init conditions for a fair comparison
    eucl_res = _evaluate_geometry("euclidean", eucl, ds, cfg)

    hyper_emb = hyper_res.pop("_test_embeddings")
    eucl_res.pop("_test_embeddings")

    # Established baselines on raw features (A5).
    baselines = baseline_detectors(ds, cfg)

    # Premise check with sensitivity over subsample size + a shuffled control (A6).
    hyp_input = delta_hyperbolicity(ds.X_test, sample_size=200, random_state=cfg.seed)
    hyp_input["interpretation"] = interpret(hyp_input["delta_rel"])
    from src.hyperbolicity import delta_hyperbolicity_sensitivity
    hyp_sensitivity = delta_hyperbolicity_sensitivity(
        ds.X_test, sizes=(100, 200, 400), n_repeats=5, random_state=cfg.seed)

    results = {
        "research_question":
            "Can hyperbolic embeddings combined with EVT improve detection of "
            "heavy-tailed network intrusion patterns?",
        "data_source": ds.source,
        "split_mode": getattr(ds, "split_mode", "random"),
        "data_info": ds.info(),
        "config": {
            "seed": cfg.seed, "epochs_max": cfg.epochs, "lr": cfg.lr,
            "embedding_dim": cfg.embedding_dim, "hidden_dims": list(cfg.hidden_dims),
            "evt_init_level": cfg.evt_init_level, "evt_target_fpr": cfg.evt_target_fpr,
        },
        "hyperbolicity_of_input": hyp_input,
        "hyperbolicity_sensitivity": hyp_sensitivity,
        "hyperbolic": hyper_res,
        "euclidean": eucl_res,
        "baselines": baselines,
        "comparison": _summarise(hyper_res, eucl_res),
    }
    return results, hyper_emb


def _summarise(hyper, eucl) -> dict:
    def grab(block, det):
        b = block[det]
        if det == "neural_classifier":
            return {"roc_auc": b["roc_auc"], "pr_auc": b["pr_auc"],
                    "f1": b["at_calibrated_threshold"]["f1_score"]}
        return {"roc_auc": b["roc_auc"], "pr_auc": b["pr_auc"],
                "f1": b["metrics"]["f1_score"]}

    out = {}
    for det in ("neural_classifier", "evt_gpd_detector", "percentile_detector"):
        h, e = grab(hyper, det), grab(eucl, det)
        out[det] = {
            "hyperbolic": h, "euclidean": e,
            "hyperbolic_better_pr_auc": bool(h["pr_auc"] > e["pr_auc"]),
            "pr_auc_delta_hyper_minus_eucl": float(h["pr_auc"] - e["pr_auc"]),
        }
    # Does EVT(GPD) beat the percentile baseline (within hyperbolic geometry)?
    out["evt_vs_percentile_hyperbolic"] = {
        "evt_gpd_f1": hyper["evt_gpd_detector"]["metrics"]["f1_score"],
        "percentile_f1": hyper["percentile_detector"]["metrics"]["f1_score"],
        "evt_gpd_fpr": hyper["evt_gpd_detector"]["metrics"]["false_positive_rate"],
        "percentile_fpr": hyper["percentile_detector"]["metrics"]["false_positive_rate"],
    }
    return out
