"""
Data loader and preprocessing for CIC-IDS2017 (and UNSW-NB15) datasets.

Design goals (fixes over the original):
  * Real-vs-synthetic provenance is explicit: every returned :class:`Dataset`
    carries ``source`` ('real' or 'synthetic') and the synthetic fallback is
    raised as a loud ``warnings.warn`` (not a silent ``print``).
  * Infinity / NaN are both handled. CIC-IDS2017 contains ``inf`` in
    ``Flow Bytes/s`` / ``Flow Packets/s``; the original only did ``fillna(0)``
    and crashed StandardScaler on real data.
  * No train/test leakage: the scaler is fit on the TRAIN split only and then
    applied to validation/test. The original fit the scaler on the full matrix
    before splitting.
  * A proper train / validation / test split is produced so early stopping and
    threshold calibration never touch the test set.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def assert_real_data_source(source: str) -> None:
    """Guard: refuse to treat a synthetic-data run as a reported result.

    The loader falls back to a synthetic generator when no real CSVs are found.
    That fallback is fine for a quick smoke test, but a synthetic run must never
    silently become a reported aggregate. Call this before saving any aggregate.

    Raises:
        RuntimeError: if ``source`` is anything other than ``"real"``.
    """
    if source != "real":
        raise RuntimeError(
            f"Refusing to produce a reported result from data_source={source!r} "
            "(expected 'real'). Place the real CIC-IDS2017 / UNSW-NB15 CSVs in "
            "data/, or pass --allow-synthetic for an explicitly non-reportable "
            "smoke test."
        )


@dataclass
class Dataset:
    """A fully-split, scaled dataset plus provenance metadata."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    source: str                      # 'real' or 'synthetic'
    dataset_name: str
    scaler: StandardScaler
    files_used: List[str] = field(default_factory=list)
    split_mode: str = "random"       # 'random' or 'day' (leakage-resistant)
    test_days: List[str] = field(default_factory=list)

    @property
    def n_features(self) -> int:
        return self.X_train.shape[1]

    def info(self) -> dict:
        def counts(y):
            return {"benign": int((y == 0).sum()), "attack": int((y == 1).sum())}

        return {
            "source": self.source,
            "dataset": self.dataset_name,
            "n_features": self.n_features,
            "train_samples": int(len(self.X_train)),
            "val_samples": int(len(self.X_val)),
            "test_samples": int(len(self.X_test)),
            "train_class_counts": counts(self.y_train),
            "val_class_counts": counts(self.y_val),
            "test_class_counts": counts(self.y_test),
            "files_used": self.files_used,
        }


class DataLoader:
    """Load and preprocess network intrusion detection datasets."""

    def __init__(
        self,
        dataset_name: str = "cic-ids2017",
        val_size: float = 0.15,
        test_size: float = 0.15,
        random_state: int = 42,
        balanced: bool = True,
        balanced_per_class: int = 5000,
        max_files: int = 8,
        max_samples: int = 40000,
        split_mode: str = "random",
        test_days=("Friday",),
    ):
        """
        Args:
            dataset_name: 'cic-ids2017' or 'unsw-nb15'.
            val_size, test_size: fractions of the data held out.
            random_state: seed for all sampling/splitting.
            balanced: if True, draw an equal number of benign/attack rows
                (``balanced_per_class`` each) before splitting. This matches the
                study's "balanced sample" protocol and keeps CPU training fast.
                If False, the natural (heavily imbalanced) distribution is used.
            balanced_per_class: target rows per class when ``balanced``.
            max_files: cap on number of CSVs to read (real data only).
            max_samples: in imbalanced mode, stratified-subsample to at most this
                many rows while preserving the natural class ratio (keeps CPU
                full-batch training tractable on the full ~2.8M-flow corpus).
        """
        self.dataset_name = dataset_name.lower()
        self.val_size = val_size
        self.test_size = test_size
        self.random_state = random_state
        self.balanced = balanced
        self.balanced_per_class = balanced_per_class
        self.max_files = max_files
        self.max_samples = max_samples
        # 'random' = stratified random split; 'day' = hold out whole CIC-IDS2017
        # day-files for test (leakage-resistant, A3). test_days = filename tokens.
        self.split_mode = split_mode
        self.test_days = tuple(test_days)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def load_raw(self, data_dir: str = "data"):
        """Read the raw combined (X, y, feature_names, source, files) once.

        Separated from :meth:`prepare` so multi-seed studies can parse the CSVs
        a single time and resample/split cheaply per seed.
        """
        if self.dataset_name == "cic-ids2017":
            X, y, feature_names, files, groups = self._load_cic_ids2017(Path(data_dir))
        elif self.dataset_name == "unsw-nb15":
            X, y, feature_names, files, groups = self._load_unsw_nb15(Path(data_dir))
        else:
            raise ValueError(f"Unknown dataset: {self.dataset_name}")
        source = "synthetic" if not files else "real"
        return X, y, feature_names, source, files, groups

    def prepare(self, X, y, feature_names, source, files, groups=None, seed=None) -> Dataset:
        """Balance/subsample, split, and scale raw data for one seed."""
        seed = self.random_state if seed is None else seed
        if self.split_mode == "day" and groups is not None:
            return self._finalize_day(X, y, feature_names, source, files, groups, seed)
        if self.split_mode == "day":
            warnings.warn("Day-holdout split requested but no per-row day groups are "
                          "available (synthetic data); using random split.",
                          RuntimeWarning, stacklevel=2)
        if self.balanced:
            X, y = self._balance(X, y, seed)
        elif self.max_samples and len(X) > self.max_samples:
            X, y = self._subsample(X, y, seed, self.max_samples)
        return self._finalize(X, y, feature_names, source, files, seed)

    def load(self, data_dir: str = "data") -> Dataset:
        return self.prepare(*self.load_raw(data_dir))

    # ------------------------------------------------------------------ #
    # CIC-IDS2017
    # ------------------------------------------------------------------ #
    def _load_cic_ids2017(self, data_dir: Path):
        csv_files = sorted(
            f for f in data_dir.glob("**/*.csv")
            if f.suffix == ".csv" and "network-intrusion-dataset" not in f.name
            and "unsw" not in str(f).lower()   # keep the UNSW-NB15 subfolder out of CIC
        )

        if not csv_files:
            warnings.warn(
                "Real CIC-IDS2017 CSVs not found under "
                f"'{data_dir}/'. FALLING BACK TO SYNTHETIC DATA — results are "
                "NOT scientifically meaningful. Download the MachineLearningCVE "
                "CSVs into data/ to run on real traffic.",
                RuntimeWarning,
                stacklevel=2,
            )
            X, y, feature_names = self._synthetic(78, "cic-ids2017")
            return X, y, feature_names, [], None

        print(f"Loading real CIC-IDS2017 data from {len(csv_files)} file(s)...")
        all_X, all_y, all_g, feature_names, used = [], [], [], None, []
        for csv_file in csv_files[: self.max_files]:
            df = pd.read_csv(csv_file, low_memory=False)
            label_cols = [c for c in df.columns if "label" in c.lower()]
            if not label_cols:
                continue
            y = (df[label_cols[0]].astype(str).str.strip().str.lower() != "benign").astype(int).values
            X = df.select_dtypes(include=[np.number])
            if feature_names is None:
                feature_names = X.columns.tolist()
            X = X.reindex(columns=feature_names)
            all_X.append(X.values.astype(np.float64))
            all_y.append(y)
            all_g.append(np.full(len(y), csv_file.name, dtype=object))  # per-row day/file
            used.append(csv_file.name)
            print(
                f"  {csv_file.name:50s} | rows: {len(y):7d} | "
                f"benign: {(y == 0).sum():7d} | attack: {(y == 1).sum():7d}"
            )

        if not all_X:
            raise ValueError(
                "Found CSV files but none contained a 'Label' column; "
                "check that data/ holds CIC-IDS2017 MachineLearningCVE CSVs."
            )

        X = np.vstack(all_X)
        y = np.concatenate(all_y)
        groups = np.concatenate(all_g)
        X = self._clean_non_finite(X)
        print(f"  Combined: {X.shape} | benign={int((y == 0).sum())} attack={int((y == 1).sum())}")
        return X, y, feature_names, used, groups

    # ------------------------------------------------------------------ #
    # UNSW-NB15 (second benchmark, A-tier review: cross-dataset replication)
    # ------------------------------------------------------------------ #
    def _load_unsw_nb15(self, data_dir: Path):
        """Load UNSW-NB15 CSVs from data/unsw-nb15/. Categorical fields (proto,
        service, state) are encoded so the same pipeline applies; ``label`` is the
        binary target. Returns groups=None (random split only; attack-family holdout
        is documented future work)."""
        folder = data_dir / "unsw-nb15"
        csvs = sorted(folder.glob("*.csv")) if folder.exists() else []
        frames, used = [], []
        for f in csvs:
            df = pd.read_csv(f, low_memory=False)
            if not any(c.lower() == "label" for c in df.columns):
                continue            # skip the feature-dictionary CSV
            frames.append(df); used.append(f.name)

        if not frames:
            warnings.warn(
                f"UNSW-NB15 CSVs not found under '{folder}/'. FALLING BACK TO "
                "SYNTHETIC DATA. Download UNSW_NB15_training-set.csv (and testing-set) "
                "into data/unsw-nb15/ (see data/README.md).",
                RuntimeWarning, stacklevel=2)
            X, y, feature_names = self._synthetic(49, "unsw-nb15")
            return X, y, feature_names, [], None

        print(f"Loading real UNSW-NB15 data from {len(frames)} file(s)...")
        df = pd.concat(frames, ignore_index=True)
        label_col = [c for c in df.columns if c.lower() == "label"][0]
        y = df[label_col].astype(int).values
        drop = [c for c in df.columns if c.lower() in ("id", "attack_cat", "label")]
        feat = df.drop(columns=drop)

        parts, names = [], []
        # Frequency-encode the high-cardinality 'proto'; one-hot 'service' & 'state'.
        if "proto" in feat.columns:
            freq = feat["proto"].map(feat["proto"].value_counts(normalize=True))
            parts.append(freq.to_numpy(dtype=np.float64).reshape(-1, 1)); names.append("proto_freq")
            feat = feat.drop(columns=["proto"])
        onehot = [c for c in ("service", "state") if c in feat.columns]
        if onehot:
            dummies = pd.get_dummies(feat[onehot], prefix=onehot)
            parts.append(dummies.to_numpy(dtype=np.float64)); names += list(dummies.columns)
            feat = feat.drop(columns=onehot)
        num = feat.select_dtypes(include=[np.number])
        parts.append(num.to_numpy(dtype=np.float64)); names += list(num.columns)

        X = self._clean_non_finite(np.hstack(parts))
        print(f"  Combined: {X.shape} | benign={int((y == 0).sum())} attack={int((y == 1).sum())} "
              f"| {len(names)} features")
        return X, y, names, used, None

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _clean_non_finite(X: np.ndarray) -> np.ndarray:
        """Replace +/-inf with NaN then NaN with 0 (CIC-IDS2017 has inf rates)."""
        X = np.where(np.isfinite(X), X, np.nan)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X

    def _balance(self, X: np.ndarray, y: np.ndarray, seed: int):
        rng = np.random.default_rng(seed)
        benign_idx = np.where(y == 0)[0]
        attack_idx = np.where(y == 1)[0]
        n = min(self.balanced_per_class, len(benign_idx), len(attack_idx))
        if n == 0:
            warnings.warn(
                "Balancing requested but one class is empty; using all rows.",
                RuntimeWarning,
                stacklevel=2,
            )
            return X, y
        sel = np.concatenate([
            rng.choice(benign_idx, size=n, replace=False),
            rng.choice(attack_idx, size=n, replace=False),
        ])
        rng.shuffle(sel)
        return X[sel], y[sel]

    def _subsample(self, X: np.ndarray, y: np.ndarray, seed: int, n: int):
        """Stratified subsample to ``n`` rows, preserving the natural class ratio."""
        rng = np.random.default_rng(seed)
        keep = []
        for cls in (0, 1):
            idx = np.where(y == cls)[0]
            take = max(1, round(n * len(idx) / len(y)))
            take = min(take, len(idx))
            keep.append(rng.choice(idx, size=take, replace=False))
        sel = np.concatenate(keep)
        rng.shuffle(sel)
        return X[sel], y[sel]

    def _finalize(self, X, y, feature_names, source, files, seed) -> Dataset:
        # Split test off first, then carve validation out of the remainder.
        X_tmp, X_test, y_tmp, y_test = train_test_split(
            X, y, test_size=self.test_size,
            random_state=seed, stratify=y,
        )
        val_rel = self.val_size / (1.0 - self.test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_tmp, y_tmp, test_size=val_rel,
            random_state=seed, stratify=y_tmp,
        )

        # Fit scaler on TRAIN only — no leakage into val/test.
        scaler = StandardScaler().fit(X_train)
        X_train = scaler.transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)

        return Dataset(
            X_train=X_train, X_val=X_val, X_test=X_test,
            y_train=y_train, y_val=y_val, y_test=y_test,
            feature_names=feature_names, source=source,
            dataset_name=self.dataset_name, scaler=scaler, files_used=files,
        )

    def _finalize_day(self, X, y, feature_names, source, files, groups, seed) -> Dataset:
        """Leakage-resistant split: whole day-files in ``test_days`` form the test
        set; the remaining days form train+val. Attacks in the test set therefore
        come from days never seen in training."""
        rng = np.random.default_rng(seed)
        toks = tuple(t.lower() for t in self.test_days)
        test_mask = np.array([any(t in str(g).lower() for t in toks) for g in groups])
        if not test_mask.any() or test_mask.all():
            raise ValueError(f"Day-holdout test_days={self.test_days} selected "
                             f"{int(test_mask.sum())}/{len(groups)} rows; choose tokens "
                             "that match some (not all) day-files.")

        def bal(Xs, ys, per):
            b, a = np.where(ys == 0)[0], np.where(ys == 1)[0]
            n = min(per, len(b), len(a))
            if n == 0:  # one class absent: keep all (caller is warned downstream)
                return Xs, ys
            sel = np.concatenate([rng.choice(b, n, replace=False),
                                  rng.choice(a, n, replace=False)])
            rng.shuffle(sel)
            return Xs[sel], ys[sel]

        Xtr, ytr = X[~test_mask], y[~test_mask]
        Xte, yte = X[test_mask], y[test_mask]
        if self.balanced:
            Xtr, ytr = bal(Xtr, ytr, self.balanced_per_class)
            Xte, yte = bal(Xte, yte, max(1, self.balanced_per_class // 3))
        else:
            if len(Xtr) > self.max_samples:
                Xtr, ytr = self._subsample(Xtr, ytr, seed, self.max_samples)
            if len(Xte) > self.max_samples // 2:
                Xte, yte = self._subsample(Xte, yte, seed, self.max_samples // 2)
        if yte.min() == yte.max() or ytr.min() == ytr.max():
            raise ValueError("Day-holdout produced a single-class train or test split.")

        val_rel = self.val_size / (1.0 - self.test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            Xtr, ytr, test_size=val_rel, random_state=seed, stratify=ytr)
        scaler = StandardScaler().fit(X_train)
        return Dataset(
            X_train=scaler.transform(X_train), X_val=scaler.transform(X_val),
            X_test=scaler.transform(Xte), y_train=y_train, y_val=y_val, y_test=yte,
            feature_names=feature_names, source=source, dataset_name=self.dataset_name,
            scaler=scaler, files_used=files, split_mode="day",
            test_days=list(self.test_days),
        )

    def _synthetic(self, n_features: int, name: str):
        """Synthetic, clearly-separable fallback. NOT scientifically valid."""
        rng = np.random.default_rng(self.random_state)
        n = 10000 if self.balanced else 12000
        n_attack = n // 2 if self.balanced else int(n * 0.2)
        X = rng.standard_normal((n, n_features))
        y = np.zeros(n, dtype=int)
        y[:n_attack] = 1
        # Give the attack class a heavier-tailed shift so EVT has a tail to find.
        X[y == 1] = X[y == 1] * 1.5 + rng.standard_t(df=3, size=(n_attack, n_features)) * 0.5 + 2.0
        perm = rng.permutation(n)
        feature_names = [f"feature_{i}" for i in range(n_features)]
        return X[perm], y[perm], feature_names
