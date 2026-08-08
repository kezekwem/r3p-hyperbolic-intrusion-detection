# Hyperbolic Embeddings + Extreme Value Theory for Network Intrusion Detection
## Verification artifact

This repository accompanies the paper "Where Hyperbolic Geometry Helps
Intrusion Detection: A Controlled Study of Extreme-Value Anomaly Detection on
CIC-IDS2017" (K. Ezekwem and V. Solanki, NYU School of Professional Studies;
under review). It contains everything needed to verify the reported results:
the complete pipeline, fixed seeds, tests, the committed multi-seed
aggregates, per-run provenance logs, and SHA-256 dataset pinning.

## Contents

- `src/` - data loaders (real-data guard), hyperbolic (Poincare-ball) and
  Euclidean models, GPD/POT and percentile detectors, delta-hyperbolicity
  estimator, training/evaluation code
- `run_experiments.py` - the multi-seed protocol of record (10 seeds,
  balanced and natural-imbalance regimes, paired t + exact permutation tests)
- `run_verification_suite.py` - GPD goodness-of-fit diagnostics, per-class
  recall at the calibrated operating point, stringent-target calibration
- `make_figures.py`, `make_verification_figures.py` - every figure, color and
  grayscale, regenerated from the committed aggregates
- `results/` - the committed aggregates the paper reports
  (`multiseed_*.json`, `verification_*.json`) and per-run provenance logs
- `data/DATASET_SHA256.txt` + `scripts/verify_dataset.py` - byte-exact
  dataset pinning (see `data/README.md` for downloads)
- `tests/` - pytest suite; `app.py` - results dashboard

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# download datasets per data/README.md, then:
python scripts/verify_dataset.py
pytest -q
python run_experiments.py --seeds 10
python run_experiments.py --seeds 10 --imbalanced
python run_verification_suite.py --seeds 10
python make_figures.py && python make_verification_figures.py
```

Every run writes a provenance log (source files, row/feature counts, seeds,
output path) under `results/run_logs/`, and refuses to save results unless
the data source is real and hash-verified.

## Scope and license

This artifact is published for peer-review verification and scholarly
reproduction of the paper's results. All rights reserved by the authors.
Contact: Kenechukwu Ezekwem, Ph.D. (kce232@nyu.edu).
