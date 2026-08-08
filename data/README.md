# Datasets

Both benchmarks are public; download them here, then verify byte-exact
integrity against the pinned manifest before running anything:

1. **CIC-IDS2017** (Canadian Institute for Cybersecurity), MachineLearningCVE
   CSVs: https://www.unb.ca/cic/datasets/ids-2017.html
   Place the eight `*.pcap_ISCX.csv` files directly in `data/`.
2. **UNSW-NB15**: https://research.unsw.edu.au/projects/unsw-nb15-dataset
   Place `UNSW_NB15_training-set.csv` in `data/unsw-nb15/`.

Then:

    python scripts/verify_dataset.py

All reported numbers come from files matching `data/DATASET_SHA256.txt`
exactly; the pipeline refuses to report results from divergent mirrors,
truncated downloads, or edited files.
