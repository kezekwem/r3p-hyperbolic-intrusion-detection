"""
Training entry point (documented in the wiki as
``python src/train_poincare.py --dataset cic-ids2017``).

The full hyperbolic-vs-Euclidean / EVT-vs-percentile experiment lives in
``run_training.py`` at the repo root; this module simply delegates to it so
there is a single source of truth for the pipeline and the saved result schema.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from run_training import main  # noqa: E402

if __name__ == "__main__":
    main()
