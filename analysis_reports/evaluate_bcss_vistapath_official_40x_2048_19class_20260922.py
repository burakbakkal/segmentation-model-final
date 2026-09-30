#!/usr/bin/env python3
import sys
from pathlib import Path


ROOT = Path("/tmp/bcss_vistapath_current_official_40x_2048_overlap256_19class_spaces_nobbox_20260922")
sys.path.insert(0, str(ROOT))

import evaluate_bcss_vistapath_official_19class_20260922 as evaluation


evaluation.ROOT = ROOT
evaluation.PRED_DIR = ROOT / "official_40x"
evaluation.GT_DIR = Path("/tmp/datasets/BCSS/raw/bcss_0p25mpp/masks")


if __name__ == "__main__":
    evaluation.main()
