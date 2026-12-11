"""
Default configuration for Phase 2 additions, so that every trial uses the same folds and the same
baseline. All additions are all compared against the same tuned forest.
"""

from __future__ import annotations

import json

from phase2.evaluation import RESULTS_DIR

CV_SPLITS = 5
CV_REPEATS = 5
CV_SEED = 0
MODEL_SEED = 42

BEST_PARAMS_FILE = RESULTS_DIR / "baseline_best_params.json"
DEFAULT_RF_PARAMS = {"n_estimators": 100, "max_depth": None}


def best_rf_params():
    #Tuned forest settings from run_baseline.py
    if BEST_PARAMS_FILE.exists():
        return json.loads(BEST_PARAMS_FILE.read_text())["random_forest"]
    return dict(DEFAULT_RF_PARAMS)