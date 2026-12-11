"""
Baseline Run: 

1. Small grid search over the random forest (n_estimators x max_depth),
   using the shared repeated-CV folds.
2. Pick the configuration with the best mean ROC-AUC.
3. Score the tuned forest and the Phase 1 gradient boosting pipeline side
   by side.

"""

from __future__ import annotations

import argparse
import json
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from phase2.config import BEST_PARAMS_FILE, CV_REPEATS, CV_SEED, CV_SPLITS, MODEL_SEED
from phase2.evaluation import (REPO_ROOT, RESULTS_DIR, compare, cross_validate,
                               load_dataset, make_folds, save_results, summarize)
from phase2.models import GBPipelineModel
from student_project.student_project import RandomForest

FIGURES_DIR = REPO_ROOT / "figures"


def rf_name(n, d):
    return f"rf_n{n}_d{'None' if d is None else d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--quick", action="store_true", help="2 configs, 1 repeat")
    args = ap.parse_args()

    X, y = load_dataset(args.data)
    print(f"Data: {X.shape[0]} students, {X.shape[1]} features, {y.mean():.1%} at risk")

    repeats = 1 if args.quick else CV_REPEATS
    folds = make_folds(y, CV_SPLITS, repeats, CV_SEED)
    n_grid = [100] if args.quick else [50, 100, 200]
    d_grid = [None, 6] if args.quick else [None, 4, 6, 8]

    #Grid search over the forest
    print("\nForest grid search:")
    grid = {
        rf_name(n, d): (lambda n=n, d=d: ScratchForest(n_estimators=n, max_depth=d,
                                                       random_state=MODEL_SEED))
        for n, d in product(n_grid, d_grid)
    }
    grid_res = cross_validate(grid, X, y, folds=folds)
    grid_means = grid_res.groupby("model")[["roc_auc", "f1", "recall", "accuracy"]].mean()
    best_name = grid_means["roc_auc"].idxmax()
    n_best, d_best = next((n, d) for n, d in product(n_grid, d_grid) if rf_name(n, d) == best_name)
    best = {"n_estimators": n_best, "max_depth": d_best}
    print(f"\nBest forest by mean ROC-AUC: {best_name}  {best}")
    save_results(grid_res, "baseline_grid",
                 {"Mean scores per configuration": grid_means.sort_values("roc_auc", ascending=False).round(4)})

    #Tuned forest vs Phase 1 defaults vs gradient boosting
    print("\nBaseline models:")
    models = {
        "rf_phase1_default": lambda: ScratchForest(n_estimators=10, max_depth=None,
                                                   random_state=MODEL_SEED),
        "rf_tuned": lambda: ScratchForest(**best, random_state=MODEL_SEED),
        "gradient_boosting": GBPipelineModel,
    }
    res = cross_validate(models, X, y, folds=folds)
    comparisons = pd.DataFrame([
        compare(res, "rf_phase1_default", "rf_tuned", m) for m in ("roc_auc", "f1")
    ] + [
        compare(res, "rf_tuned", "gradient_boosting", m) for m in ("roc_auc", "f1")
    ]).round(4)
    save_results(res, "baseline", {"Paired comparisons (quote corrected_p)": comparisons})

    RESULTS_DIR.mkdir(exist_ok=True)
    BEST_PARAMS_FILE.write_text(json.dumps({
        "random_forest": best,
        "selected_by": "mean ROC-AUC over repeated stratified CV",
        "cv": {"splits": CV_SPLITS, "repeats": repeats, "seed": CV_SEED},
    }, indent=2))

    #Figure: AUC and F1 across the grid
    FIGURES_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    depth_labels = ["None" if d is None else str(d) for d in d_grid]
    for n in n_grid:
        rows = [grid_means.loc[rf_name(n, d)] for d in d_grid]
        for ax, metric in zip(axes, ("roc_auc", "f1")):
            ax.plot(depth_labels, [r[metric] for r in rows], marker="o", label=f"{n} trees")
    for ax, title in zip(axes, ("ROC-AUC", "F1 (at-risk class)")):
        ax.set_title(title)
        ax.set_xlabel("max_depth")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("From-scratch random forest: repeated 5-fold CV on full dataset")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "baseline_rf_grid.png", dpi=150)

    print("\n" + summarize(res).to_string())
    print("\n" + comparisons.to_string(index=False))
    print(f"\nWrote {BEST_PARAMS_FILE} and figures/baseline_rf_grid.png")


if __name__ == "__main__":
    main()