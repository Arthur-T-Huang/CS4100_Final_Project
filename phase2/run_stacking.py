
#Run stacking script, sees if stacking beat the Phase 1 models


from __future__ import annotations

import argparse

import pandas as pd
from sklearn.linear_model import LogisticRegression

from phase2.config import CV_REPEATS, CV_SEED, CV_SPLITS, MODEL_SEED, best_rf_params
from phase2.evaluation import (cross_validate, compare, load_dataset, make_folds,
                               save_results, summarize)
from phase2.models import base_model_factories
from phase2.stacking import StackingModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="path to the full student-mat.csv")
    ap.add_argument("--folds", type=int, default=CV_SPLITS)
    ap.add_argument("--repeats", type=int, default=CV_REPEATS)
    ap.add_argument("--seed", type=int, default=CV_SEED)
    args = ap.parse_args()

    X, y = load_dataset(args.data)
    print(f"Data: {X.shape[0]} students, {X.shape[1]} features, {y.mean():.1%} at risk")
    folds = make_folds(y, args.folds, args.repeats, args.seed)

    rf_params = best_rf_params()
    print(f"Forest settings: {rf_params}")
    bases = base_model_factories(seed=MODEL_SEED, rf_params=rf_params)
    models = dict(bases)

    models["stacking"] = lambda: StackingModel(
        bases, meta=LogisticRegression(class_weight="balanced", max_iter=5000), random_state=args.seed)
    models["stacking_unweighted"] = lambda: StackingModel(bases, random_state=args.seed)

    meta_coefs = []

    def collect(name, fold, model, tr, te):
        if name == "stacking":
            meta_coefs.append(model.meta_weights())

    results = cross_validate(models, X, y, folds=folds, on_fit=collect)

    # Stacking vs each base model
    comparisons = pd.DataFrame([
        compare(results, base, "stacking", metric)
        for base in bases for metric in ("f1", "roc_auc", "accuracy")
    ]).round(4)

    coef_table = pd.DataFrame(meta_coefs).agg(["mean", "std"]).T.round(3)

    # One stack on all data
    final = models["stacking"]().fit(X, y)
    quality, err_corr = final.base_diagnostics()

    path = save_results(results, "stacking", {
        "Stacking vs. each base model (paired; quote corrected_p)": comparisons,
        "Meta-learner weights across CV folds": coef_table,
        "Base-model out-of-fold quality": quality.round(3),
        "Base-model error correlation (lower = more room for stacking to help)": err_corr.round(3),
    })

    print("\n" + summarize(results).to_string())
    print("\n" + comparisons[comparisons.metric == "f1"].to_string(index=False))
    print("\nMeta weights:\n" + coef_table.to_string())
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()