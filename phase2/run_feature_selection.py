"""
Runs feature selection to see if training on the top-k features beats training using all features?
(Scope item: feature selection, 1 point)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from phase2.config import CV_REPEATS, CV_SEED, CV_SPLITS, MODEL_SEED, best_rf_params
from phase2.evaluation import (REPO_ROOT, RESULTS_DIR, compare, cross_validate,
                               load_dataset, make_folds, save_results)
from phase2.feature_selection import RANKERS, SelectedFeaturesModel, feature_ranking
from phase2.models import GBPipelineModel
from student_project.student_project import RandomForest

FIGURES_DIR = REPO_ROOT / "figures"
FREQ_K = 15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--quick", action="store_true", help="1 repeat, 2 methods, 2 values of k")
    ap.add_argument("--methods", nargs="+", default=list(RANKERS), choices=list(RANKERS))
    ap.add_argument("--ks", nargs="+", type=int, default=[5, 10, 15, 20, 30])
    args = ap.parse_args()

    methods = ["rf_importance", "mutual_info"] if args.quick else args.methods
    ks = [5, 15] if args.quick else args.ks
    repeats = 1 if args.quick else CV_REPEATS

    X, y = load_dataset(args.data)
    n_all = X.shape[1]
    ks = [k for k in ks if k < n_all]
    folds = make_folds(y, CV_SPLITS, repeats, CV_SEED)
    rf_params = best_rf_params()
    print(f"Data: {X.shape[0]} students, {n_all} features | forest: {rf_params}")
    print(f"Methods: {methods} | k: {ks} | {len(folds)} folds")

    families = {
        "rf": lambda: RandomForest(**rf_params, random_state=MODEL_SEED),
        "gb": GBPipelineModel,
    }

    models = {f"{fam}_all": factory for fam, factory in families.items()}
    for method in methods:
        for k in ks:
            for fam, factory in families.items():
                models[f"{fam}_{method}_k{k}"] = (
                    lambda f=factory, m=method, k=k: SelectedFeaturesModel(f, m, k))

    # Record each fold's full ranking per method
    rankings = {}

    def collect(name, fold, model, tr, te):
        if isinstance(model, SelectedFeaturesModel):
            rankings[(model.method, fold)] = feature_ranking(model.method, X.iloc[tr], y[tr])

    results = cross_validate(models, X, y, folds=folds, on_fit=collect)

    #Tables
    means = results.groupby("model")[["roc_auc", "f1", "recall", "accuracy"]].mean()
    rows = []
    for fam in families:
        for method in methods:
            for k in ks:
                name = f"{fam}_{method}_k{k}"
                for metric in ("roc_auc", "f1"):
                    c = compare(results, f"{fam}_all", name, metric)
                    rows.append({"model": fam, "method": method, "k": k, "metric": metric,
                                 "all_features": c["baseline_mean"], "selected": c["challenger_mean"],
                                 "diff": c["mean_diff"], "folds_won": c["folds_won"],
                                 "corrected_p": c["corrected_p"]})
    comp = pd.DataFrame(rows).round(4)

    # Best outcome per model family (measured by mean ROC-AUC)
    best = {}
    for fam in families:
        sub = comp[(comp.model == fam) & (comp.metric == "roc_auc")]
        top = sub.loc[sub.selected.idxmax()]
        best[fam] = {"method": top.method, "k": int(top.k), "roc_auc": float(top.selected),
                     "all_features_roc_auc": float(top.all_features)}
    best_table = pd.concat([
        comp[(comp.model == fam) & (comp.method == b["method"]) & (comp.k == b["k"])]
        for fam, b in best.items()
    ])

    #Frequency of top-FREQ_K for each feature across folds
    freq_cols = {}
    for method in methods:
        counter = Counter()
        for fold in range(len(folds)):
            counter.update(rankings[(method, fold)][:FREQ_K])
        freq_cols[method] = pd.Series(counter) / len(folds)
    freq = pd.DataFrame(freq_cols).fillna(0.0)
    freq["mean"] = freq.mean(axis=1)
    freq = freq.sort_values("mean", ascending=False).head(20).round(2)

    #Final list of features
    best_rf = best["rf"]
    final_features = feature_ranking(best_rf["method"], X, y)[: best_rf["k"]]
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "feature_selection_best.json").write_text(json.dumps({
        "best_per_model": best,
        "features_for_later_experiments": final_features,
    }, indent=2))

    save_results(results, "feature_selection", {
        "Best method and k per model (measured by mean ROC-AUC)": best_table,
        "Every (method, k) compared to all features": comp,
        f"How often each feature was in the top {FREQ_K} across folds": freq,
    })

    #Figures
    FIGURES_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    titles = {"rf": "Random forest (Phase 1, tuned)", "gb": "Gradient boosting (Phase 1)"}
    for r, fam in enumerate(families):
        for c, (metric, label) in enumerate((("roc_auc", "ROC-AUC"), ("f1", "F1 (at-risk)"))):
            ax = axes[r, c]
            for method in methods:
                vals = [means.loc[f"{fam}_{method}_k{k}", metric] for k in ks]
                ax.plot(ks, vals, marker="o", label=method)
            ax.axhline(means.loc[f"{fam}_all", metric], color="gray", linestyle="--",
                       label=f"all {n_all} features")
            ax.set_title(f"{titles[fam]}: {label}")
            ax.grid(alpha=0.3)
            if r == 1:
                ax.set_xlabel("k (features kept)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Feature selection inside each training fold (repeated 5-fold CV)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_selection_curves.png", dpi=150)

    print("\nBest per model:\n" + best_table.to_string(index=False))
    print(f"\nTop features (fraction of folds in top {FREQ_K}):\n" + freq.head(10).to_string())
    print("\nWrote results/feature_selection_summary.md, results/feature_selection_best.json, "
          "figures/feature_selection_curves.png")


if __name__ == "__main__":
    main()