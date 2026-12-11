
# evaluation file for phase 2 scope item.


from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold

from student_project.student_project import REPO_ROOT, load_data, preprocess_data

RESULTS_DIR = REPO_ROOT / "results"
FULL_DATA_MIN_ROWS = 395 

METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]


def load_dataset(path=None):
    """Load the dataset and return (X DataFrame, y ndarray). Uses the full dataset, features come from Phase 1.
    """
    if path is None:
        for rel in ("datasets/student-mat.csv", "student-mat.csv"):
            if (REPO_ROOT / rel).exists():
                path = REPO_ROOT / rel
                break
        else:
            raise FileNotFoundError("problem using the full student-mat.csv dataset")
    df = load_data(str(path))
    if "mini" in Path(path).name or len(df) < FULL_DATA_MIN_ROWS:
        raise ValueError(f"{path} has {len(df)} rows; Phase 2 requires the full dataset "
                         f"({FULL_DATA_MIN_ROWS} rows).")
    processed = preprocess_data(df)
    X = processed.drop(columns=["at_risk"])
    y = processed["at_risk"].to_numpy().astype(int)
    return X, y



# Cross-validation
def make_folds(y, n_splits=5, n_repeats=5, seed=0):
    #Fixed list of (train_idx, test_idx).
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y))


def score_predictions(y_true, y_pred, y_score):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score) if y_score is not None else np.nan,
    }


def cross_validate(models: Mapping[str, Callable[[], object]], X, y, folds=None,
                   n_splits=5, n_repeats=5, seed=0, verbose=True, on_fit=None):
    """Fit and score each model on every fold.

    Returns a dataFrame, one row per (model, fold) with all metrics
    plus fit_seconds.
    """
    X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    y = np.asarray(y).astype(int)
    folds = folds if folds is not None else make_folds(y, n_splits, n_repeats, seed)

    rows = []
    for name, factory in models.items():
        start_all = time.perf_counter()
        for f, (tr, te) in enumerate(folds):
            model = factory()
            t0 = time.perf_counter()
            model.fit(X.iloc[tr], y[tr])
            fit_s = time.perf_counter() - t0
            y_pred = np.asarray(model.predict(X.iloc[te])).astype(int)
            y_score = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X.iloc[te])
                y_score = proba[:, list(model.classes_).index(1)]
            rows.append({"model": name, "fold": f, "n_train": len(tr), "n_test": len(te),
                         "fit_seconds": fit_s, **score_predictions(y[te], y_pred, y_score)})
            if on_fit is not None:
                on_fit(name, f, model, tr, te)
        if verbose:
            print(f"  {name:<22s} {len(folds)} folds in {time.perf_counter() - start_all:6.1f}s")
    return pd.DataFrame(rows)



# Reporting
def summarize(results: pd.DataFrame, metrics=METRICS):
    #Mean and std per model, plus a table for the report.
    g = results.groupby("model", sort=False)[list(metrics) + ["fit_seconds"]]
    mean, std = g.mean(), g.std()
    pretty = mean[list(metrics)].round(3).astype(str) + " ± " + std[list(metrics)].round(3).astype(str)
    pretty["fit_seconds"] = mean["fit_seconds"].round(2)
    return pretty


def corrected_resampled_ttest(diffs, n_train, n_test):
    diffs = np.asarray(diffs, dtype=float)
    k = len(diffs)
    var = diffs.var(ddof=1)
    if var == 0:
        return np.nan, 1.0 if diffs.mean() == 0 else 0.0
    t = diffs.mean() / np.sqrt((1.0 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return t, p


def compare(results: pd.DataFrame, baseline: str, challenger: str, metric="f1"):
    """Compares two models on the same folds. Reports the mean difference, how many folds the winning model won by, the
    Wilcoxon signed-rank p-value, and the corrected
    resampled t-test p-value.
    """
    a = results[results.model == baseline].sort_values("fold")
    b = results[results.model == challenger].sort_values("fold")
    if not np.array_equal(a.fold.values, b.fold.values):
        raise ValueError("Models were not evaluated on the same folds.")
    d = b[metric].values - a[metric].values
    try:
        w_p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    except ValueError:
        w_p = np.nan
    t, p = corrected_resampled_ttest(d, a.n_train.mean(), a.n_test.mean())
    return {
        "metric": metric, "baseline": baseline, "challenger": challenger,
        "baseline_mean": a[metric].mean(), "challenger_mean": b[metric].mean(),
        "mean_diff": d.mean(), "folds_won": int((d > 0).sum()),
        "folds_tied": int((d == 0).sum()), "n_folds": len(d),
        "wilcoxon_p": w_p, "corrected_t": t, "corrected_p": p,
    }


def save_results(results: pd.DataFrame, name: str, extra_tables: Mapping[str, pd.DataFrame] = None):
    """Write raw per-fold scores (CSV) and summary tables (Markdown) to results folder"""
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / f"{name}_folds.csv", index=False)
    parts = [f"# {name}\n", "## Cross-validated scores (mean ± std)\n",
             summarize(results).to_markdown(), ""]
    for title, table in (extra_tables or {}).items():
        parts += [f"## {title}\n", table.to_markdown(), ""]
    (RESULTS_DIR / f"{name}_summary.md").write_text("\n".join(parts))
    return RESULTS_DIR / f"{name}_summary.md"