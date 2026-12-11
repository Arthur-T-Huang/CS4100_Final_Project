"""
Model adapters for Phase 2.

Every model in this file exposes the same interface (fit/predict/predict_proba/
classes), so the evaluation file and the stacking file can handle the
random forest, and additional  models the same way.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from student_project.student_project import RandomForest, _gini, train_gb_pipeline

# Feature importances for the Phase 1 random forest

def forest_feature_importances(forest, X_train, y_train):
    """Mean decrease in Gini impurity for a fitted random forest. Each tree's own sample is routed back
    through it, and every split's impurity decrease is attributed to its feature.
    """
    X = np.asarray(X_train, dtype=float)
    y = np.asarray(y_train)
    total = np.zeros(X.shape[1])
    for tree, idx in zip(forest.trees, forest.bootstrap_indices):
        y_enc = np.searchsorted(tree.classes_, y[idx])
        imp = np.zeros(X.shape[1])
        _accumulate_gini_decrease(tree.tree, X[idx], y_enc, tree._weights, imp)
        if imp.sum() > 0:
            total += imp / imp.sum()
    return total / total.sum() if total.sum() > 0 else total

def _accumulate_gini_decrease(node, X, y_enc, w, imp):
    """Add each split's weighted impurity decrease to corresponding feature"""
    if node["leaf"] or len(y_enc) == 0:
        return
    k = len(w)
    parent = np.bincount(y_enc, minlength=k) * w
    mask = X[:, node["feature"]] <= node["threshold"]
    left = np.bincount(y_enc[mask], minlength=k) * w
    right = parent - left
    imp[node["feature"]] += (parent.sum() * _gini(parent)
                             - left.sum() * _gini(left)
                             - right.sum() * _gini(right))
    _accumulate_gini_decrease(node["left"], X[mask], y_enc[mask], w, imp)
    _accumulate_gini_decrease(node["right"], X[~mask], y_enc[~mask], w, imp)



# Phase 1 gradient boosting pipeline
class GBPipelineModel:
    """Wraps train_gb_pipeline from Phase 1 so it can be re-fit per fold."""

    def fit(self, X, y):
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.model_ = train_gb_pipeline(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return self.model_.predict(X)

    def predict_proba(self, X):
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return self.model_.predict_proba(X)



# Models for stacking diversity: each are scale-sensitive and gets a MinMaxScaler fit on the training fold only.

def make_logreg(C=1.0):
    return make_pipeline(MinMaxScaler(), LogisticRegression(C=C, max_iter=5000))


def make_knn(k=15):
    return make_pipeline(MinMaxScaler(), KNeighborsClassifier(n_neighbors=k, weights="distance"))


def base_model_factories(seed=42, rf_params=None):
    """Fresh-model factories for the four stacking base learners.

    rf_params: forest settings, normally phase2.config.best_rf_params().
    """
    rf_params = rf_params or {"n_estimators": 100, "max_depth": None}
    return {
        "random_forest": lambda: RandomForest(**rf_params, random_state=seed),
        "gradient_boosting": GBPipelineModel,
        "logistic_regression": make_logreg,
        "knn": make_knn,
    }