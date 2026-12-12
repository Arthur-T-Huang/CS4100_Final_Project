"""
Feature selection.
After one-hot encoding, the dataset has 56 features for 395 students.
Thismodule ranks features using the training fold, keeps the top k features, and
trains the phase 1 model based on those k features.
Ranking methods:
- rf_importance: mean decrease in Gini impurity inside the random forest
- mutual_info
- permutation: how much the forest's ROC-AUC drops when a feature's values are shuffled
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from phase2.config import MODEL_SEED, best_rf_params
from phase2.models import forest_feature_importances
from student_project.student_project import RandomForest



# Ranking methods
def rank_rf_importance(X: pd.DataFrame, y, seed=MODEL_SEED):
    rf = RandomForest(**best_rf_params(), random_state=seed).fit(X, y)
    scores = forest_feature_importances(rf, X, y)
    return list(pd.Series(scores, index=X.columns).sort_values(ascending=False).index)


def rank_mutual_info(X: pd.DataFrame, y, seed=MODEL_SEED):
    discrete = (X.nunique() <= 10).to_numpy()
    with warnings.catch_warnings():
        # sklearn warning
        warnings.simplefilter("ignore", UserWarning)
        scores = mutual_info_classif(X.to_numpy(), y, discrete_features=discrete, random_state=seed)
    return list(pd.Series(scores, index=X.columns).sort_values(ascending=False).index)


def rank_permutation(X: pd.DataFrame, y, seed=MODEL_SEED, n_repeats=5, holdout=0.25):
    """Permutation importance, from scratch. Fit the forest on 75% of the training fold, then for each feature shuffle
    its column in the other 25% and measure the change in ROC-AUC.
    """
    y = np.asarray(y)
    X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=holdout, stratify=y,
                                                  random_state=seed)
    rf = RandomForest(**best_rf_params(), random_state=seed).fit(X_fit, y_fit)
    pos = list(rf.classes_).index(1)
    base_auc = roc_auc_score(y_val, rf.predict_proba(X_val)[:, pos])

    rng = np.random.default_rng(seed)
    X_val = X_val.to_numpy().copy()
    drops = np.zeros(X_val.shape[1])
    for j in range(X_val.shape[1]):
        original = X_val[:, j].copy()
        for _ in range(n_repeats):
            X_val[:, j] = rng.permutation(original)
            drops[j] += base_auc - roc_auc_score(y_val, rf.predict_proba(X_val)[:, pos])
        X_val[:, j] = original
    return list(pd.Series(drops / n_repeats, index=X.columns).sort_values(ascending=False).index)


RANKERS = {
    "rf_importance": rank_rf_importance,
    "mutual_info": rank_mutual_info,
    "permutation": rank_permutation,
}
_RANK_CACHE: dict = {}


def feature_ranking(method: str, X: pd.DataFrame, y, seed=MODEL_SEED):
    key = (method, seed, X.shape, X.index.to_numpy().tobytes())
    if key not in _RANK_CACHE:
        _RANK_CACHE[key] = RANKERS[method](X, np.asarray(y).astype(int), seed)
    return _RANK_CACHE[key]


# Model wrapper used by the evaluation file
class SelectedFeaturesModel:
    """Rank features on the training data, keep the top k, fit a base model on them.r
    base_factory: zero-arg factory for the model to train
    method: one option from RANKERS.
    k: number of features to keep.
    """

    def __init__(self, base_factory, method="rf_importance", k=15, seed=MODEL_SEED):
        if method not in RANKERS:
            raise ValueError(f"method must be one of {list(RANKERS)}")
        self.base_factory = base_factory
        self.method = method
        self.k = k
        self.seed = seed

    def fit(self, X, y):
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.features_ = feature_ranking(self.method, X, y, self.seed)[: self.k]
        self.model_ = self.base_factory().fit(X[self.features_], y)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X[self.features_])

    def predict_proba(self, X):
        return self.model_.predict_proba(X[self.features_])