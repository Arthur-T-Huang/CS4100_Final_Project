"""
Stacking based and built on the Phase 1 models.

Base learners: Phase 1 random forest, Phase 1
gradient boosting pipeline, logistic regression, k-nearest neighbours.
Seconnd level learner: logistic regression on the base model's predicted
probability that a student is at risk.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from phase2.models import base_model_factories


def _positive_proba(model, X):
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


class StackingModel:
    """
    Parameters
    ----------
    base_factories : dict name -> zero-arg factory. Defaults to the four
        models in phase2.models.base_model_factories().
    meta : unfitted classifier for level 1 (default: logistic regression).
    n_inner_splits : folds used to build the out-of-fold training matrix.
    use_logits : feed log-odds instead of raw probabilities to the meta
        learner. Log-odds make a linear meta learner better at combining
        confident predictions; try both and report which works better.
    passthrough : also give the meta learner the original features.
    """

    def __init__(self, base_factories=None, meta=None, n_inner_splits=5,
                 use_logits=True, passthrough=False, random_state=0):
        self.base_factories = base_factories or base_model_factories()
        self.meta = meta
        self.n_inner_splits = n_inner_splits
        self.use_logits = use_logits
        self.passthrough = passthrough
        self.random_state = random_state

    # level-1 features
    def _transform(self, P, X):
        Z = P
        if self.use_logits:
            P = np.clip(P, 1e-4, 1 - 1e-4)
            Z = np.log(P / (1 - P))
        if self.passthrough:
            Z = np.hstack([Z, np.asarray(X, dtype=float)])
        return Z

    #API
    def fit(self, X, y):
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y = np.asarray(y).astype(int)
        names = list(self.base_factories)
        self.base_names_ = names

        #Out of fold base predictions on the training data
        oof = np.zeros((len(y), len(names)))
        inner = StratifiedKFold(self.n_inner_splits, shuffle=True, random_state=self.random_state)
        for tr, va in inner.split(X, y):
            for j, name in enumerate(names):
                m = self.base_factories[name]().fit(X.iloc[tr], y[tr])
                oof[va, j] = _positive_proba(m, X.iloc[va])
        self.oof_proba_ = oof
        self.oof_y_ = y

        #learner on the out of fold predictions
        self.meta_ = self.meta if self.meta is not None else LogisticRegression(max_iter=5000)
        self.meta_.fit(self._transform(oof, X), y)

        #Refit every base model on training data for prediction time
        self.base_models_ = {n: self.base_factories[n]().fit(X, y) for n in names}
        self.classes_ = self.meta_.classes_
        return self

    def base_proba(self, X):
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return np.column_stack([_positive_proba(self.base_models_[n], X) for n in self.base_names_])

    def predict_proba(self, X):
        return self.meta_.predict_proba(self._transform(self.base_proba(X), X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    #report diagnostics
    def meta_weights(self):
        #learner coefficient per base model
        coef = np.ravel(self.meta_.coef_)[: len(self.base_names_)]
        return pd.Series(coef, index=self.base_names_, name="meta_coef")

    def base_diagnostics(self, threshold=0.5):
        #Out of fold quality of each base model and how correlated their errors are.

        from sklearn.metrics import roc_auc_score
        y, P = self.oof_y_, self.oof_proba_
        errors = (P >= threshold).astype(int) != y[:, None]
        quality = pd.DataFrame({
            "oof_accuracy": 1 - errors.mean(axis=0),
            "oof_auc": [roc_auc_score(y, P[:, j]) for j in range(P.shape[1])],
        }, index=self.base_names_)
        err_corr = pd.DataFrame(np.corrcoef(errors.T.astype(float)),
                                index=self.base_names_, columns=self.base_names_)
        return quality, err_corr