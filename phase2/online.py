"""
Online learning

The dataset has no time order, so the online setting is simulated: a model
is trained on a "base" set of students, then the remaining students arrive in
batches. For each batch the model first predicts the labels, then
the true labels are revealed and the model may update.

Two kinds of stream:
- random: students arrive in a random order (no drift).
- drift: the base set and most of the stream are GP school students;
the last batches are MS school students, who are older

Strategies:
- static: Phase 1 forest trained on the base set and is never updated
- retrain_all: retrain the forest on everything seen after each batch.
- sliding_window: retrain on only the most recent window of students.
- weighted_majority: each tree of the base forest is an
expert where if it errs on a revealed label its
weight is multiplied by beta.
- dynamic_wm: weighted majority that also adds a few new trees
trained on recent students after each batch, so it
can learn patterns the original trees never saw
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from phase2.config import MODEL_SEED
from student_project.student_project import RandomForest

BASE_FRACTION = 0.3
BATCH_SIZE = 15



# Streams
@dataclass
class Stream:
    X_base: pd.DataFrame
    y_base: np.ndarray
    batches: list = field(default_factory=list)   
    drift_batch: int | None = None               


def _batched(X, y, order):
    return [(X.iloc[order[i:i + BATCH_SIZE]], y[order[i:i + BATCH_SIZE]])
            for i in range(0, len(order), BATCH_SIZE)]


def random_stream(X, y, seed):
    """Random arrival order for the stream"""
    order = np.random.default_rng(seed).permutation(len(y))
    n_base = int(BASE_FRACTION * len(y))
    base = order[:n_base]
    return Stream(X.iloc[base], y[base], _batched(X, y, order[n_base:]))


def school_drift_stream(X, y, seed):
    rng = np.random.default_rng(seed)
    is_ms = X["school_MS"].to_numpy() == 1
    gp, ms = rng.permutation(np.flatnonzero(~is_ms)), rng.permutation(np.flatnonzero(is_ms))
    n_base = int(BASE_FRACTION * len(y))
    base, gp_stream = gp[:n_base], gp[n_base:]
    # GP and MS are batched separately, so MS students start on a fresh batch
    gp_batches = _batched(X, y, gp_stream)
    return Stream(X.iloc[base], y[base], gp_batches + _batched(X, y, ms),
                  drift_batch=len(gp_batches))



# Strategies  
def tree_votes(trees, X):
    """trees predict risk."""
    X = np.asarray(X, dtype=float)
    return np.vstack([tree.predict(X) == 1 for tree in trees]).astype(float)


def _forest(rf_params, X, y, n_estimators=None, seed=MODEL_SEED):
    params = dict(rf_params)
    if n_estimators is not None:
        params["n_estimators"] = n_estimators
    return RandomForest(**params, random_state=seed).fit(X, y)


class StaticForest:
    #Static forest trained on the base set

    def __init__(self, rf_params):
        self.rf_params = rf_params

    def start(self, X, y):
        self.trees = _forest(self.rf_params, X, y).trees

    def score(self, X):
        return tree_votes(self.trees, X).mean(axis=0)

    def update(self, X, y):
        pass


class RetrainForest(StaticForest):
    #Retrain the forest on everything seen so far after each batch

    def __init__(self, rf_params, window=None):
        super().__init__(rf_params)
        self.window = window

    def start(self, X, y):
        self.X_seen, self.y_seen = X, np.asarray(y)
        super().start(*self._training_data())

    def _training_data(self):
        if self.window is None:
            return self.X_seen, self.y_seen
        return self.X_seen.iloc[-self.window:], self.y_seen[-self.window:]

    def update(self, X, y):
        self.X_seen = pd.concat([self.X_seen, X])
        self.y_seen = np.concatenate([self.y_seen, y])
        self.trees = _forest(self.rf_params, *self._training_data()).trees


class WeightedMajority(StaticForest):
    #Weighted majority, with the base forest's trees as experts.

    def __init__(self, rf_params, beta=0.9):
        super().__init__(rf_params)
        self.beta = beta

    def start(self, X, y):
        super().start(X, y)
        self.weights = np.ones(len(self.trees))

    def score(self, X):
        return self.weights @ tree_votes(self.trees, X) / self.weights.sum()

    def update(self, X, y):
        wrong = tree_votes(self.trees, X) != np.asarray(y)[None, :]
        # beta once per mistake in the batch (same result as updating one example at a time)
        self.weights = self.weights * self.beta ** wrong.sum(axis=1)
        self.weights = np.maximum(self.weights / self.weights.max(), 1e-12)


class DynamicWeightedMajority(WeightedMajority):
    #Weighted majority that adds new experts trained on recent students.

    def __init__(self, rf_params, beta=0.9, new_trees=10, recent=100, max_experts=200):
        super().__init__(rf_params, beta)
        self.new_trees, self.recent, self.max_experts = new_trees, recent, max_experts

    def start(self, X, y):
        super().start(X, y)
        self.X_recent, self.y_recent = X.iloc[-self.recent:], np.asarray(y)[-self.recent:]
        self.n_added = 0

    def update(self, X, y):
        super().update(X, y)
        self.X_recent = pd.concat([self.X_recent, X]).iloc[-self.recent:]
        self.y_recent = np.concatenate([self.y_recent, y])[-self.recent:]
        self.n_added += 1
        new = _forest(self.rf_params, self.X_recent, self.y_recent,
                      n_estimators=self.new_trees, seed=MODEL_SEED + self.n_added).trees
        self.trees = list(self.trees) + list(new)
        self.weights = np.concatenate([self.weights, np.full(len(new), np.median(self.weights))])
        if len(self.trees) > self.max_experts:   # drop the least trusted experts
            keep = np.sort(np.argsort(self.weights)[-self.max_experts:])
            self.trees = [self.trees[i] for i in keep]
            self.weights = self.weights[keep]



# Prequential (test then train) run

def run_stream(strategy, stream):
    # Run a strategy on a stream, returning a DataFrame of prequential scores. 
    strategy.start(stream.X_base, stream.y_base)
    rows = []
    for b, (Xb, yb) in enumerate(stream.batches):
        scores = strategy.score(Xb)
        rows.append(pd.DataFrame({"batch": b, "y": yb, "score": scores}))
        strategy.update(Xb, yb)
    return pd.concat(rows, ignore_index=True)