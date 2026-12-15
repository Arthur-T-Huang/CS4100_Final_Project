"""
Bayes net structure learning, using pgmpy.

  * discretize(): turns the raw student data into small categorical variables.
  * hill_climb   - pgmpy.causal_discovery.HillClimbSearch with the "bic-d" or
  "aic-d" score. BIC = log-likelihood - (log N / 2) * #parameters; AIC charges 1 per parameter. The search adds, deletes or
  reverses one edge at a time and keeps a list of recent moves.
  * tan: pgmpy TreeSearch with estimator_type="tan".
  * naive_bayes: at_risk -> every feature.

Parameters use pgmpy's DiscreteBayesianEstimator with the K2 prior. Inference uses
predict_probability.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from pgmpy.causal_discovery import HillClimbSearch              
from pgmpy.estimators import TreeSearch                        
from pgmpy.models import DiscreteBayesianNetwork               
from pgmpy.parameter_estimator import DiscreteBayesianEstimator  
TARGET = "at_risk"



# Data
def discretize(df: pd.DataFrame):
    """Raw student DataFrame, age, absences, and failures are binned; 1-5 scales and yes/no or
    categorical columns keep their original categories.
    """
    out = pd.DataFrame(index=df.index)
    out["age"] = pd.cut(df["age"], [0, 16, 17, 18, 100], labels=["<=16", "17", "18", "19+"])
    out["absences"] = pd.cut(df["absences"], [-1, 0, 4, 10, 1000],
                             labels=["0", "1-4", "5-10", "11+"])
    out["failures"] = df["failures"].clip(upper=2)
    skip = {"age", "absences", "failures", "G1", "G2", "G3"}
    for col in df.columns:
        if col not in skip:
            out[col] = df[col]
    out[TARGET] = (df["G3"] < 10).astype(int)

    cards = {}
    for col in out.columns:
        codes, uniques = pd.factorize(out[col], sort=True)
        if (codes < 0).any():
            raise ValueError(f"missing values in {col}")
        out[col], cards[col] = codes, len(uniques)
    return out, cards

# Model
class PgmpyBayesNetModel:
    """Discrete Bayes net classifier for at_risk.

    D: discretized table.
    structure: hill_climb, tan or naive_bayes
    max_indegree: maximum number of parents per variable.
    penalty: "bic" or "aic"
    """

    def __init__(self, D, cards, structure="hill_climb", max_indegree=3, penalty="bic"):
        self.D, self.cards = D, cards
        self.structure, self.max_indegree, self.penalty = structure, max_indegree, penalty
        self.states = {c: list(range(n)) for c, n in cards.items()}
        self.classes_ = np.array([0, 1])

    def _learn_edges(self, train):
        if self.structure == "hill_climb":
            search = HillClimbSearch(scoring_method=f"{self.penalty}-d", max_indegree=self.max_indegree,
                                     return_type="dag", show_progress=False)
            return list(search.fit(train).causal_graph_.edges())
        if self.structure == "tan":
            dag = TreeSearch(train).estimate(estimator_type="tan", class_node=TARGET,
                                             show_progress=False)
            return list(dag.edges())
        if self.structure == "naive_bayes":
            return [(TARGET, v) for v in train.columns if v != TARGET]
        raise ValueError(f"unknown structure {self.structure!r}")

    def fit(self, X, y=None):
        train = self.D.loc[X.index]
        self.model_ = DiscreteBayesianNetwork(self._learn_edges(train))
        self.model_.add_nodes_from(train.columns)
        self.model_.fit(train, estimator=DiscreteBayesianEstimator(state_names=self.states,
                                                                    prior_type="K2"))
        self.parents_ = {v: tuple(self.model_.get_parents(v)) for v in train.columns}
        self.children_ = list(self.model_.get_children(TARGET))
        return self

    def predict_proba(self, X):
        evidence = self.D.loc[X.index].drop(columns=TARGET)
        proba = self.model_.predict_probability(evidence)
        return proba[[f"{TARGET}_{c}" for c in self.classes_]].to_numpy()

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def _log_cpd(self, v, rows):
        #log P(v=observed | parents=observed) for every row
        cpd = self.model_.get_cpds(v)
        evidence = cpd.variables[1:]
        values = cpd.get_values()
        col = (np.ravel_multi_index([rows[e].to_numpy() for e in evidence],
                                    [self.cards[e] for e in evidence])
               if evidence else np.zeros(len(rows), dtype=int))
        return np.log(values[rows[v].to_numpy(), col])

    def mean_log_likelihood(self, X):
        #Average log P(student) under the full join disribution
        rows = self.D.loc[X.index]
        return float(np.mean(sum(self._log_cpd(v, rows) for v in rows.columns)))

    def edges(self):
        return list(self.model_.edges())

    def markov_blanket(self):
        return set(self.model_.get_markov_blanket(TARGET))