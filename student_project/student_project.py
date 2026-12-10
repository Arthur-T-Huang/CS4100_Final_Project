# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

REPO_ROOT = Path(__file__).resolve().parents[1]

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    # Helpful explicit error rather than returning None
    # Students should implement the loading logic described above.
    if path is not None:
        candidates = [path]
    else:
        candidates = [
            "student-mat-mini.csv",
            os.path.join("datasets", "student-mat-mini.csv"),
            os.path.join("datasets", "student-mat.csv"),
            "student-mat.csv",
        ]

    for rel in candidates:
        for base in (Path.cwd(), REPO_ROOT):
            p = Path(rel) if Path(rel).is_absolute() else base / rel
            if p.exists():
                df = pd.read_csv(p, sep=";")
                if df.shape[1] == 1:  # wrong separator -> one big column
                    df = pd.read_csv(p, sep=",")
                df.columns = [str(c).strip().strip('"') for c in df.columns]
                return df

    raise FileNotFoundError(
        f"Could not find the dataset. Looked for: {candidates} "
        f"(relative to {Path.cwd()} and {REPO_ROOT})."
    )


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    df = load_data()
    return {
        "mean_G3": float(df["G3"].mean()),
        "median_absences": float(df["absences"].median()),
    }

def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    df = load_data()
    return df.corr(numeric_only=True)


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    df = df.copy()

    y = (df["G3"] < 10).astype(int)

    # Drop leakage columns
    leak_cols = [c for c in ["G1", "G2", "G3", "at_risk"] if c in df.columns]
    X = df.drop(columns=leak_cols)

    #Attribute missing values: median for numeric, mode for categorical
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    for c in num_cols:
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].median())
    for c in cat_cols:
        if X[c].isna().any():
            mode = X[c].mode(dropna=True)
            X[c] = X[c].fillna(mode.iloc[0] if len(mode) else "missing")

    # One-hot encode categoricals
    X = pd.get_dummies(X, columns=cat_cols, dtype=float)

    #Min-max scale every feature to [0, 1]
    X = X.astype(float)
    col_min, col_max = X.min(), X.max()
    col_range = (col_max - col_min).replace(0, 1.0)
    X = ((X - col_min) / col_range).clip(0.0, 1.0).fillna(0.0)

    X["at_risk"] = y.values
    return X


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingClassifier
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")
    

    if X_train is None or y_train is None:
        processed = preprocess_data(load_data())
        X_train = processed.drop(columns=["at_risk"])
        y_train = processed["at_risk"]

    if not isinstance(X_train, pd.DataFrame):
        X_train = pd.DataFrame(X_train)
    # Guard against leakage columns being passed in
    X_train = X_train.drop(columns=[c for c in ["G1", "G2", "G3", "at_risk"] if c in X_train.columns])
    y_train = np.asarray(y_train).astype(int)

    # Columns are selected by dtype (not by name) so this works on raw data,
    # preprocessed data, and DataFrames built from numpy arrays (integer column names).
    preprocessor = ColumnTransformer(
        [
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", MinMaxScaler()),
            ]), make_column_selector(dtype_include=np.number)),
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), make_column_selector(dtype_exclude=np.number)),
        ],
        remainder="drop",
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3, subsample=0.8, random_state=42,
        )),
    ])
    model.fit(X_train, y_train)
    return model


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None

    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree"""
        raise NotImplementedError("DecisionTree.fit not implemented (student task)")

    def predict(self, X):
        """Student: implement prediction traversal using self.tree"""
        raise NotImplementedError("DecisionTree.predict not implemented (student task)")


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
        raise NotImplementedError("RandomForest.fit not implemented (student task)")

    def predict(self, X):
        """Student: implement majority-vote across self.trees"""
        raise NotImplementedError("RandomForest.predict not implemented (student task)")
