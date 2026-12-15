"""
Runs bayes net model:

On the shared repeated-CV folds, compares:
  * bn_naive_bayes: fixed structure: at_risk -> every feature
  * bn_tan: naive bayes
  * bn_hill_climb_bic: structure learned by hill climbing with BIC
  * bn_hill_climb_aic: same hill climbing, with AIC penalty
  * rf_tuned: Phase 1 random forest

Records each network's held-out log-likelihood, which edges hill climbing learned, and at_risk's Markov blanket, for every fold
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from phase2.bayesnet import TARGET, PgmpyBayesNetModel, discretize
from phase2.config import CV_REPEATS, CV_SEED, CV_SPLITS, MODEL_SEED, best_rf_params
from phase2.evaluation import (REPO_ROOT, RESULTS_DIR, compare, cross_validate,
                               load_dataset, make_folds, save_results)
from student_project.student_project import RandomForest, load_data

FIGURES_DIR = REPO_ROOT / "figures"
HASH_SEED = "0"
BN_MODELS = {"bn_naive_bayes": ("naive_bayes", "bic"), "bn_tan": ("tan", "bic"),
             "bn_hill_climb_bic": ("hill_climb", "bic"), "bn_hill_climb_aic": ("hill_climb", "aic")}


def ensure_fixed_hash_seed():
    """Relaunch this script with constant seed, then exit."""
    if os.environ.get("PYTHONHASHSEED") == HASH_SEED:
        return
    env = {**os.environ, "PYTHONHASHSEED": HASH_SEED}
    cmd = [sys.executable, "-m", "phase2.run_bayesnet", *sys.argv[1:]]
    sys.exit(subprocess.run(cmd, env=env).returncode)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--quick", action="store_true", help="1 repeat")
    return ap.parse_args()


def load_both(path=None):
    #One hot encodes X, y and the discretized table
    X, y = load_dataset(path)
    D, cards = discretize(load_data(str(path or REPO_ROOT / "datasets" / "student-mat.csv")))
    if not D.index.equals(X.index) or not (D[TARGET].to_numpy() == y).all():
        raise ValueError("discretized table does not line up with the harness data")
    return X, y, D, cards


def build_models(D, cards, rf_params):
    models = {name: (lambda s=s, p=p: PgmpyBayesNetModel(D, cards, structure=s, penalty=p))
              for name, (s, p) in BN_MODELS.items()}
    models["rf_tuned"] = lambda: RandomForest(**rf_params, random_state=MODEL_SEED)
    return models


class FoldRecorder:
    #log likelihood, learned edges, markov blankets

    def __init__(self, X):
        self.X = X
        self.loglik, self.edges, self.blankets = [], Counter(), Counter()
        self.n_folds = 0

    def __call__(self, name, fold, model, tr, te):
        if name not in BN_MODELS:
            return
        self.loglik.append({"model": name, "fold": fold,
                            "test_loglik": model.mean_log_likelihood(self.X.iloc[te])})
        if name == "bn_hill_climb_bic":
            self.n_folds += 1
            self.edges.update(frozenset(e) for e in model.edges())   # direction ignored
            self.blankets.update(model.markov_blanket())


def comparison_table(results):
    pairs = [("bn_naive_bayes", "bn_hill_climb_bic"), ("bn_tan", "bn_hill_climb_bic"),
             ("bn_hill_climb_bic", "bn_hill_climb_aic"), ("rf_tuned", "bn_hill_climb_bic"),
             ("rf_tuned", "bn_tan")]
    rows = [compare(results, a, b, m) for a, b in pairs for m in ("roc_auc", "f1")]
    cols = ["metric", "baseline", "challenger", "baseline_mean", "challenger_mean",
            "mean_diff", "folds_won", "n_folds", "corrected_p"]
    return pd.DataFrame(rows)[cols].round(4)


def stability_tables(rec):
    """How often each edge and each markov blanket member appeared across folds"""
    edges = pd.Series({" - ".join(sorted(e)): c / rec.n_folds for e, c in rec.edges.items()},
                      name="fraction_of_folds").sort_values(ascending=False).head(30).round(2)
    blanket = pd.Series({v: c / rec.n_folds for v, c in rec.blankets.items()},
                        name="fraction_of_folds").sort_values(ascending=False).round(2)
    return edges.to_frame(), blanket.to_frame()


def loglik_tables(rec, results):
    #Held-out log-likelihood per network, and coresponding tests of hill climbing comapred to others
    sizes = results[["model", "fold", "n_train", "n_test"]]
    ll = pd.DataFrame(rec.loglik).merge(sizes, on=["model", "fold"])
    means = ll.groupby("model")["test_loglik"].agg(["mean", "std"]).sort_values("mean", ascending=False)
    rows = [compare(ll, base, "bn_hill_climb_bic", "test_loglik")
            for base in ("bn_naive_bayes", "bn_tan", "bn_hill_climb_aic")]
    cols = ["baseline", "challenger", "baseline_mean", "challenger_mean", "mean_diff",
            "folds_won", "n_folds", "corrected_p"]
    return means.round(3), pd.DataFrame(rows)[cols].round(4)


def _layout(g):
    """Each connected group of variables laid out on their own, side by side"""
    und = g.to_undirected()
    groups = sorted((c for c in nx.connected_components(und) if len(c) > 1), key=len, reverse=True)
    isolated = sorted(v for v in g.nodes if und.degree(v) == 0)
    pos, x0 = {}, 0.0
    for comp in groups:
        width = max(1.0, len(comp) ** 0.5)
        pos.update(nx.kamada_kawai_layout(und.subgraph(comp), scale=width / 2,
                                          center=(x0 + width / 2, 0.0)))
        x0 += width + 0.6
    bottom = min(y for _, y in pos.values()) - 0.9
    for i, v in enumerate(isolated):
        pos[v] = ((x0 - 0.6) * (i + 0.5) / len(isolated), bottom)
    return pos, isolated


def draw_network(model, path):
    #Plot the network learned on all students
    g = nx.DiGraph(model.edges())
    g.add_nodes_from(model.parents_)
    blanket = model.markov_blanket()
    colors = ["tab:red" if v == TARGET else "tab:orange" if v in blanket else "lightsteelblue"
              for v in g.nodes]
    pos, isolated = _layout(g)
    fig, ax = plt.subplots(figsize=(14, 8))
    nx.draw_networkx(g, pos, ax=ax, node_color=colors, node_size=900, font_size=8,
                     arrowsize=14, edge_color="gray")
    if isolated:
        y = pos[isolated[0]][1]
        ax.text(min(x for x, _ in pos.values()), y + 0.35, "no edges (independent of the rest):",
                fontsize=9, style="italic")
    ax.set_title("Bayes net learned by hill climbing\n"
                 "red = at_risk, orange = markov blanket")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def save_final_structure(D, cards, X):
    #Learn on all rows, then saves edge list and figure.
    final = PgmpyBayesNetModel(D, cards, structure="hill_climb").fit(X)
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "bayesnet_pgmpy_structure.json").write_text(json.dumps({
        "edges": sorted(final.edges()), "markov_blanket_of_at_risk": sorted(final.markov_blanket()),
        "parents_of_at_risk": list(final.parents_[TARGET]), "children_of_at_risk": final.children_,
    }, indent=2))
    draw_network(final, FIGURES_DIR / "bayesnet_pgmpy_structure.png")
    return final


def main():
    ensure_fixed_hash_seed()
    args = parse_args()
    X, y, D, cards = load_both(args.data)
    folds = make_folds(y, CV_SPLITS, 1 if args.quick else CV_REPEATS, CV_SEED)
    print(f"{len(D)} students, {D.shape[1]} discrete variables, {len(folds)} folds")

    recorder = FoldRecorder(X)
    results = cross_validate(build_models(D, cards, best_rf_params()), X, y, folds=folds,
                             on_fit=recorder)
    edges, blanket = stability_tables(recorder)
    loglik, loglik_comp = loglik_tables(recorder, results)
    final = save_final_structure(D, cards, X)
    save_results(results, "bayesnet_pgmpy", {
        "Paired comparisons": comparison_table(results),
        "Held out log likelihood per student": loglik,
        "Log likelihood: hill climbing (BIC) comapred to other networks": loglik_comp,
        "Markov blanket of at_risk": blanket,
        "Edges learned by hill climbing and BIC": edges,
    })
    print("\n" + results.groupby("model")[["roc_auc", "f1", "recall", "accuracy"]].mean().round(3).to_string())
    print("\n" + loglik.to_string())
    print("\n" + loglik_comp.to_string(index=False))
    print(f"\nMarkov blanket of at_risk (all data): {sorted(final.markov_blanket())}")


if __name__ == "__main__":
    main()