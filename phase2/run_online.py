"""
Runs online learning:

Every strategy online learning is run on 10 random order streams and 10
drift streams Each streamed student is predicted before their label is revealed.
"""

from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

from phase2 import online
from phase2.config import best_rf_params
from phase2.evaluation import REPO_ROOT, RESULTS_DIR, load_dataset

FIGURES_DIR = REPO_ROOT / "figures"
SCENARIOS = {"random": online.random_stream, "drift": online.school_drift_stream}
BETA = 0.9
BETA_SWEEP = [0.5, 0.7, 0.9, 0.97]
WINDOW = 150


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--quick", action="store_true", help="2 streams per scenario, no beta sweep")
    ap.add_argument("--streams", type=int, default=10, help="streams per scenario")
    ap.add_argument("--jobs", type=int, default=-1, help="parallel workers (-1 = all cores)")
    return ap.parse_args()


def make_strategies(rf_params, beta_sweep):
    strategies = {
        "static": lambda: online.StaticForest(rf_params),
        "retrain_all": lambda: online.RetrainForest(rf_params),
        "sliding_window": lambda: online.RetrainForest(rf_params, window=WINDOW),
        "weighted_majority": lambda: online.WeightedMajority(rf_params, beta=BETA),
        "dynamic_wm": lambda: online.DynamicWeightedMajority(rf_params, beta=BETA),
    }
    for b in beta_sweep:
        if b != BETA:
            strategies[f"wm_beta{b}"] = lambda b=b: online.WeightedMajority(rf_params, beta=b)
    return strategies


def stream_metrics(out, drift_batch):
    # Compute metrics for a stream run
    pred = (out.score >= 0.5).astype(int)
    m = {"accuracy": accuracy_score(out.y, pred), "f1": f1_score(out.y, pred, zero_division=0),
         "recall": recall_score(out.y, pred, zero_division=0), "roc_auc": roc_auc_score(out.y, out.score)}
    if drift_batch is not None:
        post = out.batch >= drift_batch
        m["post_drift_accuracy"] = accuracy_score(out.y[post], pred[post])
        m["post_drift_auc"] = roc_auc_score(out.y[post], out.score[post])
    return m


def run_one(scenario, seed, X, y, rf_params, beta_sweep):
    # Run one stream for a scenario and seed
    stream = SCENARIOS[scenario](X, y, seed)
    rows, curves = [], {}
    for name, factory in make_strategies(rf_params, beta_sweep).items():
        out = online.run_stream(factory(), stream)
        rows.append({"scenario": scenario, "stream": seed, "strategy": name,
                     **stream_metrics(out, stream.drift_batch)})
        errors = ((out.score >= 0.5).astype(int) != out.y).to_numpy()
        curves[(scenario, seed, name)] = np.cumsum(errors) / np.arange(1, len(errors) + 1)
    return rows, curves, stream.drift_batch


def paired_vs_static(runs, metrics):
    # Compare each strategy to static, paired over the same streams
    out = []
    for (scenario, name), g in runs.groupby(["scenario", "strategy"], sort=False):
        if name == "static":
            continue
        base = runs[(runs.scenario == scenario) & (runs.strategy == "static")].set_index("stream")
        g = g.set_index("stream").loc[base.index]
        for m in [m for m in metrics if m in g and g[m].notna().all()]:
            d = g[m] - base[m]
            p = stats.ttest_rel(g[m], base[m]).pvalue if d.std() > 0 else 1.0
            out.append({"scenario": scenario, "strategy": name, "metric": m, "static": base[m].mean(),
                        "strategy_mean": g[m].mean(), "diff": d.mean(),
                        "streams_won": int((d > 0).sum()), "n_streams": len(d), "paired_t_p": p})
    return pd.DataFrame(out).round(4)


def plot_curves(curves, drift_point, strategies, path):
    # Plot cumulative error curves for each strategy
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, scenario in zip(axes, SCENARIOS):
        for name in strategies:
            series = [c for (s, _, n), c in curves.items() if s == scenario and n == name]
            ax.plot(np.arange(1, len(series[0]) + 1), np.mean(series, axis=0), label=name)
        if scenario == "drift":
            ax.axvline(drift_point, color="gray", linestyle="--", label="MS students begin")
        ax.set_title(f"{scenario} stream")
        ax.set_xlabel("students streamed")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("cumulative error rate")
    axes[1].legend(fontsize=8)
    fig.suptitle("Prequential (predict-then-learn) error, mean over streams")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def save_summary(runs, comp, path):
    metric_cols = [c for c in runs.columns if c not in ("scenario", "stream", "strategy")]
    means = runs.groupby(["scenario", "strategy"], sort=False)[metric_cols].agg(["mean", "std"]).round(3)
    sweep = runs[runs.strategy.str.startswith(("wm_beta", "weighted_majority"))]
    sweep = sweep.groupby(["scenario", "strategy"])[["accuracy", "roc_auc"]].mean().round(3)
    parts = ["# Online learning\n", "## Mean (std) over streams\n", means.to_markdown(), "",
             "## Each strategy vs. static, paired over the same streams\n", comp.to_markdown(index=False),
             "", f"## Weighted majority: sensitivity to beta (main runs use beta={BETA})\n",
             sweep.to_markdown(), ""]
    path.write_text("\n".join(parts))


def main():
    args = parse_args()
    X, y = load_dataset(args.data)
    n_streams = 2 if args.quick else args.streams
    beta_sweep = [] if args.quick else BETA_SWEEP
    rf_params = best_rf_params()
    print(f"Forest: {rf_params} | {n_streams} streams per scenario | batch size {online.BATCH_SIZE}")

    jobs = [(s, seed) for s in SCENARIOS for seed in range(n_streams)]
    done = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_one)(s, seed, X, y, rf_params, beta_sweep) for s, seed in jobs)
    runs = pd.DataFrame([row for rows, _, _ in done for row in rows])
    curves = {k: v for _, c, _ in done for k, v in c.items()}
    drift_point = len(curves[("drift", 0, "static")]) - int((X["school_MS"] == 1).sum())

    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    runs.to_csv(RESULTS_DIR / "online_runs.csv", index=False)
    main_strategies = list(make_strategies(rf_params, []))
    comp = paired_vs_static(runs[runs.strategy.isin(main_strategies)],
                            ["accuracy", "f1", "roc_auc", "post_drift_accuracy", "post_drift_auc"])
    save_summary(runs, comp, RESULTS_DIR / "online_summary.md")
    plot_curves(curves, drift_point, main_strategies, FIGURES_DIR / "online_cumulative_error.png")
    print(runs.groupby(["scenario", "strategy"], sort=False)[["accuracy", "roc_auc"]].mean().round(3))
    print("\n" + comp[comp.metric.isin(["accuracy", "post_drift_accuracy"])].to_string(index=False))


if __name__ == "__main__":
    main()