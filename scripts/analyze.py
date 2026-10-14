"""Aggregate evaluation and training logs into summary tables and figures.

Inputs : results/eval/grid.csv, results/runs/*/train_log.csv
Outputs: results/summary/*.csv, results/summary/slide_data.json, docs/figures/*.png

Unit of replication is the training seed: each seed contributes one number per cell
(its mean over 1000 evaluation episodes); intervals are 95% t-intervals over seeds.

Usage: uv run python scripts/analyze.py
"""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from freeze_marl.jsonio import write_json

RESULTS = Path("results")
SUMMARY = RESULTS / "summary"
FIGURES = Path("docs/figures")

# Two-sided 95% t quantiles by degrees of freedom (avoids a scipy dependency).
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}

CONDITION_ORDER = ["baseline", "naive", "mean_freeze", "set_freeze", "mean_clean", "set_clean", "naive_masked"]
CONDITION_LABEL = {
    "baseline": "Baseline (no freezes in training)",
    "naive": "Naive (trained with freezes)",
    "mean_freeze": "Mean-of-others obs, trained with freezes",
    "set_freeze": "Set-of-others obs (DeepSets), trained with freezes",
    "mean_clean": "Mean-of-others obs, no freezes in training",
    "set_clean": "Set-of-others obs, no freezes in training",
    "naive_masked": "Naive + frozen agents masked from policy loss (exploratory)",
}
COLOR = {
    "baseline": "#2a78d6", "naive": "#eb6834", "mean_freeze": "#1baf7a",
    "set_freeze": "#4a3aa7", "mean_clean": "#e87ba4", "set_clean": "#008300", "naive_masked": "#e34948",
}
METRICS = ["return_mean", "progress_mean", "success_rate", "fall_rate", "steps_to_goal", "frozen_fraction"]


def mean_ci(values: pd.Series) -> tuple[float, float, float, int]:
    values = values.dropna()
    n = len(values)
    if n == 0:
        return math.nan, math.nan, math.nan, 0
    mean = values.mean()
    if n == 1:
        return mean, math.nan, math.nan, 1
    half = T_975.get(n - 1, 1.96) * values.std(ddof=1) / math.sqrt(n)
    return mean, mean - half, mean + half, n


def summarize_grid(grid: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (condition, p, k), group in grid.groupby(["condition", "freeze_prob", "freeze_duration"]):
        row = {"condition": condition, "freeze_prob": p, "freeze_duration": k}
        for metric in METRICS:
            mean, low, high, n = mean_ci(group[metric])
            row |= {metric: mean, f"{metric}_ci_low": low, f"{metric}_ci_high": high}
        row["n_seeds"] = n
        row["run_ids"] = " ".join(sorted(group["run_id"]))
        rows.append(row)
    return pd.DataFrame(rows)


def load_learning_curves() -> pd.DataFrame:
    frames = []
    for log in sorted(RESULTS.glob("runs/*/train_log.csv")):
        if not (log.parent / "metadata.json").exists():
            continue  # run still in progress
        config = json.loads((log.parent / "config.json").read_text())
        df = pd.read_csv(log)
        df["run_id"], df["condition"], df["train_seed"] = log.parent.name, config["name"], config["train"]["seed"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def style_axes(ax, xlabel: str, ylabel: str):
    ax.set_xlabel(xlabel, color="#52514e")
    ax.set_ylabel(ylabel, color="#52514e")
    ax.grid(True, color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors="#52514e")


def plot_metric_vs_p(summary: pd.DataFrame, conditions: list[str], metric: str, ylabel: str, path: Path):
    durations = sorted(summary["freeze_duration"].unique())
    fig, axes = plt.subplots(1, len(durations), figsize=(4.2 * len(durations), 3.6), sharey=True)
    for ax, k in zip(axes, durations):
        for condition in conditions:
            data = summary[(summary.condition == condition) & (summary.freeze_duration == k)].sort_values("freeze_prob")
            if data.empty:
                continue
            ax.plot(data.freeze_prob, data[metric], marker="o", markersize=4, linewidth=2,
                    color=COLOR[condition], label=CONDITION_LABEL[condition])
            ax.fill_between(data.freeze_prob, data[f"{metric}_ci_low"], data[f"{metric}_ci_high"],
                            color=COLOR[condition], alpha=0.15, linewidth=0)
        ax.set_title(f"freeze duration k = {k}", color="#0b0b0b", fontsize=11)
        style_axes(ax, "freeze probability p (per step)", ylabel if k == durations[0] else "")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 2), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.06 * math.ceil(len(labels) / 2) + 0.02, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


K_COLOR = {5: "#86b6ef", 10: "#2a78d6", 20: "#104281"}  # one-hue ramp: k is ordered


def plot_condition_by_k(summary: pd.DataFrame, condition: str, path: Path):
    """Left: return vs p, one line per k. Right: the same cells against the realised frozen fraction."""
    data = summary[summary.condition == condition]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for k, group in data.groupby("freeze_duration"):
        group = group.sort_values("freeze_prob")
        left.plot(group.freeze_prob, group.return_mean, marker="o", markersize=4, linewidth=2, color=K_COLOR[k], label=f"k = {k}")
        left.fill_between(group.freeze_prob, group.return_mean_ci_low, group.return_mean_ci_high, color=K_COLOR[k], alpha=0.15, linewidth=0)
        right.plot(group.frozen_fraction, group.return_mean, marker="o", markersize=5, linewidth=0, color=K_COLOR[k], label=f"k = {k}")
    style_axes(left, "freeze probability p (per step)", "mean episode return")
    style_axes(right, "realised fraction of steps with a frozen agent", "")
    left.set_title(f"{CONDITION_LABEL[condition]}", color="#0b0b0b", fontsize=11, loc="left")
    right.set_title("same cells vs. frozen fraction (exploratory)", color="#0b0b0b", fontsize=11, loc="left")
    left.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fit_line(x: pd.Series, y: pd.Series) -> dict:
    """Least-squares line y = a + b x, with R^2 (descriptive only)."""
    b = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
    a = y.mean() - b * x.mean()
    residual = ((y - (a + b * x)) ** 2).sum()
    total = ((y - y.mean()) ** 2).sum()
    return {"intercept": a, "slope": b, "r2": 1 - residual / total}


def compare_conditions(summary: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Per cell: condition minus reference, labelled with the pre-registered reading rule
    ('clear' = the two 95% seed intervals do not overlap)."""
    ref = summary[summary.condition == reference].set_index(["freeze_prob", "freeze_duration"])
    rows = []
    for _, r in summary[summary.condition != reference].iterrows():
        b = ref.loc[(r.freeze_prob, r.freeze_duration)]
        overlap = not (r.return_mean_ci_low > b.return_mean_ci_high or r.return_mean_ci_high < b.return_mean_ci_low)
        rows.append({"condition": r.condition, "reference": reference, "freeze_prob": r.freeze_prob,
                     "freeze_duration": r.freeze_duration, "difference": r.return_mean - b.return_mean,
                     "verdict": ("higher" if r.return_mean > b.return_mean else "lower") + (" (suggestive)" if overlap else " (clear)")})
    return pd.DataFrame(rows)


def write_markdown_table(summary: pd.DataFrame, conditions: list[str], path: Path):
    lines = [
        "# Evaluation grid summary (generated by scripts/analyze.py; do not edit)",
        "",
        "Mean over training seeds of each seed's 1000-episode mean; [95% t-interval over seeds].",
        "",
        "| condition | p | k | return | fall rate | frozen fraction | seeds |",
        "|---|---|---|---|---|---|---|",
    ]
    for condition in conditions:
        data = summary[summary.condition == condition].sort_values(["freeze_duration", "freeze_prob"])
        for _, r in data.iterrows():
            lines.append(
                f"| {condition} | {r.freeze_prob:g} | {r.freeze_duration} | {r.return_mean:.2f} "
                f"[{r.return_mean_ci_low:.2f}, {r.return_mean_ci_high:.2f}] | {r.fall_rate:.3f} "
                f"[{r.fall_rate_ci_low:.3f}, {r.fall_rate_ci_high:.3f}] | {r.frozen_fraction:.3f} | {r.n_seeds} |"
            )
    path.write_text("\n".join(lines) + "\n")


def plot_learning_curves(curves: pd.DataFrame, path: Path):
    evals = curves.dropna(subset=["eval_return_mean"])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for condition in [c for c in CONDITION_ORDER if c in set(evals.condition)]:
        data = evals[evals.condition == condition]
        for _, run in data.groupby("run_id"):
            ax.plot(run.frames / 1e6, run.eval_return_mean, color=COLOR[condition], linewidth=1, alpha=0.35)
        mean = data.groupby("iteration").agg(frames=("frames", "mean"), ret=("eval_return_mean", "mean"))
        ax.plot(mean.frames / 1e6, mean.ret, color=COLOR[condition], linewidth=2, label=CONDITION_LABEL[condition])
    style_axes(ax, "training frames (millions)", "evaluation return (deterministic)")
    ax.set_title("Each run is evaluated under its OWN training freeze setting\n(no freezes for baseline/clean runs; p = 0.05, k = 10 otherwise), so levels are not comparable across groups",
                 fontsize=8.5, color="#52514e", loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    SUMMARY.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    slide_data: dict = {}

    curves = load_learning_curves()
    if not curves.empty:
        curves.to_csv(SUMMARY / "learning_curves.csv", index=False)
        plot_learning_curves(curves, FIGURES / "learning_curves.png")
        final = curves.sort_values("iteration").groupby("run_id").tail(1)
        costs = []
        for run_id in sorted(final.run_id):
            meta = json.loads((RESULTS / "runs" / run_id / "metadata.json").read_text())
            costs.append({"run_id": run_id, "frames": meta["frames"], "iterations": meta["iterations"],
                          "wall_minutes": round(meta["wall_seconds"] / 60, 1), "git_commit": meta["git_commit"]})
        pd.DataFrame(costs).to_csv(SUMMARY / "training_cost.csv", index=False)
        evals = curves.dropna(subset=["eval_return_mean"])
        slide_data["learning_curves"] = {
            run_id: {"condition": run.condition.iloc[0],
                     "frames_m": (run.frames / 1e6).round(3).tolist(),
                     "eval_return": run.eval_return_mean.round(2).tolist()}
            for run_id, run in evals.groupby("run_id")
        }
        slide_data["training_cost"] = costs

    grid_path = RESULTS / "eval" / "grid.csv"
    if grid_path.exists():
        grid = pd.read_csv(grid_path)
        summary = summarize_grid(grid)
        summary.to_csv(SUMMARY / "grid_summary.csv", index=False)
        present = [c for c in CONDITION_ORDER if c in set(summary.condition)]
        main_conditions = [c for c in present if not c.endswith("_clean") and c != "naive_masked"]
        plot_metric_vs_p(summary, main_conditions, "return_mean", "mean episode return", FIGURES / "return_vs_p.png")
        plot_metric_vs_p(summary, main_conditions, "success_rate", "success rate", FIGURES / "success_vs_p.png")
        plot_metric_vs_p(summary, main_conditions, "fall_rate", "fall rate", FIGURES / "fall_vs_p.png")
        controls = [c for c in present if c in ("baseline", "mean_clean", "set_clean")]
        if len(controls) > 1:
            plot_metric_vs_p(summary, controls, "return_mean", "mean episode return", FIGURES / "controls_return_vs_p.png")
        for condition in present:
            plot_condition_by_k(summary, condition, FIGURES / f"{condition}_by_k.png")
        slide_data["frozen_fraction_fit"] = {
            condition: fit_line(group.frozen_fraction, group.return_mean)
            for condition, group in summary.groupby("condition")
        }
        write_json(SUMMARY / "frozen_fraction_fit.json", slide_data["frozen_fraction_fit"])
        write_markdown_table(summary, present, SUMMARY / "grid_table.md")
        comparisons = pd.concat([compare_conditions(summary, ref) for ref in ("baseline", "naive") if ref in present])
        comparisons.to_csv(SUMMARY / "comparisons.csv", index=False)
        counts = comparisons.groupby(["reference", "condition", "verdict"]).size().unstack(fill_value=0)
        counts.to_csv(SUMMARY / "comparisons_count.csv")
        slide_data["grid"] = summary.drop(columns=["run_ids"]).round(4).to_dict(orient="records")
        slide_data["grid_runs"] = sorted(grid.run_id.unique())

    saturation_path = SUMMARY / "saturation.json"
    if saturation_path.exists():
        slide_data["saturation"] = json.loads(saturation_path.read_text())
    write_json(SUMMARY / "slide_data.json", slide_data, indent=1)
    print(f"wrote {SUMMARY} and {FIGURES}")


if __name__ == "__main__":
    main()
