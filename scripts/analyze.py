"""Aggregate evaluation and training logs into summary tables and figures.

Report: every table and figure in sections 4.2-4.7.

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

CONDITION_ORDER = ["baseline", "naive", "mean_freeze", "set_freeze", "mean_clean", "set_clean", "naive_masked", "oracle_freeze"]
CONDITION_LABEL = {
    "baseline": "Baseline (no freezes in training)",
    "naive": "Naive (trained with freezes)",
    "mean_freeze": "Mean-of-others obs, trained with freezes",
    "set_freeze": "Set-of-others obs (DeepSets), trained with freezes",
    "mean_clean": "Mean-of-others obs, no freezes in training",
    "set_clean": "Set-of-others obs, no freezes in training",
    "naive_masked": "Naive + frozen agents masked from policy loss (exploratory)",
    "oracle_freeze": "Oracle: fraction of teammates frozen (diagnostic, not a solution)",
}
COLOR = {
    "baseline": "#2a78d6", "naive": "#eb6834", "mean_freeze": "#1baf7a",
    "set_freeze": "#4a3aa7", "mean_clean": "#e87ba4", "set_clean": "#008300", "naive_masked": "#e34948", "oracle_freeze": "#eda100",
}
# Two settings share condition names; the headroom setting (energy cost 0.3) prefixes them with "h_".
SETTINGS = {"standard": "", "headroom": "h_"}


def base_name(condition: str) -> str:
    return condition.removeprefix("h_")


def setting_conditions(present: set[str], prefix: str) -> list[str]:
    return [prefix + c for c in CONDITION_ORDER if prefix + c in present]
MAIN_DURATIONS = (5, 10, 20)

# Phase 6 (EXPERIMENT_DESIGN.md): incentive knobs applied to h_naive and h_oracle_freeze, plus sensitivity runs.
KNOBS = {"default": "", "gamma 0.99": "_g99", "train freezes k = 40": "_k40", "masked policy loss": "_masked"}
SENSITIVITY = {"default": "", "learning rate x3": "_lr3", "entropy 0.01": "_ent"}
REACTION_CONDITIONS = ["h_baseline", "h_naive", "h_mean_freeze", "h_set_freeze", "h_oracle_freeze",
                       "h_naive_g99", "h_oracle_g99", "h_naive_k40", "h_oracle_k40",
                       "h_naive_masked", "h_oracle_masked", "h_oracle_all"]
PHASE6_PAIRS = (
    [("h_oracle" + s if s else "h_oracle_freeze", "h_naive" + s) for s in KNOBS.values()]
    + [("h_naive" + s, "h_naive") for s in list(KNOBS.values())[1:]]
    + [("h_oracle" + s, "h_oracle_freeze") for s in list(KNOBS.values())[1:]]
    + [("h_oracle_all", "h_oracle_freeze"), ("h_oracle_all", "h_naive")]
    + [("h_mean_freeze" + s, "h_naive" + s) for s in SENSITIVITY.values()]
    + [("h_naive" + s, "h_naive") for s in list(SENSITIVITY.values())[1:]]
)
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
                    color=COLOR[base_name(condition)], label=CONDITION_LABEL[base_name(condition)])
            ax.fill_between(data.freeze_prob, data[f"{metric}_ci_low"], data[f"{metric}_ci_high"],
                            color=COLOR[base_name(condition)], alpha=0.15, linewidth=0)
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
    title = CONDITION_LABEL[base_name(condition)] + (" [headroom: energy cost 0.3]" if condition.startswith("h_") else "")
    left.set_title(title, color="#0b0b0b", fontsize=10, loc="left")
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
        "| condition | p | k | return | progress | fall rate | frozen fraction | seeds |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for condition in conditions:
        data = summary[summary.condition == condition].sort_values(["freeze_duration", "freeze_prob"])
        for _, r in data.iterrows():
            lines.append(
                f"| {condition} | {r.freeze_prob:g} | {r.freeze_duration} | {r.return_mean:.2f} "
                f"[{r.return_mean_ci_low:.2f}, {r.return_mean_ci_high:.2f}] | {r.progress_mean:.2f} "
                f"[{r.progress_mean_ci_low:.2f}, {r.progress_mean_ci_high:.2f}] | {r.fall_rate:.3f} "
                f"[{r.fall_rate_ci_low:.3f}, {r.fall_rate_ci_high:.3f}] | {r.frozen_fraction:.3f} | {r.n_seeds} |"
            )
    path.write_text("\n".join(lines) + "\n")


def summarize_saturation(runs: list[dict]) -> pd.DataFrame:
    """Per condition: saturation with nobody frozen, and how much unfrozen agents raise their force
    when a teammate is frozen (H6), as mean [95% CI] over seeds."""
    rows = []
    for r in runs:
        calm, frozen = r["unfrozen_agents_when_nobody_frozen"], r["unfrozen_agents_when_a_teammate_is_frozen"]
        rows.append({"condition": r["run_id"].rsplit("-seed", 1)[0], "saturation": calm["fraction_y_saturated"],
                     "force_calm": calm["mean_force_norm"], "force_teammate_frozen": frozen["mean_force_norm"],
                     "force_increase": frozen["mean_force_norm"] - calm["mean_force_norm"]})
    per_run = pd.DataFrame(rows)
    out = []
    for condition, group in per_run.groupby("condition"):
        row = {"condition": condition}
        for metric in ("saturation", "force_calm", "force_teammate_frozen", "force_increase"):
            mean, low, high, n = mean_ci(group[metric])
            row |= {metric: mean, f"{metric}_ci_low": low, f"{metric}_ci_high": high}
        row["n_seeds"] = n
        out.append(row)
    return pd.DataFrame(out)


def compare_pair(summary: pd.DataFrame, condition: str, reference: str) -> pd.DataFrame:
    pair = summary[summary.condition.isin([condition, reference])]
    cells = pair.groupby(["freeze_prob", "freeze_duration"]).condition.nunique()
    both = cells[cells == 2].index
    pair = pair.set_index(["freeze_prob", "freeze_duration"]).loc[both].reset_index()
    out = compare_conditions(pair, reference)
    return out[out.condition == condition]


def summarize_reaction(runs: list[dict]) -> pd.DataFrame:
    """Per condition: local upward-force response (Phase 6, H8) by beam distance, mean [95% CI] over seeds."""
    buckets = ("all", "d1", "d2", "d3", "d1_early", "d1_late")
    per_run = pd.DataFrame([{"condition": r["run_id"].rsplit("-seed", 1)[0]} | {b: r[b]["response"] for b in buckets}
                            for r in runs])
    out = []
    for condition, group in per_run.groupby("condition"):
        row = {"condition": condition}
        for bucket in buckets:
            mean, low, high, n = mean_ci(group[bucket])
            row |= {bucket: mean, f"{bucket}_ci_low": low, f"{bucket}_ci_high": high}
        row["n_seeds"] = n
        out.append(row)
    return pd.DataFrame(out)


def plot_reaction(reaction: pd.DataFrame, path: Path):
    data = reaction.set_index("condition")
    conditions = [c for c in REACTION_CONDITIONS if c in data.index]
    fig, ax = plt.subplots(figsize=(11, 4))
    for offset, (bucket, label, color) in zip((-0.22, 0, 0.22), (("d1", "next to the frozen agent", "#a3401b"),
                                                               ("d2", "two places away", "#2a78d6"),
                                                               ("d3", "three places away", "#7c7365"))):
        x = [i + offset for i in range(len(conditions))]
        y = data.loc[conditions, bucket]
        err = [y - data.loc[conditions, f"{bucket}_ci_low"], data.loc[conditions, f"{bucket}_ci_high"] - y]
        ax.errorbar(x, y, yerr=err, fmt="o", color=color, capsize=3, markersize=5, label=label)
    ax.axhline(0, color="#52514e", linewidth=1)
    ax.set_xticks(range(len(conditions)), [c.removeprefix("h_") for c in conditions], rotation=30, ha="right", fontsize=8.5)
    style_axes(ax, "", "change in upward push vs. calm\n(same beam position)")
    ax.set_title("Headroom setting, p = 0.05, k = 10: does an unfrozen agent push harder when a teammate is frozen? (95% CI over seeds)",
                 fontsize=9.5, color="#0b0b0b", loc="left")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_panels(summary: pd.DataFrame, panels: dict[str, list[tuple[str, str, str]]], k: int, title: str, path: Path):
    """One panel per setting; each panel draws (condition, label, color) lines of return vs p at duration k."""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.6), sharey=True)
    for ax, (panel, lines) in zip(axes, panels.items()):
        for condition, label, color in lines:
            data = summary[(summary.condition == condition) & (summary.freeze_duration == k)].sort_values("freeze_prob")
            if data.empty:
                continue
            ax.plot(data.freeze_prob, data.return_mean, marker="o", markersize=3.5, linewidth=2, color=color, label=label)
            ax.fill_between(data.freeze_prob, data.return_mean_ci_low, data.return_mean_ci_high, color=color, alpha=0.15, linewidth=0)
        ax.set_title(panel, color="#0b0b0b", fontsize=10.5)
        style_axes(ax, "freeze probability p", "mean episode return" if ax is axes[0] else "")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=10, color="#0b0b0b", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_phase6_learning_curves(curves: pd.DataFrame, path: Path):
    evals = curves.dropna(subset=["eval_return_mean"])
    fig, axes = plt.subplots(1, len(KNOBS), figsize=(3.6 * len(KNOBS), 3.4), sharey=True)
    for ax, (panel, suffix) in zip(axes, KNOBS.items()):
        lines = [("h_naive" + suffix, "naive", COLOR["naive"]),
                 ("h_oracle" + suffix if suffix else "h_oracle_freeze", "oracle", COLOR["oracle_freeze"])]
        if suffix == "_k40":
            lines.append(("h_oracle_all", "oracle, all three changes", "#52514e"))
        for condition, label, color in lines:
            data = evals[evals.condition == condition]
            if data.empty:
                continue
            mean = data.groupby("iteration").agg(frames=("frames", "mean"), ret=("eval_return_mean", "mean"))
            ax.plot(mean.frames / 1e6, mean.ret, color=color, linewidth=2, label=label)
        ax.set_title(panel, fontsize=10.5, color="#0b0b0b")
        style_axes(ax, "training frames (millions)", "eval return (own training freezes)" if ax is axes[0] else "")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def analyze_phase6(full_summary: pd.DataFrame, curves: pd.DataFrame, slide_data: dict):
    present = set(full_summary.condition)
    if not any(c in present for c in ("h_oracle_g99", "h_naive_lr3")):
        return
    conditions = sorted({c for pair in PHASE6_PAIRS for c in pair if c in present})
    phase6 = full_summary[full_summary.condition.isin(conditions)]
    phase6.to_csv(SUMMARY / "grid_summary_phase6.csv", index=False)
    write_markdown_table(phase6, conditions, SUMMARY / "grid_table_phase6.md")
    comparisons = pd.concat([compare_pair(phase6, c, r) for c, r in PHASE6_PAIRS if c in present and r in present])
    comparisons.to_csv(SUMMARY / "comparisons_phase6.csv", index=False)
    main_cells = comparisons[comparisons.freeze_duration.isin(MAIN_DURATIONS)]
    main_cells.groupby(["reference", "condition", "verdict"]).size().unstack(fill_value=0).to_csv(SUMMARY / "comparisons_phase6_count.csv")
    knob_panels = {
        panel: [("h_naive" + s, "naive", COLOR["naive"]), ("h_oracle" + s if s else "h_oracle_freeze", "oracle", COLOR["oracle_freeze"])]
        for panel, s in KNOBS.items()
    }
    knob_panels["all three changes"] = [("h_naive", "naive (default)", COLOR["naive"]), ("h_oracle_all", "oracle, all three", "#52514e")]
    for k in (10, 20, 40):
        plot_panels(phase6, knob_panels, k, f"Headroom setting, evaluated at freeze duration k = {k}: naive vs oracle input under each training change",
                    FIGURES / f"phase6_knobs_k{k}.png")
    sensitivity_panels = {
        panel: [("h_naive" + s, "naive", COLOR["naive"]), ("h_mean_freeze" + s, "mean of others", COLOR["mean_freeze"])]
        for panel, s in SENSITIVITY.items()
    }
    plot_panels(phase6, sensitivity_panels, 10, "Sensitivity (headroom, k = 10; default = 5 seeds, others = 3 seeds)",
                FIGURES / "sensitivity_return_vs_p.png")
    if not curves.empty:
        plot_phase6_learning_curves(curves, FIGURES / "phase6_learning_curves.png")
    slide_data["phase6_grid"] = phase6.drop(columns=["run_ids"]).round(4).to_dict(orient="records")


def plot_learning_curves(curves: pd.DataFrame, prefix: str, path: Path):
    evals = curves.dropna(subset=["eval_return_mean"])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for condition in setting_conditions(set(evals.condition), prefix):
        data = evals[evals.condition == condition]
        color = COLOR[base_name(condition)]
        for _, run in data.groupby("run_id"):
            ax.plot(run.frames / 1e6, run.eval_return_mean, color=color, linewidth=1, alpha=0.35)
        mean = data.groupby("iteration").agg(frames=("frames", "mean"), ret=("eval_return_mean", "mean"))
        ax.plot(mean.frames / 1e6, mean.ret, color=color, linewidth=2, label=CONDITION_LABEL[base_name(condition)])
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
        plot_learning_curves(curves, "", FIGURES / "learning_curves.png")
        if any(c.startswith("h_") for c in curves.condition.unique()):
            plot_learning_curves(curves, "h_", FIGURES / "headroom_learning_curves.png")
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

    grid_paths = sorted((RESULTS / "eval").glob("grid*.csv"))
    if grid_paths:
        # grid.csv holds the pre-registered 18 cells; grid_*.csv add Phase 6 runs and the exploratory k = 40 cells.
        full_grid = pd.concat([pd.read_csv(path) for path in grid_paths]).drop_duplicates(
            ["run_id", "freeze_prob", "freeze_duration"], keep="last")
        grid = full_grid[full_grid.freeze_duration.isin(MAIN_DURATIONS)]
        summary = summarize_grid(grid)
        summary.to_csv(SUMMARY / "grid_summary.csv", index=False)
        all_present = set(summary.condition)
        ordered, comparisons = [], []
        for setting, prefix in SETTINGS.items():
            present = setting_conditions(all_present, prefix)
            if not present:
                continue
            ordered += present
            name = "" if setting == "standard" else "headroom_"
            main_conditions = [c for c in present if not c.endswith("_clean") and base_name(c) != "naive_masked"]
            plot_metric_vs_p(summary, main_conditions, "return_mean", "mean episode return", FIGURES / f"{name}return_vs_p.png")
            plot_metric_vs_p(summary, main_conditions, "progress_mean", "progress (100 x distance gained)", FIGURES / f"{name}progress_vs_p.png")
            plot_metric_vs_p(summary, main_conditions, "fall_rate", "fall rate", FIGURES / f"{name}fall_vs_p.png")
            controls = [c for c in present if base_name(c) in ("baseline", "mean_clean", "set_clean")]
            if len(controls) > 1:
                plot_metric_vs_p(summary, controls, "return_mean", "mean episode return", FIGURES / f"{name}controls_return_vs_p.png")
            for condition in present:
                plot_condition_by_k(summary, condition, FIGURES / f"{condition}_by_k.png")
            subset = summary[summary.condition.isin(present)]
            comparisons += [compare_conditions(subset, prefix + ref) for ref in ("baseline", "naive") if prefix + ref in present]
        slide_data["frozen_fraction_fit"] = {
            condition: fit_line(group.frozen_fraction, group.return_mean)
            for condition, group in summary.groupby("condition")
        }
        write_json(SUMMARY / "frozen_fraction_fit.json", slide_data["frozen_fraction_fit"])
        write_markdown_table(summary, ordered, SUMMARY / "grid_table.md")
        comparisons = pd.concat(comparisons)
        comparisons.to_csv(SUMMARY / "comparisons.csv", index=False)
        counts = comparisons.groupby(["reference", "condition", "verdict"]).size().unstack(fill_value=0)
        counts.to_csv(SUMMARY / "comparisons_count.csv")
        slide_data["grid"] = summary.drop(columns=["run_ids"]).round(4).to_dict(orient="records")
        slide_data["grid_runs"] = sorted(grid.run_id.unique())

        analyze_phase6(summarize_grid(full_grid), curves, slide_data)

    saturation_path = SUMMARY / "saturation.json"
    if saturation_path.exists():
        slide_data["saturation"] = json.loads(saturation_path.read_text())
        saturation_summary = summarize_saturation(slide_data["saturation"]["runs"])
        saturation_summary.to_csv(SUMMARY / "saturation_summary.csv", index=False)
        slide_data["saturation_summary"] = saturation_summary.round(4).to_dict(orient="records")
    reaction_path = SUMMARY / "reaction.json"
    if reaction_path.exists():
        reaction = summarize_reaction(json.loads(reaction_path.read_text())["runs"])
        reaction.to_csv(SUMMARY / "reaction_summary.csv", index=False)
        plot_reaction(reaction, FIGURES / "phase6_reaction.png")
        slide_data["reaction_summary"] = reaction.round(4).to_dict(orient="records")
    write_json(SUMMARY / "slide_data.json", slide_data, indent=1)
    print(f"wrote {SUMMARY} and {FIGURES}")


if __name__ == "__main__":
    main()
