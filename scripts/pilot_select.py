"""Apply the pre-registered Phase 4 selection rule (docs/EXPERIMENT_DESIGN.md) to the pilot runs.

Report: section 4.4 (Table 2).

Rule: among candidates with saturation < 0.5, a progress drop >= 5% at p=0.05, k=10, and
progress at p=0 >= 50% of the standard baseline's, choose the lowest saturation. If none qualifies,
report that and name the candidate closest to qualifying.

Usage: uv run python scripts/pilot_select.py
"""

from pathlib import Path

import torch

from freeze_marl.evaluate import evaluate_cell, load_policy
from freeze_marl.jsonio import write_json
from diagnose_saturation import diagnose

PILOTS = ["pilot_e010", "pilot_e030", "pilot_cap"]
STANDARD_BASELINES = [f"baseline-seed{s}" for s in range(3)]


def progress(run_dir: Path, device, p: float, k: int) -> float:
    actor, config = load_policy(run_dir, device)
    return evaluate_cell(actor, config.env, p, k, device)["progress_mean"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = Path("results/runs")
    standard_progress = sum(progress(runs / r, device, 0.0, 10) for r in STANDARD_BASELINES) / len(STANDARD_BASELINES)
    candidates = []
    for name in PILOTS:
        run_dir = runs / f"{name}-seed0"
        calm = diagnose(run_dir, device)["unfrozen_agents_when_nobody_frozen"]
        p0, p05 = progress(run_dir, device, 0.0, 10), progress(run_dir, device, 0.05, 10)
        c = {
            "candidate": name,
            "saturation": calm["fraction_y_saturated"],
            "mean_force_norm": calm["mean_force_norm"],
            "progress_p0": p0,
            "progress_p005_k10": p05,
            "progress_drop": 1 - p05 / p0,
            "progress_vs_standard": p0 / standard_progress,
        }
        c["qualifies"] = c["saturation"] < 0.5 and c["progress_drop"] >= 0.05 and c["progress_vs_standard"] >= 0.5
        # distance from qualifying, for the fallback: sum of how far each criterion is missed
        c["shortfall"] = (max(0.0, c["saturation"] - 0.5) + max(0.0, 0.05 - c["progress_drop"])
                          + max(0.0, 0.5 - c["progress_vs_standard"]))
        candidates.append(c)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in c.items()})
    qualified = [c for c in candidates if c["qualifies"]]
    chosen = min(qualified, key=lambda c: c["saturation"]) if qualified else min(candidates, key=lambda c: c["shortfall"])
    result = {"standard_baseline_progress_p0": standard_progress, "candidates": candidates,
              "chosen": chosen["candidate"], "chosen_by": "rule" if qualified else "fallback: closest to qualifying"}
    print(f"chosen: {result['chosen']} ({result['chosen_by']}); standard progress {standard_progress:.2f}")
    write_json("results/summary/pilot_selection.json", result)


if __name__ == "__main__":
    main()
