# COMP 4900I Project D

Four agents share a MAPPO policy and move a package in VMAS Balance. A frozen agent still chooses actions, but the simulator applies zero force. The standard baseline made progress and never reached the goal within 100 steps. In the energy-cost variant, training with freezes improved return and reduced falls.

## Reproduce the results

Use Linux or WSL2 with Python 3.12 and [uv](https://docs.astral.sh/uv/). The original runs used PyTorch with CUDA 12.8. See [environment details](docs/ENVIRONMENT.md) for versions and hardware.

```bash
uv sync --locked
uv run --locked pytest -q
uv run --locked python scripts/analyze.py
```

`analyze.py` rebuilds the main tables and plots from the saved evaluation grids, training logs and diagnostic results. To evaluate a saved checkpoint or train a new baseline seed without replacing archived results:

```bash
uv run --locked python -m freeze_marl.evaluate \
    --runs results/runs/baseline-seed0 --probs 0 0.05 \
    --durations 10 --out outputs/baseline-seed0.csv
uv run --locked python -m freeze_marl.train \
    --config configs/baseline.yaml --seed 0 --results-dir outputs/runs
```

For a full rebuild, use a disposable checkout with the archived run, evaluation and summary data moved aside and an empty `results/logs/` directory. Run the phases in this order:

```bash
scripts/run_all.sh
uv run --locked python scripts/measure_payload_speed.py results/runs/baseline-seed{0,1,2}
for config in configs/pilot_*.yaml; do
    uv run --locked python -m freeze_marl.train --config "$config" --seed 0
done
uv run --locked python scripts/pilot_select.py
scripts/run_phase4.sh
scripts/run_phase5.sh
scripts/run_phase6.sh
uv run --locked python scripts/reference_policies.py
```

The phase scripts reuse checkpoints when they exist. When rebuilding, check that all 120 runs produced checkpoints and that the evaluation grids contain the expected runs.

## Code and evidence

| What | Where |
|---|---|
| Freeze rules, team inputs and shared learner | [`src/freeze_marl/`](src/freeze_marl/) and [`configs/`](configs/) |
| Evaluation and force diagnostics | [`results/eval/`](results/eval/) and [`results/summary/`](results/summary/) |
| Experiment decisions and earlier materials | [Design](docs/EXPERIMENT_DESIGN.md), [progress log](docs/PROGRESS.md) |
| Final submission | The report for grading is the PDF submitted through Brightspace. Section 6 maps each major result to its source files. |

Claude Code (Anthropic) assisted with implementation, tests, runs and drafts. The Brightspace report contains the full disclosure.
