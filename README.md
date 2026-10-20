# COMP4900I Project D: freeze events in parameter-sharing MARL

Solo project by Dewmina Silva Pulle for COMP4900I "Multi-agent Aspects of Deep Reinforcement Learning" (Fall 2026, Carleton).

**Question.** A team of 4 agents shares one policy network (full parameter sharing, no communication) and solves the VMAS `balance` task with MAPPO. At random times one random agent "freezes" for k steps: it still observes and decides, but a zero force is applied instead of its action.
1. How does performance change with the freeze probability p and duration k?
2. Can anonymous, non-ordered information about the other agents (a mean, or a DeepSets set encoding) recover performance?

Final report: `docs/report.pdf` (source `docs/report.md`). Design and pre-registered hypotheses H1–H9: `docs/EXPERIMENT_DESIGN.md`. Running notes: `docs/PROGRESS.md`.

## Deliverables
| What | Where |
|---|---|
| **Final report (RnD)** | `docs/report.pdf`, source `docs/report.md` |
| **Final defence slides** (single offline HTML file, plus PDF) | `slides/defence.html`, `slides/defence.pdf` (built from `slides/defence-template.html`) |
| **Defence narration script** | `script/defence-narration.md` |
| Study guide (concepts → code → self-check) | `docs/study-guide.md` |
| Q and A prep and code walkthrough | `docs/qa-prep.md` |
| Proposal as submitted (2026-10-20) | `docs/proposal-submitted/` |
| Older detailed proposal, proposal deck and script | `docs/proposal.md`, `slides/index.html`, `script/narration.md` |

Open a deck by double-clicking it. Keys: Right/Space = next, Left = back, Home/End, T = light/dark, type a number then Enter to jump. `#7` in the URL opens slide 7; `?static` turns off the fade.

## Reproduce
Requirements: Linux or WSL2, an NVIDIA GPU with a CUDA 12.8-capable driver (CPU-only also works, slower), and [uv](https://docs.astral.sh/uv/). Exact versions are in `uv.lock` and `docs/ENVIRONMENT.md`.

```bash
uv sync                                   # install pinned dependencies into .venv
uv run pytest -q                          # unit tests (freeze model, invariance, GAE)
uv run python scripts/smoke_vmas.py       # 1-minute environment smoke test
```

Train one condition and seed (about 16 min with 3 runs in parallel on an RTX 5070 + Ryzen 7 9800X3D; about 20 min for the DeepSets "set" conditions):
```bash
uv run python -m freeze_marl.train --config configs/baseline.yaml --seed 0
```

Everything, in order (about 48 run-hours of training; with runs in parallel, Phase 6 alone took 4 h 17 min on this machine):
```bash
scripts/run_all.sh                 # Phases 1-3, standard balance: 7 conditions x seeds 0-4, evaluation, analysis
scripts/run_phase4.sh              # Phase 4, headroom setting (energy cost 0.3): 6 conditions x seeds 1-5, re-evaluation, saturation, analysis
scripts/run_phase5.sh              # Phase 5, oracle diagnostic h_oracle_freeze x seeds 1-5
scripts/run_phase6.sh              # Phase 6, why no reaction: 7 incentive conditions x seeds 1-5, 4 sensitivity conditions x seeds 1-3,
                                   #   evaluation (+ exploratory k = 40 cells), saturation and local-reaction diagnostics, analysis
uv run python scripts/reference_policies.py       # random / VMAS-heuristic scale
uv run python scripts/build_slides.py defence     # rebuild slides/defence.html from results (proposal deck: no argument)
uv run python scripts/build_pdf.py docs/report.md # docs/report.pdf via headless Chrome
```
The headroom pilot (one seed each of `configs/pilot_*.yaml`) and its selection rule: `scripts/pilot_select.py`; package-speed measurement: `scripts/measure_payload_speed.py`. Each `run_*.sh` skips runs that already have an `actor.pt`, so an interrupted pipeline can simply be restarted.

**Where each result comes from.** Every table and figure is written by `scripts/analyze.py` from `results/eval/grid*.csv` (the evaluation grid) and the diagnostics in `results/summary/`. Section 6 of the report has a table mapping each report section to its code, config and output files. In the other direction, each module's docstring names the design section it implements.

Individual steps:
```bash
scripts/train_seeds.sh configs/naive.yaml 0 1 2 3 4                          # seeds in parallel
uv run python -m freeze_marl.evaluate --runs results/runs/*-seed* --out results/eval/grid.csv
uv run python scripts/diagnose_saturation.py results/runs/*-seed*           # force / saturation diagnostic (H6, H7)
uv run python scripts/diagnose_reaction.py results/runs/h_*-seed*           # local reaction by beam position (H8)
uv run python scripts/analyze.py                                              # tables + figures
uv run python scripts/narration_stats.py                                      # word count / duration of the script
```

**WSL2 note:** WSL shuts its VM down soon after the last terminal attached to it closes, which kills background (`nohup`) jobs. Run long pipelines inside `tmux`, e.g. `tmux new -s runs 'scripts/run_phase6.sh 2>&1 | tee -a results/logs/phase6.log'`.

Any config value can be overridden from the command line, e.g. `env.freeze_prob=0.1 train.total_frames=600000`.

## Layout
```
configs/            one YAML per training condition
src/freeze_marl/    scenario.py (freeze + observations), mappo.py, networks.py, train.py, evaluate.py, ...
tests/              unit tests
scripts/            pipeline, analysis, reference policies, slide build
results/runs/<run_id>/   config.json, train_log.csv, metadata.json (versions, git commit, time), actor.pt
results/eval/       grid.csv (pre-registered grid, one row per policy x p x k), grid_phase6.csv, grid_k40.csv, + .meta.json
results/summary/    grid_summary.csv, grid_table.md (seed means, 95% CIs), comparisons*.csv, saturation/reaction summaries, slide_data.json
results/logs/       raw training logs
docs/               report, experiment design, environment, progress, study guide, Q and A prep, proposals, figures/
slides/  script/    deck and narration
context/            course facts, project stub, lecture excerpts and transcripts
```
Run IDs are `<condition>-seed<k>` (e.g. `baseline-seed0`). Every number in the report, slides and scripts traces to `results/summary/` and from there to these run directories.

## AI-use disclosure
Claude Code (Anthropic), an AI coding assistant, was used throughout: to set up the environment, write first drafts of the code and tests, run the experiments and analysis, and draft the proposal, report, slides, narration scripts and study notes. The student chose the project and its scope, made the main decisions recorded in `DECISIONS.md`, reviews all content, and is responsible for it and able to explain every part. All reported numbers come from runs in `results/`.
