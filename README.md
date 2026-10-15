# COMP4900I Project D: freeze events in parameter-sharing MARL

Solo project by Dewmina Silva Pulle for COMP4900I "Multi-agent Aspects of Deep Reinforcement Learning" (Fall 2026, Carleton).

**Question.** A team of 4 agents shares one policy network (full parameter sharing, no communication) and solves the VMAS `balance` task with MAPPO. At random times one random agent "freezes" for k steps: it still observes and decides, but a zero force is applied instead of its action.
1. How does performance change with the freeze probability p and duration k?
2. Can anonymous, non-ordered information about the other agents (a mean, or a DeepSets set encoding) recover performance?

Status and results: see `docs/PROGRESS.md`. Design and pre-registered hypotheses: `docs/EXPERIMENT_DESIGN.md`.

## Deliverables
| What | Where |
|---|---|
| Proposal document | `docs/proposal.md` (PDF: `docs/proposal.pdf` if built) |
| Slide deck (single offline HTML file) | `slides/index.html` (built from `slides/template.html`) |
| Narration script | `script/narration.md` |
| Q and A prep and code walkthrough | `docs/qa-prep.md` |
| Study guide (concepts → code → self-check) | `docs/study-guide.md` |
| Final report (draft) | `docs/report.md` |

Open the deck by double-clicking `slides/index.html`. Keys: Right/Space = next, Left = back, Home/End, T = light/dark, type a number then Enter to jump. `#7` in the URL opens slide 7.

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

Everything, in order (about 7 hours of wall-clock time in total on this machine):
```bash
scripts/run_all.sh                 # standard balance: 7 conditions x seeds 0-4, evaluation, analysis
scripts/run_phase4.sh              # headroom setting (energy cost 0.3): 6 conditions x seeds 1-5, re-evaluation, saturation, analysis
scripts/run_phase5.sh              # oracle diagnostic h_oracle_freeze x seeds 1-5, re-evaluation, saturation, analysis
uv run python scripts/reference_policies.py       # random / VMAS-heuristic scale
uv run python scripts/build_slides.py             # rebuild slides/index.html from results
uv run python scripts/build_pdf.py                # docs/proposal.pdf via headless Chrome
```
The headroom pilot (one seed each of `configs/pilot_*.yaml`) and its selection rule: `scripts/pilot_select.py`; package-speed measurement: `scripts/measure_payload_speed.py`.

Individual steps:
```bash
scripts/train_seeds.sh configs/naive.yaml 0 1 2 3 4                          # seeds in parallel
uv run python -m freeze_marl.evaluate --runs results/runs/*-seed* --out results/eval/grid.csv
uv run python scripts/diagnose_saturation.py results/runs/*-seed*           # force / saturation diagnostic
uv run python scripts/analyze.py                                              # tables + figures
uv run python scripts/narration_stats.py                                      # word count / duration of the script
```

**WSL2 note:** WSL shuts its VM down soon after the last terminal attached to it closes, which kills background (`nohup`) jobs. Keep a WSL terminal open for the whole run (or run inside `tmux` in an open terminal).

Any config value can be overridden from the command line, e.g. `env.freeze_prob=0.1 train.total_frames=600000`.

## Layout
```
configs/            one YAML per training condition
src/freeze_marl/    scenario.py (freeze + observations), mappo.py, networks.py, train.py, evaluate.py, ...
tests/              unit tests
scripts/            pipeline, analysis, reference policies, slide build
results/runs/<run_id>/   config.json, train_log.csv, metadata.json (versions, git commit, time), actor.pt
results/eval/       grid.csv (one row per policy x p x k) + grid.meta.json
results/summary/    grid_summary.csv (seed means, 95% CIs), training_cost.csv, slide_data.json, reference_policies.json
results/logs/       raw training logs
docs/               proposal, experiment design, environment, progress, Q and A prep, figures/
slides/  script/    deck and narration
context/            course facts, project stub, lecture excerpts and transcripts
```
Run IDs are `<condition>-seed<k>` (e.g. `baseline-seed0`). Every number in the proposal, slides and script traces to `results/summary/` and from there to these run directories.

## AI-use disclosure
Claude Code (Anthropic), an AI coding assistant, was used to set up the environment, write first drafts of the code and tests, run the experiments, and draft the proposal, slides, narration script and Q and A notes. The student is responsible for all content, reviews it before submission, and must be able to explain every part. All reported numbers come from runs in `results/`.
