# Progress log

Newest session at the top. "Verified" means checked by running something, not just written.

## 2026-10-13 (session 1, Claude Code)

### Done
- [verified] Phase 0 environment: uv project, torch 2.11.0+cu128 sees the RTX 5070 (sm_120), VMAS 1.5.2 balance smoke test runs. See `docs/ENVIRONMENT.md`.
- [verified] Freeze scenario, MAPPO, evaluation code; 16 unit tests pass (`uv run pytest -q`).
- [written before results] `docs/EXPERIMENT_DESIGN.md`: metrics, freeze model, grids, pre-registered hypotheses H1-H3.
- [verified] 300k-frame training smoke run works end to end; evaluation grid runs on the smoke checkpoint.

### Running
- Planned GPU queue, logged before launch (total about 2-2.5 h, each condition about 25 min with 3 seeds in parallel):
  `scripts/run_all.sh` trains baseline, naive, mean_freeze, set_freeze, mean_clean and set_clean (seeds 0, 1, 2; 10M frames each). It then evaluates every run on the p x k grid (1000 episodes per cell) and writes summaries and figures.
  Logs: `results/logs/`. Pipeline log: `results/logs/run_all.log`.

### Next
- Proposal document, slide deck, narration script, Q and A prep, README.
- Fill the deliverables with real numbers once the runs finish.

### Blockers / open
- See `QUESTIONS.md`.
