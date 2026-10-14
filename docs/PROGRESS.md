# Progress log

Newest session at the top. "Verified" means checked by running something, not just written.

## 2026-10-13 (session 1, Claude Code)

### Done
- [verified] Phase 0 environment: uv project, torch 2.11.0+cu128 sees the RTX 5070 (sm_120), VMAS 1.5.2 balance smoke test runs. See `docs/ENVIRONMENT.md`.
- [verified] Freeze scenario, MAPPO, evaluation code; 17 unit tests pass (`uv run pytest -q`).
- [written before results] `docs/EXPERIMENT_DESIGN.md`: metrics, freeze model, grids, pre-registered hypotheses H1-H3. Amendments are dated: success rate is ~0 for every policy; exploratory H4 was added after the naive result and before its runs.
- [verified] Phase 1 baseline: `baseline-seed0..2`, 10M frames each, about 16.4 min per run (3 in parallel). Final evaluation return about 60.
- [verified] Reference policies (`results/summary/reference_policies.json`): random -5.78, VMAS heuristic 11.70 (no freezes).
- [verified, early look] Baseline evaluation grid (`results/summary/grid_table.md`): H1 supported. Return falls from 60.67 (p=0) to 46.62 (p=0.2, k=20). Exploratory: return is linear in the realised frozen fraction (R² = 0.998).
- [verified, early look; final numbers come from the full grid] `naive-seed0..2`: slightly *below* the baseline in every cell inspected (e.g. about 54.4 vs 55.2 at p=0.05, k=10). This goes against H2, which motivated exploratory H4 (`naive_masked`).
- Drafts: `docs/proposal.md` (+ PDF via `scripts/build_pdf.py`), `slides/template.html` → `slides/index.html`, `script/narration.md` (slides 11 and 14 pending), `docs/qa-prep.md`, `README.md`.

### Provenance note
`metadata.json` originally recorded the git commit at the *end* of a run. Fixed in d0b4196, where the commit is captured at the start. The baseline runs record 0ef5ef0 and the naive runs record d0b4196, but both ran the algorithm code first committed in 7654ca5. `git diff 7654ca5 d0b4196 -- src/freeze_marl/{scenario,mappo,networks,env,config}.py` is empty. The masked-loss flag added in 6c5e4e3 defaults to off and leaves the original loss path unchanged.

### Incident (2026-10-13 ~21:38 → found 2026-10-14 11:24)
WSL2 shuts its VM down shortly after the last `wsl.exe` session closes, and that killed the `nohup` background jobs. The three `set_clean` runs died at about 7.9M of 10M frames (no checkpoint is written mid-run), and the chained `naive_masked` queue never started. The 15 finished runs were not affected (each has `actor.pt` and `metadata.json`). Fix: the resumed pipeline runs inside a `wsl.exe` session that stays attached until it finishes. `set_clean` was retrained from scratch, so its partial logs were overwritten. README now warns about this.

### Running (logged before launch)
- 2026-10-14 11:25, resumed (log `results/logs/run_all_resume.log`): retrain `set_clean`, train `naive_masked`, evaluate all 21 runs, saturation diagnostic, analysis. About 50 min.

### Superseded run plan (2026-10-13)
1. `scripts/run_all.sh` (log `results/logs/run_all.log`): trains mean_freeze, set_freeze, mean_clean and set_clean (3 seeds each), then evaluates all runs and analyses. Started 20:13; expected end about 21:50.
2. Chained after it (log `results/logs/queue2.log`): train `naive_masked` (3 seeds), re-evaluate everything into `results/eval/grid.csv`, re-run the analysis. Expected end about 22:20.

### Next
- Fill the recovery results (proposal §8.3–8.4, slide 11, narration slides 11 and 14, summary).
- Final checks: tests, smoke run, deck screenshots, number cross-check between data and documents.

### Blockers / open
- See `QUESTIONS.md`.
