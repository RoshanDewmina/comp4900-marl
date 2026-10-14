# Progress log

Newest session at the top. "Verified" means checked by running something, not just written.

## 2026-10-14 (session 2, Claude Code): final-project Phase 4
- Pre-registered the Phase 4 plan (pilot protocol, selection rule, H5, H6) in `docs/EXPERIMENT_DESIGN.md` before any run.
- [verified] Headroom options (`energy_cost`, `payload_max_speed`) and a `progress` metric. 21 tests pass, including one showing that with the options off the scenario matches standard VMAS balance exactly.
- [verified] Pilot (1 seed each). The rule chose energy cost 0.3 (saturation 0.23, freeze cost 13.7%). The speed cap failed, as predicted (`results/summary/pilot_selection.json`).
- **Running (logged before launch, over 2 h):** `scripts/run_phase4.sh`, log `results/logs/phase4.log`. Trains 6 headroom conditions × seeds 1–5 (30 runs) and the 7 standard conditions × seeds 3–4 (14 runs), then evaluates all runs, runs the saturation diagnostic and the analysis. Estimated 5 h. Runs inside an attached WSL session; keep-awake requested.

## 2026-10-13 → 2026-10-14 (session 1, Claude Code)

### Done (verified)
- **Environment:** uv project; torch 2.11.0+cu128 runs on the RTX 5070 (sm_120); VMAS 1.5.2 balance smoke test passes (`docs/ENVIRONMENT.md`).
- **Code:** freeze scenario, own MAPPO, evaluation, analysis. 17 unit tests pass (`uv run pytest -q`). Final 120k-frame smoke run of the most complex condition (`set_freeze`) passes.
- **Design:** `docs/EXPERIMENT_DESIGN.md`, written before results. Dated amendments: success rate ~0; exploratory H4; saturation diagnostic; outcome of each hypothesis.
- **Runs:** 7 conditions × 3 seeds = 21 runs, 10M frames each, 16–20 min per run with 3 in parallel (`results/summary/training_cost.csv`). Evaluation grid of 21 runs × 18 cells × 1000 episodes (`results/eval/grid.csv`).
- **Results (preliminary, 3 seeds):**
  - H1 supported: baseline return goes 60.67 → 55.20 (p=0.05, k=10) → 46.62 (p=0.2, k=20).
  - H2 not supported: naive is below baseline in 18/18 cells.
  - H3 not supported: mean_freeze and set_freeze are within 0.51 of naive.
  - Exploratory H4 not supported.
  - Exploratory: return is linear in frozen fraction (R² ≥ 0.997 for all conditions).
  - Exploratory: agents are at the force limit ~97–98% of the time even without freezes, a likely reason for no recovery.
  - Controls: mean_clean is better without freezes, and its edge fades under freezes; set_clean is fragile under freezes.
- **Deliverables (first complete version):** `docs/proposal.md` + `docs/proposal.pdf`, `slides/index.html` (14 slides; checked in the browser in light and dark mode, at 1280×720 and phone size; no overflow; no console errors), `script/narration.md` (2,347 spoken words, about 16.8 min at 140 wpm), `docs/qa-prep.md`, `README.md`.
- **Number check:** all 32 "mean [CI]" values in the proposal appear verbatim in `results/summary/grid_table.md`. The other decimals in the proposal and the spoken numbers in the script were checked against `results/summary/*`. Slide charts and tables are drawn from the data at build time.

### Provenance note
`metadata.json` recorded the git commit at the *end* of a run until d0b4196, when it switched to the start. Baseline runs record 0ef5ef0 and naive runs record d0b4196, but both ran the algorithm code from 7654ca5. `git diff 7654ca5 d0b4196 -- src/freeze_marl/{scenario,mappo,networks,env,config}.py` is empty. The masked-loss flag added in 6c5e4e3 defaults to off and leaves the original loss path unchanged.

### Incident (2026-10-13 ~21:38 → found 2026-10-14 11:24)
WSL2 shuts its VM down shortly after the last `wsl.exe` session closes, and that killed the `nohup` background jobs. The three `set_clean` runs died at about 7.9M of 10M frames, and the chained `naive_masked` queue never started. Finished runs were not affected. Both were rerun from scratch on 2026-10-14 inside an attached session (log `results/logs/run_all_resume.log`). README now warns about this.

### Not done / open
- Only 3 seeds (5 planned for the final project).
- No hyperparameter sensitivity check yet.
- The "headroom" variant (package speed cap) is proposed, not implemented.
- Wheel scenario not started.
- The student must review the AI-use statement and all content, and fill `[STUDENT NUMBER]`.

### Next
1. Student review: read `docs/qa-prep.md` next to the code; rehearse with `script/narration.md` over `slides/index.html`.
2. Relay TA/professor feedback → log it in `CHANGES.md`.
3. After the proposal: 5 seeds; headroom variant; direct test of the frozen-fraction pattern.
