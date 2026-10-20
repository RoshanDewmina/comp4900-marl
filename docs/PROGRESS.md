# Progress log

Newest session at the top. "Verified" means checked by running something, not just written.

## 2026-10-20 (session 3, Claude Code from the Mac over `ssh pc`): final project
- [verified] Committed the student number in `docs/proposal.md` and archived the proposal as submitted in `docs/proposal-submitted/` (cec87b5).
- [verified] Pre-registered Phase 6 (H8, H9, sensitivity) in `docs/EXPERIMENT_DESIGN.md`, with new code: `src/freeze_marl/reaction.py` + `scripts/diagnose_reaction.py` (+2 tests, 24 pass), `evaluate.py --probs/--durations`, Phase 6 analysis in `analyze.py` (existing summaries reproduce byte for byte), 11 configs, `scripts/run_phase6.sh` (e539de0, pushed before launch). A smoke run of the reaction script on `h_naive-seed1` printed its numbers before launch (that run's d1 response −0.001).
- **Running:** `scripts/run_phase6.sh` in tmux session `phase6` on the PC since 15:20 (log `results/logs/phase6.log`; per-run logs `results/logs/h_*_{g99,k40,masked,all,lr3,ent}-seed*.log`). About 28 min per condition, 7 conditions + 2 sensitivity pairs + evaluation: expected done around 20:30.
- [verified] H8 diagnostic on the 35 existing headroom runs (before Phase 6 training finished): responses are within about ±0.02 of zero on the ±1 action scale for every condition; the final pipeline re-runs it on all runs.
- [verified] Brightspace (read only): defence = video link + slides, ~30 min, "same rules as the Seminar"; no seminar rule sheet found. RnD folder shows due "Dec 11, 2025" (typo?). Proposal folder showed "Not Submitted" at ~15:45; flagged to the parent session.
- [draft] `docs/report.md` restructured to the required sections; Phase 6 placeholders «P6-…» to fill. `slides/defence-template.html` (28 slides) committed; Phase 6 slides show "pending" until results exist. README updated (deliverables, reproduction incl. Phase 6). Module docstrings point to report sections.
- **Resume steps if interrupted:** `ssh pc`, `tmux attach -t phase6` (or `cd ~/dev/comp4900-marl && tmux new -s phase6 "export PATH=\$HOME/.local/bin:\$PATH; scripts/run_phase6.sh 2>&1 | tee -a results/logs/phase6.log"`; it skips finished runs). Then: write `slides/defence-headlines.json`, fill the «P6» placeholders in `docs/report.md` from `results/summary/{grid_table_phase6.md,comparisons_phase6_count.csv,reaction_summary.csv}`, build `docs/report.pdf` and `slides/defence.html`/`.pdf`, write `script/defence-narration.md`, update the study guide and Q and A prep, number-check, commit, copy to `~/Downloads/comp4900-final/` on the Mac.

## 2026-10-14 (session 2, Claude Code): final-project Phase 4
- Pre-registered the Phase 4 plan (pilot protocol, selection rule, H5, H6) in `docs/EXPERIMENT_DESIGN.md` before any run.
- [verified] Headroom options (`energy_cost`, `payload_max_speed`) and a `progress` metric. 21 tests pass, including one showing that with the options off the scenario matches standard VMAS balance exactly.
- [verified] Pilot (1 seed each). The rule chose energy cost 0.3 (saturation 0.23, freeze cost 13.7%). The speed cap failed, as predicted (`results/summary/pilot_selection.json`).
- Launched `scripts/run_phase4.sh` at 12:42 (log `results/logs/phase4.log`); logged before launch.
- [verified] Also added: `docs/study-guide.md` (concepts → code → self-check questions); evaluation now skips unfinished runs.

### Phase 5 complete and deliverables refreshed (2026-10-14 ~21:00)
- [verified] Oracle diagnostic `h_oracle_freeze` × 5 seeds. H7 not supported: no clear gain over `h_naive` (−0.10 to +0.53), force reaction 0.007 [−0.001, 0.015]. Re-evaluating all 73 runs reproduced every earlier number exactly.
- [verified] Proposal, slides (now 15 slides, including a headroom/oracle slide), narration (2,550 words, about 18.2 min), Q and A prep, study guide and README updated from 3-seed to 5-seed numbers plus the headroom and oracle findings. All mean [CI] values in the proposal (47) and report (45) match `grid_table.md`. No 3-seed numbers remain. 22 tests pass. Slides checked with headless-Chrome screenshots and a DOM overflow check (no overflow on any slide).
- [draft] `docs/report.md`: full final-report draft; structure to adapt once the rubric is published.
- **Not done:** the follow-ups on *why* agents do not react (longer horizon, per-agent credit, longer training freezes); the final 30–40 min defence deck and script (best built after those follow-ups and the rubric); wheel.

### Resumed 2026-10-14 16:52 → Phase 4 complete 19:46
- [verified] All 13 conditions × 5 seeds trained and evaluated (68 runs incl. 3 pilots; `results/eval/grid.csv` has 1,224 rows). The pipeline stopped once at `run_all.sh: Permission denied`: the file had lost its executable bit when I rewrote it from Windows. Fixed on disk and in git (`git update-index --chmod=+x`).
- Outcome (dated amendment in `EXPERIMENT_DESIGN.md`):
  - Standard: H2 and H3 still not supported at 5 seeds.
  - Headroom: freeze training clearly helps (`h_naive` above `h_baseline` in 18/18 cells, 12 clear).
  - H5 not supported; H6 not supported (no reactive force increase). Freeze-trained agents are robust in advance.
- Pre-registered **Phase 5 oracle diagnostic (H7)**: `h_oracle_freeze` sees the fraction of teammates frozen last step. Running via `scripts/run_phase5.sh` (log `results/logs/phase5.log`, about 1 h, attached session).
- Drafted `docs/report.md` (final report; structure to adapt to the rubric; §6.4 pending H7).

### PAUSED 2026-10-14 ~14:36 at the student's request (resolved, kept for the record)
**Complete and committed (44 runs, all with `actor.pt` + `metadata.json`):** 21 standard-balance runs (7 conditions × seeds 0–2), 3 pilots (`pilot_e010`, `pilot_e030`, `pilot_cap`, seed 0), and 20 headroom runs (`h_baseline`, `h_naive`, `h_mean_freeze`, `h_set_freeze` × seeds 1–5).

**Not done:**
- `h_mean_clean` (was 2.3M of 10M frames when paused; stopping the pipeline controller also ended these trainings; the partial run folders are left on disk, not committed, and will be overwritten).
- `h_set_clean` (not started).
- Standard-balance seeds 3–4 for all 7 conditions (not started).
- Full evaluation grid with the new `progress` metric, saturation diagnostic on all runs, analysis, and updating the proposal/slides/report with Phase 4 results.

**Informal early look (NOT final; no intervals; from evaluations written to the gitignored `outputs/early/`; the final grid regenerates these):** In the headroom setting, freezes hurt more than in standard balance. `h_baseline` return goes from 20.71 (p=0) to 16.75 (p=0.05, k=10) to 10.45 (p=0.2, k=20), and fall rate rises from 0.01 to 0.21. Unlike standard balance, freeze training *helps* here: `h_naive` 18.10 vs 16.75 at p=0.05, k=10, with fall rate 0.01 vs 0.09. `h_mean_freeze` is about equal to `h_naive` (18.24). `h_set_freeze` has not been looked at yet. Interpretation pending the full analysis.

**To resume** (in a WSL terminal that stays open, e.g. inside `tmux`):
```bash
cd ~/dev/comp4900-marl
scripts/run_phase4.sh 2>&1 | tee -a results/logs/phase4.log
```
It skips everything already trained, trains `h_mean_clean` and `h_set_clean` (seeds 1–5) and standard seeds 3–4, then evaluates every run, runs the saturation diagnostic and the analysis. About 3.5 h. Then: update the proposal/slides with the Phase 4 results (pre-registered H5/H6 verdicts from `results/summary/comparisons_count.csv` and `saturation_summary.csv`) and draft the final report once the rubric is known.

**Lesson recorded:** killing the top-level shell of a `wsl.exe` session also ends its child trainings (hangup). To pause cleanly, wait for a condition to finish, or start long runs inside `tmux`, which survives that.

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
