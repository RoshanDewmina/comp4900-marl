# Decisions log

Each entry: date, decision, why, who decided. Add new entries at the top. Do not rewrite history; add a superseding entry instead.

## 2026-10-20 (agent, session 3: final project, run from the Mac over `ssh pc`)
- **Phase 6 scope** (pre-registered in `docs/EXPERIMENT_DESIGN.md` before any run): (a) a local reaction measure by beam position (H8) on all headroom runs; (b) three incentive changes, each on `h_naive` and `h_oracle_freeze`: γ = 0.99, training freezes k = 40 at p = 0.013 (same long-run frozen fraction), and the masked policy loss, plus all three together with oracle input (H9), 5 seeds; (c) a small sensitivity check (lr × 3, entropy 0.01) on `h_naive` and `h_mean_freeze`, 3 seeds. All in the headroom setting, the only one where compensation is physically possible.
- **Difference rewards not run.** A proper one needs a counterfactual simulator step per agent and a per-agent critic (about 5× the simulation cost, effectively a new algorithm). Reported as the main future-work item; the masked loss is the cheap credit-assignment test.
- **Wheel scenario skipped** (optional in the stub; would need its own baseline and grid). Mentioned as future work.
- **Evaluation of new runs goes to separate files** (`results/eval/grid_phase6.csv`, `grid_k40.csv`) instead of re-evaluating all runs; `analyze.py` concatenates them. Re-running the analysis reproduced every existing summary file byte for byte before any new run.
- **Defence format.** Brightspace (read 2026-10-20): submit a video link plus the slides as files; about 30 minutes; "same rules as the Seminar" with the project as the subject. No separate seminar rule sheet or rubric is published (outline: seminars are individual, peer- and lecturer-graded with rubrics still to come). Default: a ~30-minute talk over a 28-slide deck, recorded like the proposal video.
- **Defence deck** reuses the proposal deck's offline, data-driven framework (`slides/defence-template.html` → `slides/defence.html` via `scripts/build_slides.py defence`), so every chart and most numbers on the slides are drawn from `results/summary/` at build time.
- **Report format.** PDF from `docs/report.md` via headless Chrome (`scripts/build_pdf.py`), plus the README, in the required section order (Title, Abstract, Introduction, Background, Model, Experiments, Conclusion) with a report→code traceability table; module docstrings point back to report sections.
- **Spoken script** written in the student's informal voice (contractions, short sentences, small asides), with every number matching `results/summary/`.
- **After the Phase 6 results (evening):** the γ = 0.99 finding (saturation returns, headroom mostly disappears) and the entropy-bonus lead are reported as exploratory, not as answers to pre-registered hypotheses. Not followed up now (the entropy lead would need 5-seed reruns); listed as next steps.
- **Honesty edits after a fresh-context review:** the report, slides and script no longer say "every hypothesis was pre-registered" (H4 and the saturation diagnostic were not); the script says Claude Code drafted the MAPPO code; the report and script say the work started before the proposal was submitted, so the proposal's planned timeline and the git dates differ. The AI-use statements in the final report and deck were not otherwise changed (per the student, via the proposal session).

## 2026-10-14 (agent, session 2: final-project work)
- **Headroom setting by pre-registered pilot**, not by hand. Energy cost 0.3 qualified; the package speed cap failed, as predicted (three agents reach the cap). The main study uses fresh seeds 1–5 so the selection seed is not reused.
- **Five seeds** for every condition in both settings. Standard balance was extended with seeds 3–4.
- **Oracle diagnostic (`h_oracle_freeze`)**: the share of teammates frozen on the previous step. It is anonymous but privileged sensing, so it is reported only as an upper bound, never as a solution to Q2.
- **Proposal refreshed to 5 seeds** and extended with the headroom and oracle findings, so documents and repository data agree.
- **Final defence deck deferred** until the rubric is published and the "why no reaction" follow-ups are done; the report is drafted now.

## 2026-10-13 (agent, implementation session 1)
- **Own small MAPPO instead of BenchMARL.** Why: the freeze hook and the observation variants live in a VMAS scenario subclass, which a hand-written rollout loop can use directly. BenchMARL adds Hydra configs, TorchRL collectors, TensorDicts and loss modules that the student would also have to explain in Q and A. The whole algorithm here is under 200 lines (`src/freeze_marl/mappo.py`). To stay comparable to a standard setup, the hyperparameters copy BenchMARL's tuned VMAS config (gamma 0.9, lambda 0.9, lr 5e-5, 600 envs, 45 epochs, minibatch 4096, 256x256 tanh MLPs, 10M frames). Risk: a bug in our own implementation. Mitigation: unit tests plus a learning-curve check. BenchMARL stays the fallback.
- **4 agents** (BenchMARL's balance setting; the VMAS default is 3). Freezing one of four agents is a 25% loss of team actuators.
- **Synchronised episodes**: every iteration resets all 600 envs and runs 100 steps, with masks after termination. Simpler than auto-reset, and each iteration is exactly 600 complete episodes.
- **Freeze model**: per step, if no freeze is active, start one with probability p on a uniformly random agent for k steps. At most one frozen agent at a time. Frozen means applied control force u = 0; gravity and contacts still act; the observation is unchanged; the agent is not told. Full spec in `docs/EXPERIMENT_DESIGN.md`.
- **Separate RNG for freezes**, so all policies face identical freeze schedules and initial states at evaluation (paired comparisons).
- **Centralised critic input = concatenated local observations**, identical across observation modes, so only the actor's input changes between conditions.
- **Env on CPU, networks on GPU**: VMAS steps faster on the CPU at 600 envs (measured, `docs/ENVIRONMENT.md`).
- **Recovery variants**: (a) mean over other agents of (relative position, velocity); (b) DeepSets sum-pooled set of the same features, rows shuffled each step. Both are anonymous and order-free. Controls are trained without freezes.
- **Training freeze level p=0.05, k=10** (about 34% of steps have a frozen agent).
- **Success rate kept but de-emphasised** (it is 0 for every policy, including VMAS's heuristic). Return stays primary, fall rate is the main secondary metric. Recorded as a dated amendment in the design.
- **Exploratory condition `naive_masked` (H4)** added after `naive` underperformed: frozen agents are excluded from the PPO policy loss during training only. It uses the frozen flag as centralised-training information (like the critic), never as an observation. It is reported separately from the pre-registered results.
- **Proposal PDF via headless Chrome** (`scripts/build_pdf.py`): no pandoc or LaTeX is installed, and installing a large toolchain just for this was not justified.
- **Slides are built from a template** (`scripts/build_slides.py`) so every chart and table on a slide is drawn from `results/summary/*.json`.

## 2026-10-13
- **Project D (freeze), solo, VMAS balance first.** Why: clear measurable question, uses a standard VMAS scenario with a known baseline, narrow scope for a solo student. Decided by the student after options were reviewed.
- **E (blind) is only a stretch; F (LongPacMan) is out of scope for the graded project.** F is a separate for-fun feasibility idea. See `NOTES.md`.
- **Proposal slides are an HTML deck.** The student talks over them in a recorded video of about 15-20 minutes. A word-for-word narration script is also required.
- **Do not wait for TA feedback.** The agent proceeds on the current plan; the student will relay TA/professor feedback and then changes are made and logged in `CHANGES.md`.
- **Compute:** `roshan-pc-1` (WSL2 Ubuntu, RTX 5070 12 GB, uv installed). Work lives in a private GitHub repo and is committed daily (outline recommends daily commits).
- **Student name on all documents:** Dewmina Silva Pulle.
