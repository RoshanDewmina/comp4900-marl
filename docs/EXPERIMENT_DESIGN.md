# Experiment design (Project D: freeze events)

Written 2026-10-13, **before any full training run was looked at**. Later changes are added as dated amendments at the bottom; the original text is not edited.

## 1. Task
- VMAS `balance` (VMAS 1.5.2), 4 agents, continuous 2-D force actions in [-1, 1] (scaled by the scenario's `u_multiplier` 0.7), episode horizon 100 steps, package mass 5, package starts at a random point on the line. These match BenchMARL's `vmas/balance` task config.
- Reward: the scenario's shared team reward. Each step, every agent gets `100 * (previous package-goal distance - current distance)`, plus `-10` on the step the line or package touches the floor. Summed over an episode, the shaping part telescopes to `100 * (start distance - end distance)`.
- Episode ends early (termination) when the package reaches the goal or the line/package touches the floor. Otherwise it is cut at 100 steps (truncation; the critic bootstraps from the last state).

## 2. Metrics (defined before results)
All evaluation uses **deterministic actions** (the mean of the policy, squashed by tanh).
- **Primary: mean episode return**: the sum of the shared team reward over one episode, averaged over episodes. All agents get the same reward, so this is the team return.
- **Success rate**: fraction of episodes in which the package reaches the goal (VMAS overlap test) before anything touches the floor, within 100 steps.
- **Fall rate**: fraction of episodes ending with the line or package on the floor.
- **Steps to goal**: mean episode length over successful episodes only.
- **Realised frozen fraction**: fraction of an episode's steps on which some agent was frozen. This lets different (p, k) pairs be compared on one axis.

"Frames" in logs are environment steps actually taken in running episodes (steps after an episode has ended are not counted).

## 3. Freeze event model
Implemented in `src/freeze_marl/scenario.py` (`FreezeBalanceScenario`), tested in `tests/test_freeze.py`.
- At every step, in every parallel environment **without an active freeze**, a freeze starts with probability `p` (`freeze_prob`). The frozen agent is chosen uniformly at random from the 4 agents, independently each time, so it is not always the same agent.
- The freeze covers the step on which it starts and lasts `k` steps in total (`freeze_duration`).
- **If a freeze is already active, no new freeze can start**: at most one agent is frozen at any time. A new freeze may start on the very next step after one ends.
- While frozen, the agent still receives its normal observation and its policy still outputs an action (which is recorded for learning), but the **applied action is replaced by zero control force** in `process_action`. Gravity and contact forces still act on the agent. The agent is never told it is frozen.
- Long-run fraction of steps with a frozen agent: `k*p / (k*p + 1 - p)` (a renewal process: on average `(1-p)/p` free steps, then `k` frozen steps). Example: p=0.05, k=10 gives 0.34.
- The freeze schedule uses its own random generator seeded per environment, so it does not depend on the policy or the observation mode. Two policies evaluated with the same seed face **identical initial states and identical freeze events** (common random numbers, which makes comparisons paired).

## 4. Algorithm
MAPPO (Yu et al., 2022), written from scratch in `src/freeze_marl/mappo.py` (see `DECISIONS.md` for why not BenchMARL):
- **Full parameter sharing**: one actor network used by all 4 agents. Decentralised execution: each agent acts only on its own observation. **No communication**.
- Centralised critic (training only): input is the concatenation of the 4 agents' local 16-dim observations. The critic input is the same in every experiment, so only the actor's input changes between conditions.
- Policy: Gaussian over pre-tanh actions with a learned state-independent log-std, squashed by tanh (with the log-probability correction).
- Hyperparameters follow BenchMARL's tuned VMAS configuration: gamma 0.9, GAE lambda 0.9, PPO clip 0.2, entropy coefficient 0, Adam lr 5e-5 (eps 1e-6), gradient-norm clip 5, 600 parallel envs, 45 epochs per batch, minibatches of 4096 env-steps, MLPs 256x256 with tanh, 10M frames per run. Advantages are normalised per batch.

## 5. Conditions
| ID | Actor observation | Trained with freezes? | Purpose |
|---|---|---|---|
| `baseline` | local (16) | no (p=0) | Phase 1 baseline; Phase 2 degradation |
| `naive` | local (16) | yes, p=0.05, k=10 | Phase 2: does simply training with freezes help? |
| `mean_freeze` | local + mean over other agents of (relative position, velocity) (20) | yes, p=0.05, k=10 | Phase 3 recovery, hand-made anonymous feature |
| `set_freeze` | local + set of other agents' (relative position, velocity), shuffled every step, pooled by a DeepSets sum encoder (16 + 3x4) | yes, p=0.05, k=10 | Phase 3 recovery, learned anonymous feature |
| `mean_clean`, `set_clean` | as above | no | Controls: does the extra information help even without freezes? |

"Anonymous and non-ordered": the extra features contain no agent identities. The mean is symmetric in the other agents. For the set, rows are shuffled every step and the network sums a shared per-row embedding, so the output cannot depend on order (tested in `tests/test_mappo.py`).

Training freeze level p=0.05, k=10 was chosen because it freezes an agent about a third of the time: clearly harmful, but not constant.

## 6. Evaluation grid
- p in {0, 0.01, 0.02, 0.05, 0.1, 0.2}; k in {5, 10, 20}.
- For each trained policy and each (p, k): 1000 episodes in one vectorised batch, evaluation seed 2026 (the same for every policy, so the same initial states and freeze events).
- Seeds: at least 3 training seeds per condition (0, 1, 2) for the proposal; 5 for the final report if time allows.
- Aggregation: per seed, the mean over the 1000 episodes; across seeds, the mean of the seed means with a 95% t-interval (n = number of seeds). With 3 seeds these intervals are wide, and every proposal number is labelled preliminary.

## 7. Pre-registered hypotheses
- **H1 (degradation).** For the baseline policy, success rate and return decrease as p increases for every k, and decrease faster for larger k.
- **H2 (naive training).** `naive` has a higher return than `baseline` at the training freeze level (p=0.05, k=10) and above, and a return within about 10% of `baseline` at p=0.
- **H3 (anonymous information).** `mean_freeze` and/or `set_freeze` have a higher return than `naive` at p >= 0.05 (k = 10 and 20), while the controls `mean_clean`/`set_clean` show a smaller gain over `baseline` at p=0 than the freeze-trained versions show over `naive` under freezes. That is, the information helps specifically with freezes.

Reading rule: a difference is called **clear** if the two 95% seed-level intervals do not overlap, **suggestive** if the means differ in the predicted direction but the intervals overlap, and **not supported** otherwise. Negative or null results are reported as they are.

## 8. Threats to validity (tracked)
- Few seeds; RL variance across seeds is large.
- Hyperparameters were tuned by BenchMARL for unmodified balance, not for freezes; a condition could lose only because it needs different tuning.
- The local observation already contains the line's angle and angular velocity, so agents can partly "see" a freeze through its effect on the line. The extra features may add little.
- Absolute positions are in the local observation, so parameter-shared agents can still behave differently by position. That is allowed (it is the standard balance observation) but it is not pure anonymity.
- GPU floating-point non-determinism: reruns with the same seed can differ slightly.
- (Found 2026-10-14) VMAS keeps one global random state shared by all environment instances, so initial states depend on the order in which envs are created and reset. Evaluation is unaffected: each grid cell builds a fresh env with seed 2026 and resets it immediately, so every policy gets the same starts. In training, the training and evaluation envs draw from one shared stream in a fixed order, which is reproducible but not two independent streams.

## Phase 4 (final project): a setting where compensation is possible — written 2026-10-14, before any Phase 4 run

**Why.** In standard balance, agents push at the force limit ~97–98% of the time even without freezes, so a freeze cannot be compensated whatever the agents know. Q2 can only be tested fairly in a setting with force headroom.

**Candidates (pilot).** Both are new scenario options; the standard task is unchanged when they are off.
- `energy_cost` c: the shared team reward gets an extra term `-c * mean_over_agents(|a|^2)`, where `a` is the applied action in [-1, 1] units (zero for a frozen agent). Force now has a price, so the best policy should stop saturating, and pushing harder to cover for a frozen teammate becomes possible at a cost. Pilot values: c = 0.1 and c = 0.3.
- `payload_max_speed` v: VMAS `max_speed` on the beam and the package. Pilot value: 70% of the median package speed of the standard baseline (measured before the pilot). My concern, written down in advance: if three agents can already reach the cap, a freeze costs nothing and the comparison is empty. The pilot checks this.

**Pilot protocol.** For each candidate, train `baseline` (no freezes, local observations), 1 seed, 10M frames. Then measure: (i) the saturation fraction with nobody frozen (`diagnose_saturation.py`); (ii) the drop in **progress** (sum of the shaping reward = 100 × reduction in package-goal distance, so it is comparable across settings) from p=0 to p=0.05, k=10; (iii) progress at p=0.

**Selection rule (fixed now).** Choose the candidate with the lowest saturation fraction among those with saturation < 0.5, a progress drop ≥ 5% at p=0.05, k=10, and progress at p=0 ≥ 50% of the standard baseline's. If none qualifies, report that and fall back to the candidate closest to meeting the rule, labelled as such.

**Main Phase 4 comparison (in the chosen setting).** Conditions `baseline`, `naive`, `mean_freeze`, `set_freeze`, `mean_clean`, `set_clean`, 5 seeds each. Same evaluation grid. Primary metric: return of that setting; secondary: progress, fall rate, saturation.
- **H5.** In the headroom setting, `mean_freeze` and/or `set_freeze` beat `naive` at p ≥ 0.05 (k = 10, 20) by the same reading rule as H1–H3.
- **H6.** In the headroom setting, freeze-trained policies raise unfrozen agents' force when a teammate is frozen (saturation diagnostic: mean |a| for unfrozen agents, teammate frozen vs nobody frozen), and more than `baseline` does.

**Standard balance, extended.** Seeds 3 and 4 are added to all 7 existing conditions, so the standard-balance results use 5 seeds. Same grid and rule.

**Pilot outcome (2026-10-14, `results/summary/pilot_selection.json`).** energy 0.1: saturation 0.93, progress drop 9.5%, 99% of standard progress, does not qualify. **energy 0.3: saturation 0.23, drop 13.7%, 67% of standard, qualifies and is chosen by the rule.** speed cap 0.0488: saturation 0.95, drop 3.5%, 72%, does not qualify (consistent with the concern above: `results/summary/payload_speed.json` shows three agents reach the cap). The main headroom study uses energy cost 0.3, with condition names prefixed `h_`, and **seeds 1–5**. Seed 0 is not reused because the pilot run with seed 0 was used to make the selection.

**Phase 4 outcome (2026-10-14, 5 seeds; `results/summary/comparisons_count.csv`, `saturation_summary.csv`).**
- Standard balance, 5 seeds: unchanged conclusions. `naive` is below `baseline` in 18/18 cells (16 clear); `mean_freeze` and `set_freeze` are not clearly different from `naive` (one cell clearly lower for set). H2 and H3 are still not supported.
- Headroom: `h_naive` is above `h_baseline` in 18/18 cells (12 clear), so freeze training helps when spare force exists. **H5 not supported:** `h_mean_freeze` and `h_set_freeze` vs `h_naive` show no clear difference in any cell. **H6 not supported:** the force increase of unfrozen agents when a teammate is frozen is about 0 (between −0.005 and 0.000) for every headroom policy. Freeze-trained headroom policies instead use more force all the time (0.77 vs 0.73 with nobody frozen) and fall far less (e.g. 0.011 vs 0.092 at p=0.05, k=10), so they are robust in advance rather than reactive.

## Phase 5: oracle upper bound — written 2026-10-14, before any Phase 5 run
**Why.** H5 and H6 failed. Either the anonymous features are too weak a signal to detect a freeze, or agents do not learn to react even when the signal is clear. An upper-bound diagnostic separates the two.
- **Condition `h_oracle_freeze`** (headroom setting, trained with freezes, seeds 1–5): the actor sees its local observation plus **one number: the fraction of the other three agents that were frozen on the previous step**. It carries no identity and no order. It is privileged sensing (a stand-in for "I can see that someone is not pushing"), so it is reported as an **oracle diagnostic, not as a solution to Q2**. The frozen agent itself still gets no flag about itself.
- **H7.** `h_oracle_freeze` beats `h_naive` at p ≥ 0.05 (k = 10, 20), and its unfrozen agents increase their force when a teammate is frozen (force increase above 0, with a 95% interval excluding 0).
- **Reading.** If H7 holds, the anonymous features in H5 were too weak a signal. If H7 fails, information is not the bottleneck: the learning setup (short horizon γ = 0.9, 10-step freezes, shared advantage) does not make reacting worthwhile. Same grid, seeds, rule.

**Phase 5 outcome (2026-10-14, 5 seeds).** H7 not supported: `h_oracle_freeze` minus `h_naive` is between −0.10 and +0.53 return, never clear; the force increase of unfrozen agents is 0.007 [−0.001, 0.015].

## Phase 6: why don't agents react? — written 2026-10-20, before any Phase 6 run or diagnostic was looked at
**Why.** After Phase 5, information is ruled out as the main bottleneck. Two gaps remain. (1) H6 and H7 measured the *pooled* force change of all unfrozen agents. A real reaction could be local and two-sided (the agent next to the frozen one pushes harder, the far one pushes less to keep the beam level), and would then average out. (2) The learning setup may not reward reacting: a short horizon (γ = 0.9), short training freezes (k = 10), and a shared advantage that also credits frozen agents. Phase 6 tests both. Everything is in the headroom setting (energy cost 0.3), where compensation is physically possible.

**6a. Local reaction diagnostic (no training; all existing and new runs).** New script `scripts/diagnose_reaction.py`. Episodes as in the saturation diagnostic (p = 0.05, k = 10, 1000 episodes, seed 2026, deterministic actions). At every step the agents are ranked by x-position along the beam (0 = leftmost). For an unfrozen agent at rank r, its **upward-force response** is its upward action a_y minus the mean a_y of agents at rank r on steps when nobody is frozen (same run). Responses are averaged by the rank distance d = |r − r_frozen| ∈ {1, 2, 3}, and for d = 1 also by the step of the freeze (steps 1–3 vs 4–10). Per run this gives one number per bucket; across seeds, mean and 95% t-interval as before.
- **H8.** In `h_naive` and `h_oracle_freeze`, the upward-force response at d = 1 is positive with a 95% interval excluding 0. If H8 holds, the pooled measure in H6/H7 hid a local reaction and the "robust in advance, not reactive" conclusion must be revised. If it fails, that conclusion stands with the stronger measure.

**6b. Does the learning incentive matter? (new training runs, seeds 1–5).** Each knob is applied to both `h_naive` (no extra information) and `h_oracle_freeze` (oracle information), so that "information becomes useful under this knob" can be read as the oracle-minus-naive gap under the knob, compared with the same gap at default settings.
| Condition | Change from its parent | Tests |
|---|---|---|
| `h_naive_g99`, `h_oracle_g99` | γ = 0.99 (horizon about 100 steps instead of about 10) | short horizon |
| `h_naive_k40`, `h_oracle_k40` | training freezes k = 40, p = 0.013 (same long-run frozen fraction 0.345 as p = 0.05, k = 10) | short freezes |
| `h_naive_masked`, `h_oracle_masked` | frozen agents' samples left out of the policy loss (the H4 flag) | credit to agents that did not act |
| `h_oracle_all` | all three changes together | best case for reacting |
- **H9.** For at least one knob, (i) the oracle variant shows a local reaction (H8 measure, d = 1, interval excluding 0), and (ii) its oracle-minus-naive return gap is clearly positive (reading rule) in at least one cell with p ≥ 0.05, k ∈ {10, 20}. `h_oracle_all` is compared with `h_oracle_freeze` and `h_naive`.
- Returns are comparable across these conditions: evaluation always uses the same headroom reward, undiscounted, whatever γ was used in training.
- **Extra evaluation cells (exploratory):** every headroom run is also evaluated at k = 40 (all p), because the k40 runs were trained there. These cells are reported separately from the pre-registered 18-cell grid.

**6c. Hyperparameter sensitivity (seeds 1–3).** `h_naive` and `h_mean_freeze` retrained with (a) learning rate × 3 (1.5e-4) and (b) entropy coefficient 0.01: `h_naive_lr3`, `h_mean_freeze_lr3`, `h_naive_ent`, `h_mean_freeze_ent`. Question: does the H5 null (no clear difference between `h_mean_freeze` and `h_naive`) survive a different learning rate or more exploration? Descriptive check, three seeds, labelled as such.

**Not done, and why.** A true difference reward (each agent rewarded by "team reward minus team reward had I been frozen") needs a counterfactual simulator step per agent and a per-agent critic: effectively a new algorithm with about 5× the simulation cost. It is left as future work. The masked loss is the cheap credit-assignment test available in the current algorithm.

**Phase 6 outcome (2026-10-20; `results/summary/reaction_summary.csv`, `saturation_summary.csv`, `comparisons_phase6*.csv`, `grid_table_phase6.md`).** Responses are in units of the upward action (for scale, the calm upward push of `h_naive` seed 1 is 0.58–0.87 depending on beam position).
- **H8 not supported.** Neighbour (d = 1) response: `h_naive` +0.0001 [−0.0010, +0.0012]; `h_oracle_freeze` +0.0058 [−0.0038, +0.0153]. No condition from Phases 4–5 shows a neighbour response with an interval above zero. The "robust in advance, not reactive" conclusion stands with the stronger measure.
- **H9 not supported.** Part (i) holds for two knobs: neighbour response above zero for `h_oracle_k40` (+0.0134 [+0.0050, +0.0218]) and `h_oracle_masked` (+0.0075 [+0.0022, +0.0128]), about 1–2% of the normal push. Part (ii) fails for every knob: the oracle-minus-naive gap is never clearly positive at p ≥ 0.05, k ∈ {10, 20} (γ 0.99: clear only at p ≤ 0.02, largest at p = 0, so not freeze-related; k40 and masked: never clear). `h_oracle_all` shows no neighbour reaction (−0.0016 [−0.0063, +0.0032]).
- **Exploratory (not predicted): γ = 0.99 changes the setting.** `h_naive_g99` beats `h_naive` in all 18 cells by 5.57–6.21 (and `h_oracle_g99`, `h_oracle_all` likewise), but its agents push at the force limit on 90% of calm steps (`h_naive` 33%): with a long horizon, paying the energy cost to go faster is worth it, so most of the headroom disappears. The headroom found at γ = 0.9 was partly a product of the short horizon.
- **Exploratory: long training freezes trade calm performance for robustness.** `h_naive_k40` is clearly below `h_naive` without freezes (−0.81) and clearly above under heavy freezes (+0.71 at p = 0.2, k = 20; +1.18 at p = 0.2, k = 40). Masking changes nothing clearly.
- **Sensitivity (3 seeds).** Learning rate × 3: `h_mean_freeze_lr3` vs `h_naive_lr3` −0.32 to +0.13, never clear (H5 null holds). Entropy 0.01: `h_mean_freeze_ent` is clearly above `h_naive_ent` in 4 of 18 cells (+0.73 to +0.96, all at p ≥ 0.05 with k = 5 or 10), suggestive elsewhere. So the H5 null holds under the tuned settings and a higher learning rate, but not fully with more exploration; with 3 seeds this is a lead, not a conclusion. Its neighbour response is +0.0020 [−0.0010, +0.0050], so any gain is not a reaction either.

## Amendments
- **2026-10-13, after the first baseline iterations (before any freeze evaluation).** Success rate is 0 for every policy measured so far: random actions, VMAS's built-in balance heuristic, and the baseline during training. A teleport test confirmed that goal detection works. The reason is the task: on the evaluation seed the package starts 1.54 units from the goal on average (min 0.90, max 2.46) and must overlap a 0.1-unit circle within 100 steps. So **success rate is reported but expected to be uninformative**. Mean return stays the primary metric (unchanged), and **fall rate** is the main secondary metric. Scale for returns on the evaluation seed (`results/summary/reference_policies.json`): random actions -5.78 (seeded; an earlier unseeded run gave -5.96), VMAS heuristic 11.70, upper bound about 100 x (1.54 - 0.10) = 144 if the package reached the goal in every episode. Hypotheses H1-H3 are unchanged.
- **2026-10-13, after evaluating `naive` (before training the condition below). Exploratory hypothesis H4.** `naive` scored slightly *below* `baseline` in every cell inspected so far, against H2. A candidate mechanism: a frozen agent's chosen action is still used in the PPO policy loss, so it is credited or blamed for outcomes it did not cause, which only adds noise. **H4:** a freeze-trained policy whose actor loss **excludes samples from agents that were frozen on that step** (`naive_masked`, flag `train.mask_frozen_in_policy_loss: true`) does at least as well as `baseline` under freezes, and better than `naive`. This uses the frozen flag only inside centralised training (like the critic's extra information); observations and execution are unchanged, so the stub's rules still hold. Same grid, seeds and reading rule as H1-H3. It is reported as **exploratory**, separately from the pre-registered results.
- **2026-10-13, exploratory observations after the baseline, naive, mean_freeze and set_freeze grids (no new runs).**
  (a) The baseline's return across all 18 (p, k) cells is almost exactly linear in the realised frozen fraction (R² = 0.998).
  (b) Actuator saturation diagnostic (`scripts/diagnose_saturation.py`, `results/summary/saturation.json`): with p=0.05, k=10, unfrozen agents push upward at |a_y| > 0.95 on about 97-98% of steps **even when nobody is frozen**, in baseline, naive and set_freeze policies alike. The team therefore has almost no spare upward force with which to compensate for a frozen teammate. This is a candidate explanation for both (a) and the absence of recovery. Total upward force available (4 agents x 0.7) is far above the weight of package plus beam (gravity 0.05 x mass 10 = 0.5), so agents saturate to go **faster** (the reward pays for progress per step), not to hold the load. A lighter package would therefore not create headroom. **Proposed for the final project (not yet run):** a variant where extra force has no value in normal operation, e.g. a speed cap on the package (VMAS entities support `max_speed`) set so that three agents can already reach it. Then repeat the Q2 comparison there, to separate "information is useless" from "compensation is impossible".
- **2026-10-14, outcome of the pre-registered tests (3 seeds; verdicts per cell in `results/summary/comparisons.csv`, counts in `comparisons_count.csv`).** H1 supported (monotone in p and k for the baseline). H2 not supported (`naive` below `baseline` in 18/18 cells, 6 clear). H3 not supported (`mean_freeze` and `set_freeze` within 0.51 of `naive`, no clear difference; controls: `mean_clean` above `baseline` in 17/18 cells, 6 clear, all with p ≤ 0.02; `set_clean` clearly below `baseline` in 8 cells with p ≥ 0.05). Exploratory H4 not supported (`naive_masked` below `naive` in 18/18 cells, none clear).
