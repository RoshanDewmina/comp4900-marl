# When a teammate freezes

**A study of how a team of agents that share one policy network, with no communication, copes when one random agent at a time loses control for a few steps, and whether anonymous, order-free information about the team helps it recover.**

COMP4900I Multi-agent Aspects of Deep Reinforcement Learning, Fall 2026 · Project D · Final report (RnD)

Dewmina Silva Pulle · Student number 101265380 · Solo project

Code and data: <https://github.com/RoshanDewmina/comp4900-marl> (the README explains how to reproduce every experiment; §6 of this report maps every section to the code and result files).

---

## Abstract

A common recipe for robot swarms is to train one policy network that every agent runs on its own sensor readings (full parameter sharing), with no communication between agents. Real robots, however, fail for short periods: a motor stalls or a controller restarts. I study this with a *freeze event* on the VMAS *balance* task: at random times one random agent's chosen actions stop being applied for k steps, while it keeps observing and deciding, and nobody is told. I trained my own implementation of MAPPO with 4 agents: 25 training conditions with 5 seeds each (3 for a small sensitivity check), in the standard task and in a "headroom" variant chosen by a pre-registered rule, and then follow-up experiments on why the agents never react to a frozen teammate.

- **Q1 (degradation):** return falls smoothly as freezes get more frequent (p) and longer (k), and is almost exactly linear in the fraction of time some agent is frozen (R² = 0.998 for the baseline).
- **Q2 (recovery), standard task:** neither training with freezes nor anonymous team information (a mean over teammates, or a DeepSets set encoding) recovers performance. A diagnostic explains why: the agents already push at their force limit about 98% of the time, so there is no spare force to cover for a frozen teammate.
- **Q2, headroom variant** (a small energy cost on force): training with freezes clearly helps (higher return in 18/18 test settings, 12 clearly; far fewer falls), but anonymous team information adds nothing on top. The freeze-trained team is *robust in advance* (a stronger default push), not reactive.
- **Why no reaction:** even an oracle input that says how many teammates are frozen does not produce a useful reaction. Measured agent by agent along the beam, there is still none. Longer training freezes or a cleaner credit signal, together with the oracle input, produce a small but measurable push-back by the neighbour of a frozen agent (about 1–2% of its normal push) that does not improve return. A longer horizon (γ = 0.99) raises return in every setting, but by pushing at the force limit again, which removes most of the spare force.
- **One lead:** in a small sensitivity check (3 seeds), with an entropy bonus the mean input was clearly better than plain freeze training in 4 of 18 settings.

Most of the value of the project is in this chain of negative results and the diagnostics that explain them. H1–H3 and H5–H9 were written down before their experiments; H4 and the saturation diagnostic came after I saw results and are labelled exploratory.

---

## 1. Introduction

**The problem.** Parameter sharing trains one policy network that all agents use, each on its own observation. It pools experience and scales to many agents [1, 8]. It also assumes that agents are interchangeable. In Lecture 9 this was put as "naive parameter sharing assumes strongly homogeneous agents". A freeze breaks that assumption for a while: one agent still thinks and acts like the others, but its actions do nothing. The project stub (Project D) asks:

- **Q1.** How does performance change as a function of the freeze probability p (and the freeze duration k)?
- **Q2.** Can the algorithm be modified to recover performance, if each agent may also observe information about the others that is **anonymous** (no identities) and **non-ordered** (swapping two teammates changes nothing)?

These are the two questions of my submitted proposal (`docs/proposal-submitted/`). The proposal describes the plan; in practice I had started early, so the baseline, the freeze model and the first experiments already existed when it was submitted on 2026-10-20 (the dates are in the git history and `docs/PROGRESS.md`). The proposal also named a backup plan for the case where nothing helps: find out why (for example, agents may already push at full force), test a version with spare capacity, and try longer freezes during training. That backup plan turned out to be the main story of the project.

**What I did.**

1. A precise, unit-tested freeze model inside VMAS (§3.1).
2. My own small MAPPO (one file of under 200 lines) with BenchMARL's tuned settings (§3.2).
3. A degradation study over a 6 × 3 grid of (p, k), 1000 evaluation episodes per cell and 5 training seeds per condition (§4.2).
4. Two anonymous recovery inputs, mean and DeepSets, each trained with and without freezes (§4.3).
5. When nothing recovered: a saturation diagnostic, a "headroom" variant chosen by a rule fixed before the pilot, an oracle upper bound, a local reaction measure, and incentive follow-ups (longer horizon, longer training freezes, a credit-assignment change), plus a small hyperparameter check (§4.4–4.7).

**How I worked.** I treated the project like a small pre-registered study. Before each phase, the hypotheses, metrics and the rule for reading the results were written into `docs/EXPERIMENT_DESIGN.md` and committed before running anything. When results forced a change, a dated amendment was added instead of editing the plan, and ideas that came from looking at results are labelled exploratory. Every number in this report is generated by `scripts/analyze.py` from logged runs, and each run directory records its config, versions and git commit. §5.2 lists what went wrong along the way.

---

## 2. Background

**VMAS balance [2].** VMAS is a vectorised 2-D physics simulator for multi-robot learning; it runs hundreds of environments in parallel as PyTorch tensors. In *balance*, 4 agents start under a horizontal beam (the "line") with a package on top, and must carry the package to a goal above them under gravity. Each agent observes 16 numbers: its own position and velocity, its position relative to the package and to the beam, the package's position relative to the goal, the package's and beam's velocities, and the beam's angle and angular velocity. Actions are continuous 2-D forces in [−1, 1] (scaled by 0.7). All agents get the same reward each step: 100 × the decrease in package-to-goal distance, and −10 if the beam or package touches the floor, which ends the episode. Episodes last at most 100 steps.

**Parameter sharing and CTDE.** With full parameter sharing all agents run one network with the same weights [8]. Agents can still act differently, because their observations differ. Centralised training with decentralised execution (CTDE) [1] lets a learner use extra information while training (for example a critic that sees every agent), as long as each agent acts only on its own observation at execution time.

**PPO and MAPPO.** PPO [5] is an on-policy actor-critic method. It collects a batch with the current policy, then takes several gradient steps that increase the probability of actions with a positive advantage. The probability ratio between the new and old policy is clipped to [1 − ε, 1 + ε], so one batch cannot move the policy too far. Advantages are estimated with GAE [6], which mixes one-step temporal-difference errors with weights (γλ)ⁱ. MAPPO [4] applies PPO to cooperative teams: a shared actor on local observations and a centralised critic. It is a strong standard baseline for VMAS tasks, and BenchMARL [3] provides tuned settings for it.

**Permutation-invariant inputs (DeepSets) [7].** A function of a set that does not depend on the order of its elements can be written as ρ(Σⱼ φ(xⱼ)): the same small network φ is applied to each element, the results are summed, and another network ρ reads the sum. The mean is the simplest such function. Both match the stub's "anonymous and non-ordered" requirement.

**Credit assignment.** With a shared team reward, every agent gets the same learning signal, whatever its own contribution was. Difference rewards [9] and counterfactual baselines such as COMA [10] give each agent a signal about its own contribution. I use a much cheaper credit change in §4.6 and leave the counterfactual methods as future work.

---

## 3. Model

### 3.1 The freeze event
Implemented in `src/freeze_marl/scenario.py` (`FreezeBalanceScenario`, a subclass of VMAS's balance scenario):

- At every step, in every parallel environment where no freeze is active, a freeze starts with probability p on an agent drawn uniformly at random. It covers that step and lasts k steps in total.
- **At most one agent is frozen at a time.** The stub says "one random agent loses control"; the rule for overlapping freezes was my choice.
- While frozen, the agent gets its normal observation and the shared policy still outputs an action (which is stored for learning), but VMAS's `process_action` hook replaces the applied force with zero. Gravity and contacts still act on it. Nobody is told who is frozen.
- In the long run the fraction of steps with a frozen agent is kp / (kp + 1 − p) (on average (1 − p)/p free steps, then k frozen ones). For p = 0.05, k = 10 that is 0.34.
- Freezes use their own random generator, seeded per environment, so every policy evaluated with the same seed meets the same initial states and the same freezes. Comparisons between policies are therefore paired.

Unit tests (`tests/test_freeze.py`) check that a frozen agent's applied force is exactly zero, its observation is unchanged, at most one agent is frozen, a freeze lasts exactly k steps, all four agents are frozen about equally often, and the frozen fraction matches the formula.

### 3.2 The learner: MAPPO with full parameter sharing
`src/freeze_marl/mappo.py` (rollout, GAE, PPO update) and `src/freeze_marl/networks.py` (actor and critic):

- **One shared actor** (MLP 256-256, tanh) outputs the mean of a Gaussian over pre-tanh actions, with a learned standard deviation. Actions are squashed with tanh, with the matching log-probability correction. Evaluation uses the deterministic action tanh(mean).
- **One centralised critic** reads the concatenation of the 4 agents' local observations (64 numbers). It is identical in every condition, so only the actor's input changes between conditions.
- **Settings copied from BenchMARL's VMAS configuration:** γ = 0.9, λ = 0.9, clip 0.2, learning rate 5e-5, 600 parallel environments, 45 epochs per batch, minibatches of 4096 environment steps, 10M frames per run, no entropy bonus.
- Every iteration resets all 600 environments and runs 100 steps, so one batch is exactly 600 complete episodes; steps after an episode ends are masked out.
- Environments run on the CPU and networks on the GPU, because VMAS was faster on the CPU at this size (`docs/ENVIRONMENT.md`).

**Why my own MAPPO and not BenchMARL.** The freeze and the observation variants are a small scenario subclass that my own rollout loop can use directly, and I need to explain every line of the learner in Q and A. BenchMARL would add Hydra configs, TorchRL collectors and TensorDicts on top. The risk of my own implementation is a bug. I reduced it with unit tests (GAE against a hand computation, the tanh log-probability, permutation invariance) and by checking that learning curves rise smoothly on every seed (`docs/figures/learning_curves.png`).

### 3.3 Anonymous, order-free team information (Q2)
For each agent, the per-teammate features are (relative position, velocity) of each of the other three agents (`scenario.py: other_agent_features`).

- **mean:** the mean of the three rows, 4 extra numbers.
- **set (DeepSets):** the three rows, shuffled every step, are fed through a shared network φ (embedding size 64) and summed, and the sum joins the actor's input (`networks.py`).

Neither contains an identity, and the order cannot matter (unit-tested in `tests/test_mappo.py`). Conditions ending in `_freeze` are trained with freezes at p = 0.05, k = 10. Conditions ending in `_clean` are controls trained without freezes, which tell whether the information helps in general or specifically against freezes.

### 3.4 Variants added when nothing recovered

- **Headroom setting** (`energy_cost` option): the shared reward gets an extra term −0.3 × mean over agents of ‖a‖², where a is the applied action. Force now has a price, so a good policy should not push at the limit all the time, and pushing harder to cover for a frozen teammate becomes possible. Condition names get the prefix `h_`. With the option off, the scenario matches standard VMAS balance exactly (unit-tested).
- **Oracle diagnostic** (`obs_mode: frozen_fraction`): the actor also sees one number, the fraction of the *other* agents frozen on the previous step. It is anonymous and order-free, but it is privileged sensing, so I report it only as an upper bound on what information could do, never as an answer to Q2.
- **Masked policy loss** (`train.mask_frozen_in_policy_loss`): frozen agents' samples are left out of the PPO policy loss, because they did not cause the outcome. It uses the frozen flag only inside centralised training (like the critic); observations and execution are unchanged.

---

## 4. Experiments

### 4.1 Protocol and baselines

- **Pre-registration.** Metrics, the reading rule and hypotheses H1–H3 and H5–H9 were written into `docs/EXPERIMENT_DESIGN.md` before the experiments they concern, with dated amendments for every change. H4, the saturation diagnostic and the frozen-fraction pattern came after seeing results and are labelled exploratory. Standard balance first ran with 3 seeds and was extended to 5, as the original design planned ("5 for the final report"); the conclusions did not change.
- **Evaluation grid.** p ∈ {0, 0.01, 0.02, 0.05, 0.1, 0.2} × k ∈ {5, 10, 20}: 18 cells, 1000 episodes per cell, deterministic actions, evaluation seed 2026 for every policy.
- **Metrics.** Primary: mean episode return. Secondary: fall rate, and "progress" (the return without the floor penalty and energy terms, i.e. 100 × distance gained). Success rate (reaching the goal) is 0 for *every* policy, including VMAS's own heuristic, because the goal starts 1.54 units away on average and must be overlapped within 100 steps; I checked with a teleport test that goal detection works.
- **Statistics.** Each training seed contributes one number per cell (its 1000-episode mean). Across the 5 seeds I report the mean and a 95% t-interval. **Reading rule:** a difference is *clear* if the two intervals do not overlap, *suggestive* if the means differ but the intervals overlap.
- **Baselines.** Random actions score −5.77 and VMAS's built-in heuristic 11.70 without freezes (`results/summary/reference_policies.json`). Within the study, `baseline` (no freezes in training, local observations only) is the reference for Q1, and `naive` (trained with freezes, local observations only) is the reference for Q2.
- **Compute.** 120 training runs of 10M frames (25 conditions plus 3 pilot runs), 11.8–32.8 minutes each with 2–6 in parallel on one RTX 5070 and a Ryzen 7 9800X3D, about 48 run-hours in total (`results/summary/training_cost.csv`).

| Phase | Setting | Conditions (5 seeds each unless noted) |
|---|---|---|
| 1–3 | standard balance | `baseline`, `naive`, `mean_freeze`, `set_freeze`, `mean_clean`, `set_clean`; exploratory `naive_masked` |
| 4 | headroom (energy cost 0.3) | `h_baseline`, `h_naive`, `h_mean_freeze`, `h_set_freeze`, `h_mean_clean`, `h_set_clean` |
| 5 | headroom | `h_oracle_freeze` (oracle diagnostic) |
| 6 | headroom | `h_naive_g99`, `h_oracle_g99`, `h_naive_k40`, `h_oracle_k40`, `h_naive_masked`, `h_oracle_masked`, `h_oracle_all`; sensitivity `h_naive_lr3`, `h_mean_freeze_lr3`, `h_naive_ent`, `h_mean_freeze_ent` (3 seeds) |

![Learning curves, standard balance](figures/learning_curves.png)

*Figure 1. Training curves in standard balance (thin: seeds; thick: mean). Each run is evaluated under its own training freeze setting, so levels are not comparable across groups. Every seed learns smoothly.*

### 4.2 Q1: how much do freezes hurt?
Without freezes the baseline scores 60.88 [60.48, 61.29], against −5.77 for random actions and 11.70 for VMAS's heuristic. Under freezes it falls to 55.35 [55.08, 55.63] at p = 0.05, k = 10 (−9%) and to 46.89 [46.34, 47.45] at p = 0.2, k = 20 (−23%). Return decreases with p for every k, and faster for larger k: **H1 supported**.

![Baseline under freezes](figures/baseline_by_k.png)

*Figure 2. Left: baseline return against freeze probability, one line per freeze duration (bands: 95% interval over 5 seeds). Right: the same 18 cells against the realised fraction of steps with a frozen agent.*

**Exploratory finding.** Across all 18 cells, return is almost exactly a straight line in the realised frozen fraction f: for the baseline, return ≈ 60.92 − 17.22 f (R² = 0.998), and every condition from Phases 1–5 has R² ≥ 0.990 (the Phase 6 runs: ≥ 0.986; `results/summary/frozen_fraction_fit.json`). So what matters is the total time a teammate is frozen, not how it is split into many short or few long freezes. In standard balance the fall rate stays at or below 0.043 in every cell: freezes slow the package down rather than drop it.

### 4.3 Q2 in standard balance: does anything recover?

| Condition | p = 0 | p = 0.05, k = 10 | p = 0.2, k = 20 |
|---|---|---|---|
| `baseline` | 60.88 [60.48, 61.29] | 55.35 [55.08, 55.63] | 46.89 [46.34, 47.45] |
| `naive` | 59.85 [59.48, 60.23] | 54.40 [54.19, 54.61] | 46.08 [45.83, 46.32] |
| `mean_freeze` | 59.95 [59.62, 60.27] | 54.38 [54.11, 54.66] | 45.97 [45.61, 46.34] |
| `set_freeze` | 59.91 [59.45, 60.37] | 54.47 [54.25, 54.68] | 45.52 [45.23, 45.81] |
| `mean_clean` | 62.02 [61.73, 62.32] | 55.47 [55.25, 55.69] | 46.73 [46.35, 47.11] |
| `set_clean` | 61.20 [60.77, 61.62] | 53.79 [53.60, 53.99] | 43.58 [43.11, 44.05] |
| `naive_masked` | 59.49 [58.97, 60.01] | 54.14 [53.78, 54.50] | 45.97 [45.67, 46.27] |

*Table 1. Return, mean [95% interval] over 5 seeds, at three of the 18 cells. All cells: `results/summary/grid_table.md`.*

- **H2 not supported.** Training with freezes (`naive`) is *below* `baseline` in all 18 cells (16 clearly).
- **H3 not supported.** `mean_freeze` and `set_freeze` differ from `naive` by −0.56 to +0.23, never clearly higher.
- **H4 (exploratory) not supported.** Masking frozen agents out of the policy loss does not help: `naive_masked` is below `naive` in all 18 cells, none clearly.
- **No-freeze check (asked for in the proposal).** Without freezes, `naive`, `mean_freeze` and `set_freeze` score 59.85–59.95 against the baseline's 60.88 (clearly lower), so training with freezes costs about one point of return when nothing goes wrong. The mean input trained without freezes is the only one clearly better at p = 0.
- **Controls.** `mean_clean` is clearly above `baseline` without freezes and under light freezes (9 cells, all with p ≤ 0.05), but its edge fades under heavier freezes. `set_clean` is clearly *below* `baseline` in 11 cells with p ≥ 0.02: a team encoding learned without freezes seems to rely on teammates in a way that breaks when one stops responding.

![Standard balance: return vs p](figures/return_vs_p.png)

*Figure 3. Standard balance: return against p for each freeze duration, main conditions (bands: 95% intervals).*

**Why nothing recovers: the agents are already at full force.** I measured how hard unfrozen agents push (`scripts/diagnose_saturation.py`). With nobody frozen, they push upward at more than 95% of their limit on 97–98% of steps, in every standard-balance policy (`results/summary/saturation_summary.csv`). The four agents together can push far more than the weight of the beam and package (4 × 0.7 against 0.05 × 10 = 0.5), so they are not straining to hold the load; they saturate to move faster, because the reward pays for progress per step. With every actuator already at its limit, no input can make the others push harder for a frozen teammate. This is a property of the task, not a failure of the learning method.

### 4.4 Q2 with spare force: the headroom setting
**How the setting was chosen.** Following the backup plan, I needed a variant where extra force is possible but not always worth it. Two kinds of candidate (three pilot values) and a selection rule were written down before the pilot: choose the candidate with the lowest saturation among those with saturation below 0.5, a progress drop of at least 5% at p = 0.05, k = 10, and progress without freezes of at least 50% of standard balance (`docs/EXPERIMENT_DESIGN.md`, Phase 4).

| Candidate (1 seed each) | Saturation | Progress drop at p = 0.05, k = 10 | Progress vs standard | Qualifies |
|---|---|---|---|---|
| energy cost 0.1 | 0.93 | 9.5% | 99% | no |
| **energy cost 0.3** | **0.23** | **13.7%** | **67%** | **yes (chosen)** |
| package speed cap 0.0488 | 0.95 | 3.5% | 72% | no |

*Table 2. Pilot (`results/summary/pilot_selection.json`).* The speed cap failed as I had predicted in writing beforehand: three agents can already reach the capped speed (`results/summary/payload_speed.json`), so a freeze barely matters there. The main headroom study used fresh seeds 1–5, because seed 0 had been used to choose the setting.

| Condition | p = 0 | p = 0.05, k = 10 | p = 0.2, k = 20 | fall rate at p = 0.05, k = 10 |
|---|---|---|---|---|
| `h_baseline` | 20.71 [20.16, 21.26] | 16.75 [16.22, 17.28] | 10.45 [9.95, 10.96] | 0.092 |
| `h_naive` | 21.26 [20.98, 21.55] | 18.10 [17.91, 18.29] | 12.12 [11.78, 12.46] | 0.011 |
| `h_mean_freeze` | 21.46 [21.09, 21.84] | 18.24 [17.86, 18.61] | 12.03 [11.68, 12.37] | 0.020 |
| `h_set_freeze` | 21.22 [20.88, 21.57] | 18.21 [17.91, 18.50] | 12.51 [11.96, 13.06] | 0.015 |
| `h_mean_clean` | 20.89 [19.96, 21.83] | 15.43 [13.32, 17.54] | 9.34 [8.29, 10.39] | 0.206 |
| `h_set_clean` | 21.13 [20.71, 21.55] | 15.59 [14.15, 17.03] | 9.99 [8.95, 11.03] | 0.187 |
| `h_oracle_freeze` | 21.21 [20.82, 21.60] | 18.06 [17.84, 18.27] | 12.65 [12.37, 12.93] | 0.011 |

*Table 3. Headroom setting, return mean [95% interval] over 5 seeds. Returns include the energy cost, so they are not comparable with standard balance.*

With spare force, freezes hurt more (−19% at p = 0.05, k = 10 and −50% at p = 0.2, k = 20 for `h_baseline`) and now cause falls.

- **Freeze training helps here.** `h_naive` beats `h_baseline` in all 18 cells, by 0.55 to 1.97 (12 clearly), and falls far less (0.011 vs 0.092 at the training level).
- **H5 not supported.** `h_mean_freeze` and `h_set_freeze` differ from `h_naive` by −0.18 to +0.39, never clearly.
- The clean controls are again the most fragile under freezes (fall rates around 0.2).

![Headroom: return vs p](figures/headroom_return_vs_p.png)

*Figure 4. Headroom setting: return against p for each freeze duration.*

### 4.5 Does the team react to a frozen teammate?
**Pooled force response (H6).** I compared the force of unfrozen agents on steps when a teammate is frozen with steps when nobody is. In every Phase 4 headroom policy the change is about zero (between −0.005 and +0.001): **H6 not supported.** What freeze training changes is the *default*: with nobody frozen, `h_naive` pushes harder than `h_baseline` all the time (mean force 0.77 vs 0.73; saturation 0.33 vs 0.22), and falls far less. The freeze-trained team is **robust in advance**, not reactive.

**Oracle upper bound (H7).** `h_oracle_freeze` is told the fraction of teammates frozen on the previous step. Against `h_naive` its return differs by −0.10 to +0.53, never clearly; at the harshest setting it is suggestively higher (12.65 vs 12.12). Its unfrozen agents raise their force by 0.007 [−0.001, 0.015] when a teammate is frozen; the interval includes zero. **H7 not supported:** even with an explicit, clean signal the agents do not measurably react. So the anonymous features of H5 did not fail only because their signal was weak.

**Local reaction (H8, Phase 6a).** A pooled average could hide a two-sided reaction: the agent next to the frozen one pushes harder while the far one eases off to keep the beam level. So I ranked the agents along the beam at every step and compared each unfrozen agent's upward push with what an agent at the same place along the beam does when nobody is frozen (`src/freeze_marl/reaction.py`).

**H8 not supported.** The neighbour of a frozen agent changes its upward push by +0.0001 [−0.0010, +0.0012] in `h_naive` and +0.0058 [−0.0038, +0.0153] in `h_oracle_freeze`. For scale, a calm agent's upward push is about 0.5–0.9 depending on its place on the beam (0.58–0.87 for `h_naive` seed 1). None of the Phase 4–5 conditions shows a neighbour response with an interval above zero. The pooled measure did not hide a local reaction, and the "robust in advance, not reactive" conclusion stands.

![Local reaction](figures/phase6_reaction.png)

*Figure 5. Change in upward push of unfrozen agents while a teammate is frozen, by distance along the beam from the frozen agent (95% intervals over seeds; headroom setting, p = 0.05, k = 10).*

### 4.6 Is the learning incentive the bottleneck? (H9, Phase 6b)
If information is not the problem, perhaps the learning problem does not reward reacting. I tested three changes, each applied to both `h_naive` (no extra information) and `h_oracle_freeze` (oracle information). Information "becomes useful" under a change if the oracle-minus-naive gap grows.

- **Longer horizon:** γ = 0.99 instead of 0.9 (an effective horizon of about 100 steps instead of about 10).
- **Longer training freezes:** k = 40 at p = 0.013, which keeps the same long-run frozen fraction (0.345) as p = 0.05, k = 10, so reacting pays off for longer each time.
- **Credit:** frozen agents left out of the policy loss.
- **All three together** with oracle input (`h_oracle_all`), the best case for reacting.

| Condition | p = 0.05, k = 10 | p = 0.2, k = 20 | neighbour response | at force limit |
|---|---|---|---|---|
| `h_naive` | 18.10 [17.91, 18.29] | 12.12 [11.78, 12.46] | +0.0001 [−0.0010, +0.0012] | 0.330 |
| `h_oracle_freeze` | 18.06 [17.84, 18.27] | 12.65 [12.37, 12.93] | +0.0058 [−0.0038, +0.0153] | 0.360 |
| `h_naive_g99` | 23.96 [23.90, 24.02] | 18.26 [18.06, 18.45] | +0.0035 [+0.0029, +0.0042] | 0.905 |
| `h_oracle_g99` | 24.17 [23.89, 24.46] | 18.44 [18.12, 18.76] | +0.0034 [−0.0006, +0.0074] | 0.900 |
| `h_naive_k40` | 17.52 [17.20, 17.84] | 12.83 [12.51, 13.14] | +0.0032 [+0.0015, +0.0049] | 0.345 |
| `h_oracle_k40` | 17.72 [17.31, 18.12] | 12.89 [12.58, 13.21] | +0.0134 [+0.0050, +0.0218] | 0.335 |
| `h_naive_masked` | 18.07 [17.75, 18.39] | 12.44 [11.80, 13.08] | +0.0001 [−0.0006, +0.0009] | 0.352 |
| `h_oracle_masked` | 17.73 [17.38, 18.09] | 12.51 [11.98, 13.04] | +0.0075 [+0.0022, +0.0128] | 0.322 |
| `h_oracle_all` | 24.19 [23.91, 24.47] | 18.48 [18.19, 18.77] | −0.0016 [−0.0063, +0.0032] | 0.951 |

*Table 4. Phase 6, headroom setting, 5 seeds: return at two cells, the neighbour's upward-force response (H8 measure, p = 0.05, k = 10), and the fraction of calm steps at the upward force limit. All cells: `results/summary/grid_table_phase6.md`.*

- **H9 not supported.** Part (i) holds for two knobs: with longer training freezes or the masked loss, the oracle agents' neighbours push back measurably (+0.0134 and +0.0075, intervals above zero), about 1–2% of their normal push. But part (ii) fails for every knob: the oracle-minus-naive return gap is never clearly positive at p ≥ 0.05 with k = 10 or 20. With γ = 0.99 it is clearly positive only at p ≤ 0.02, and largest (+0.55) with no freezes at all, so it is not about freezes. Even without extra input, γ = 0.99 and k40 produce a tiny neighbour response (+0.0035, +0.0032). So the incentives do shape a reaction, but it stays far too small to matter.
- **Exploratory, not predicted: a longer horizon removes the headroom.** γ = 0.99 raises return by 5.57 to 6.21 in all 18 cells (`h_naive_g99` vs `h_naive`, all clear), with almost no falls. But its agents push at the force limit on 90% of calm steps, against 33% at γ = 0.9. Looking about 100 steps ahead, paying the energy cost to move faster is worth it, so the team saturates again, as in standard balance. Part of the spare force I found at γ = 0.9 was a product of the short horizon.
- **Long training freezes trade calm performance for robustness** (exploratory): `h_naive_k40` is clearly worse than `h_naive` with no freezes (−0.81) and clearly better under heavy freezes (+0.71 at p = 0.2, k = 20, and +1.18 at p = 0.2, k = 40 in the extra k = 40 cells, which are exploratory).
- **The masked loss changes nothing clearly**, with or without the oracle input.
- **All three changes together** (`h_oracle_all`) behave like γ = 0.99 alone: much higher return, force limit on 95% of calm steps, and no neighbour reaction.

![Incentive follow-ups](figures/phase6_knobs_k20.png)

*Figure 6. Headroom setting evaluated at k = 20: naive (no extra input) against oracle input under each training change (bands: 95% intervals over 5 seeds).*

### 4.7 Sensitivity to the learning rate and exploration
The hyperparameters were tuned by BenchMARL for unmodified balance, not for freezes, so a recovery method could lose only because it needs different settings. I retrained `h_naive` and `h_mean_freeze` with a 3× learning rate and with an entropy bonus of 0.01 (3 seeds each).

- **Learning rate × 3:** `h_naive_lr3` is within −0.36 to +0.19 of `h_naive`, and the mean input is within −0.32 to +0.13 of naive, never clearly different. The H5 null holds.
- **Entropy bonus 0.01:** more exploration helps plain freeze training a little (`h_naive_ent` above `h_naive` in all 18 cells, 4 clearly). Here the mean input *is* clearly better than naive in 4 of 18 cells (+0.73 to +0.96, all at p ≥ 0.05 with k = 5 or 10) and suggestively better in the rest. Its neighbour response is +0.0020 [−0.0010, +0.0050], so the gain is again not a reaction.
- **Reading.** With 3 seeds this is a lead, not a conclusion, and it was not part of a pre-registered hypothesis. It suggests the "team information adds nothing" result holds for the tuned settings but may depend on how much the policy explores. Rerunning it with 5 seeds is the cheapest next experiment.

![Sensitivity](figures/sensitivity_return_vs_p.png)

*Figure 7. Headroom setting at k = 10: naive vs mean input under the default settings (5 seeds), a 3× learning rate and an entropy bonus (3 seeds each).*

---

## 5. Conclusion

### 5.1 Answers and successes

- **Q1.** A shared-parameter, communication-free team degrades gracefully and predictably: return is almost exactly linear in the time a teammate is frozen. Longer freezes hurt more only because they freeze someone for longer in total.
- **Q2.** In the standard task nothing recovers, because the team has no spare force: a property of the task that a simple diagnostic revealed. With spare force, training with freezes recovers part of the loss by making the team sturdier in advance. Anonymous information about teammates, whether a mean, a learned DeepSets encoding or even an oracle count, adds nothing measurable at the tuned settings (one lead: with an entropy bonus, the mean input helped in 4 of 18 cells, 3 seeds).
- **Why.** The agents never learn a useful reaction to a frozen teammate. This holds agent by agent along the beam, and under a longer horizon, longer training freezes and a credit-assignment change. Some of these produce a measurable but tiny push-back (1–2% of the normal push) that does not change return. A longer horizon mainly makes the agents push harder all the time, which brings back the saturation of the standard task.
- **What worked well in the process:** pre-registration kept me honest when results went against my hypotheses (H2–H9 were all not supported, and they are reported as such). Paired evaluation (identical freezes for every policy) and 5 seeds made small differences readable. The diagnostics turned "nothing works" into "here is why".

### 5.2 Failures and difficulties

- **My first hypotheses were wrong.** I expected freeze training (H2) and team information (H3) to help. Neither did, and the reason (saturation) only became clear from a diagnostic I added afterwards. It is labelled as exploratory in the design file.
- **Success rate was useless.** It is 0 for every policy, so I had to switch the main metric to return and fall rate, and record that as a dated amendment.
- **The first headroom idea failed.** The package speed cap did not create headroom (three agents already reach the cap), which I had predicted in writing; the pre-registered rule picked the energy cost instead.
- **Engineering problems.** WSL2 shuts its virtual machine down when the last terminal closes, which killed background training runs at about 7.9M of 10M frames; they were rerun from scratch, and since then long jobs run inside `tmux`. A pipeline script lost its executable bit when edited from Windows and stopped a run queue. Early runs recorded the git commit at the end of the run instead of the start; I checked that the algorithm code did not change in between (`docs/PROGRESS.md`, provenance note).
- **Shared randomness in VMAS.** VMAS keeps one global random state for all environment instances, so the evaluation builds a fresh environment with the same seed for every cell to keep comparisons paired.
- **Compute budget.** Each run takes 12–32 minutes, so the follow-ups were limited to one setting and a few knobs.

### 5.3 Limitations

- One task (balance) and one training freeze level for most conditions. The proposal's backup plan mentioned longer *or more frequent* training freezes; only longer ones (k40, at the same total frozen time) were tested.
- The headroom setting's spare force partly depends on the short horizon: at γ = 0.99 the agents saturate again (§4.6).
- Five seeds rule out large effects but not small ones: intervals are about ±0.2–0.5 return in standard balance and up to about ±2 for the headroom clean controls.
- The headroom setting changes the objective (the reward includes the energy cost), so its returns cannot be compared with standard balance; progress is reported for that.
- The absolute positions in the standard observation let parameter-shared agents behave differently by position. That is the standard balance observation, but it is not pure anonymity.

### 5.4 What I would do next

- A real counterfactual credit signal: reward each agent by "team reward minus the team reward had I been frozen" (a difference reward [9]), which the simulator can compute because a freeze is exactly the default action. It needs one extra simulated step per agent and a per-agent critic, so it is effectively a new algorithm.
- Rerun the entropy-bonus lead (§4.7) with 5 seeds, and with the set input.
- A headroom setting that keeps its spare force at γ = 0.99 (for example a larger energy cost), where reacting would be both possible and worth learning.
- Train across a range of freeze lengths and probabilities rather than one level.
- The *wheel* scenario, and Project E (blind agents), where perception rather than actuation fails.

---

## 6. Reproducibility and traceability

**Reproduce.** `uv sync`, then `scripts/run_all.sh`, `scripts/run_phase4.sh`, `scripts/run_phase5.sh` and `scripts/run_phase6.sh` re-create every run, evaluation, table and figure (about 48 run-hours of training on one RTX 5070; with several runs in parallel, Phase 6 alone took 4 h 17 min of wall-clock time, `results/logs/phase6.log`). Exact versions are pinned in `uv.lock`; hardware is in `docs/ENVIRONMENT.md`. See the README for single-run commands.

| Report section | Code | Config / data | Output |
|---|---|---|---|
| §3.1 freeze event | `src/freeze_marl/scenario.py` (`start_new_freezes`, `process_action`, `post_step`); tests `tests/test_freeze.py` | `env.freeze_prob`, `env.freeze_duration` in `configs/*.yaml` | — |
| §3.2 MAPPO | `src/freeze_marl/mappo.py`, `networks.py`, `train.py`; tests `tests/test_mappo.py` | `train.*` in `configs/*.yaml` | `results/runs/<run>/train_log.csv`, `actor.pt`, `metadata.json` |
| §3.3 mean / set inputs | `scenario.py` (`observation`, `other_agent_features`), `networks.py` (set encoder) | `env.obs_mode` | — |
| §3.4 headroom, oracle, masked loss | `scenario.py` (`reward`, `frozen_fraction`), `mappo.py` (`mask_frozen_in_policy_loss`); `tests/test_headroom.py` | `configs/h_*.yaml` | — |
| §4.1 evaluation grid | `src/freeze_marl/evaluate.py` | — | `results/eval/grid*.csv` |
| §4.2–4.4 tables, figures | `scripts/analyze.py` | `results/eval/grid*.csv` | `results/summary/grid_table.md`, `comparisons*.csv`, `docs/figures/*.png` |
| §4.3 saturation, §4.5 H6/H7 | `scripts/diagnose_saturation.py` | — | `results/summary/saturation_summary.csv` |
| §4.4 pilot | `scripts/pilot_select.py`, `scripts/measure_payload_speed.py` | `configs/pilot_*.yaml` | `results/summary/pilot_selection.json` |
| §4.5 H8 | `src/freeze_marl/reaction.py`, `scripts/diagnose_reaction.py`; `tests/test_reaction.py` | — | `results/summary/reaction_summary.csv` |
| §4.6–4.7 | `scripts/analyze.py` (`analyze_phase6`) | `configs/h_*_{g99,k40,masked,all,lr3,ent}.yaml` | `results/summary/grid_table_phase6.md`, `comparisons_phase6*.csv` |
| hypotheses | — | `docs/EXPERIMENT_DESIGN.md` | — |

Run IDs are `<condition>-seed<k>`. Each run directory holds the exact config, a per-iteration training log, the trained actor, and `metadata.json` with library versions, hardware and the git commit that produced it.

---

## AI-use statement
I used Claude Code (Anthropic), an AI coding assistant, throughout this project. It set up the Python environment, wrote the first drafts of the code and unit tests, ran the training, evaluation and analysis scripts on my PC, and drafted the documents, slides and scripts, including this report. I chose the project and its scope, made the main decisions recorded in `DECISIONS.md` (Project D, working solo, balance first, not waiting for proposal feedback, the simplified proposal), and reviewed the results. I am responsible for all of it and have studied the code and results so that I can explain every part (`docs/study-guide.md`, `docs/qa-prep.md`). Every number in this report comes from a logged run in the repository.

## References

1. S. V. Albrecht, F. Christianos, L. Schäfer. *Multi-Agent Reinforcement Learning: Foundations and Modern Approaches.* MIT Press, 2024.
2. M. Bettini, R. Kortvelesy, J. Blumenkamp, A. Prorok. VMAS: A Vectorized Multi-Agent Simulator for Collective Robot Learning. *DARS*, 2022.
3. M. Bettini, A. Prorok, V. Moens. BenchMARL: Benchmarking Multi-Agent Reinforcement Learning. *JMLR* 25, 2024.
4. C. Yu, A. Velu, E. Vinitsky, J. Gao, Y. Wang, A. Bayen, Y. Wu. The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games. *NeurIPS Datasets and Benchmarks*, 2022.
5. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017.
6. J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. High-Dimensional Continuous Control Using Generalized Advantage Estimation. *ICLR*, 2016.
7. M. Zaheer, S. Kottur, S. Ravanbakhsh, B. Póczos, R. Salakhutdinov, A. Smola. Deep Sets. *NeurIPS*, 2017.
8. J. K. Gupta, M. Egorov, M. Kochenderfer. Cooperative Multi-agent Control Using Deep Reinforcement Learning. *AAMAS Workshops*, 2017.
9. D. H. Wolpert, K. Tumer. Optimal Payoff Functions for Members of Collectives. *Advances in Complex Systems* 4(2–3), 2001.
10. J. Foerster, G. Farquhar, T. Afouras, N. Nardelli, S. Whiteson. Counterfactual Multi-Agent Policy Gradients. *AAAI*, 2018.
