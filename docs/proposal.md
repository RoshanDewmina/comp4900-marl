# When a teammate freezes: robustness of parameter-sharing MARL to random loss of control

**Project proposal (preliminary project design), COMP4900I Multi-agent Aspects of Deep Reinforcement Learning, Fall 2026**

Dewmina Silva Pulle · Student number: [STUDENT NUMBER] · Solo project · Project stub D · Draft of 2026-10-14

> Status: preliminary. All results below come from runs in the project repository (`results/`), with run IDs given. They use 3 training seeds and may change as the project continues.

## 1. Problem and motivation

Teams of robots trained with multi-agent reinforcement learning (MARL) often use **full parameter sharing**. Every agent runs the same policy network on its own observations. This scales to large swarms and uses every agent's experience to train one network [1, 8]. Real robots, however, fail for short periods: a motor stalls, a battery browns out, a controller restarts. During such a fault the robot is still present, still sensing and still computing an action, but its commands have no effect.

This project asks what that does to a cooperative team that cannot communicate, and whether the team can be made robust to it without breaking the anonymity that makes parameter sharing scale. Lecture 9 noted that naive parameter sharing assumes strongly homogeneous agents. A freeze makes the team temporarily heterogeneous, so it is a direct test of that assumption.

## 2. Research questions

From project stub D:

- **Q1.** How does the performance of a shared-parameter, no-communication MARL policy on VMAS *balance* change as a function of the freeze probability *p* (and the freeze duration *k*)?
- **Q2.** Can the algorithm be modified to recover performance, if each agent's input may be extended with information about the other agents that is **anonymous** (no identities) and **non-ordered** (invariant to permuting the other agents)?

## 3. Environment: VMAS balance

VMAS [2] is a vectorised 2-D multi-robot simulator written in PyTorch. In *balance*, 4 agents (the BenchMARL [3] setting) sit below a beam carrying a package of mass 5 under gravity. They must move the package towards a goal placed at a random position above. Each agent outputs a continuous 2-D force. Each agent observes 16 numbers: its own position and velocity, its position relative to the package and the beam, the package-to-goal vector, the package and beam velocities, and the beam's angular velocity and angle. The team shares one reward: per step, 100 × the decrease in package-goal distance, and −10 if the beam or package touches the floor (which ends the episode). Reaching the goal also ends the episode. I use a 100-step horizon.

## 4. The freeze event (precise model)

Implemented as a subclass of the VMAS scenario (`src/freeze_marl/scenario.py`), tested in `tests/test_freeze.py`.

1. At every step, in every parallel environment **without an active freeze**, a freeze starts with probability *p*. The frozen agent is drawn uniformly from the 4 agents, independently each time, so it is not always the same agent.
2. The freeze covers the step on which it starts and lasts *k* steps.
3. **While a freeze is active no new freeze can start**: at most one agent is frozen at a time.
4. A frozen agent **receives its normal observation and its policy still chooses an action**, but VMAS's `process_action` hook replaces the applied control by **zero force** ("zero-acceleration action"). Gravity and contact forces still act. The agent is never told it is frozen.
5. The long-run fraction of steps with a frozen agent is *kp / (kp + 1 − p)* (renewal argument, unit-tested). For example, p = 0.05 and k = 10 gives 0.34.

The freeze schedule uses its own seeded random generator. Every policy evaluated with the same seed therefore faces identical initial states and identical freeze events, which makes comparisons paired.

## 5. Starting algorithm and why

**MAPPO** [4], PPO [5] with a centralised critic, with **full parameter sharing** of the actor and **no communication**:
- One actor network (MLP 256-256, tanh; Gaussian policy squashed by tanh) is used by all 4 agents on their own observations. Execution is decentralised.
- A centralised critic V(s) takes the concatenation of all agents' 16-dim local observations. It is used only in training and is identical across all conditions, so only the actor's input changes between experiments.
- PPO-clip, GAE [6]. Hyperparameters follow BenchMARL's tuned VMAS configuration: γ = 0.9, λ = 0.9, clip 0.2, lr 5e-5, 600 parallel environments, 45 epochs per batch, minibatches of 4096, 10M frames per run.

Why MAPPO: it is the standard strong baseline for cooperative continuous control in VMAS/BenchMARL, it is a direct extension of PPO from Lecture 6, and it supports parameter sharing naturally. Why my own implementation (one file, under 200 lines) instead of BenchMARL (which is built on TorchRL [9]): the freeze and observation variants live in the scenario, which my rollout loop uses directly, and I must be able to explain every line. To stay comparable, I copied BenchMARL's settings. The risk of implementation bugs is reduced by unit tests (GAE by hand, masking, invariance) and by stable learning curves across seeds.

## 6. Recovery approach (Q2)

Each agent's actor input is extended with information about the other three agents, built from per-agent features *(relative position, velocity)*:
- **Mean** (`mean_freeze`): the mean of those features over the other agents. That is 4 extra numbers, symmetric by construction.
- **Set** (`set_freeze`): the set of the other agents' features, rows shuffled every step, encoded by a DeepSets [7] encoder: a shared small MLP φ on each row, then a **sum**. The output is invariant to permutations of the other agents.

Both contain no identities and cannot depend on order. Unit tests check that swapping two teammates leaves the input unchanged, and that the DeepSets actor is permutation-invariant. The **controls** `mean_clean` and `set_clean` use the same inputs but are trained without freezes. They separate "more information helps in general" from "information helps against freezes".

## 7. Experimental design

Full design, written before results: `docs/EXPERIMENT_DESIGN.md`.

| Condition | Actor input | Freezes in training |
|---|---|---|
| `baseline` | local (16) | none |
| `naive` | local (16) | p = 0.05, k = 10 |
| `mean_freeze` | local + mean of others (20) | p = 0.05, k = 10 |
| `set_freeze` | local + DeepSets over others (16 + 3×4) | p = 0.05, k = 10 |
| `mean_clean`, `set_clean` | as above | none |
| `naive_masked` *(exploratory, added after the naive result)* | local (16) | p = 0.05, k = 10; frozen agents excluded from the policy loss |

- **Evaluation grid:** p ∈ {0, 0.01, 0.02, 0.05, 0.1, 0.2} × k ∈ {5, 10, 20}; 1000 episodes per cell; evaluation seed 2026; deterministic actions.
- **Metrics (fixed in advance):** mean episode return (primary), success rate, fall rate, steps to goal, realised frozen fraction.
- **Statistics:** the unit of replication is the training seed (3 now, 5 planned). I report the mean over seeds with 95% t-intervals.
- **Pre-registered hypotheses:** H1, the baseline degrades monotonically in p, faster for larger k. H2, naive freeze training beats the baseline under freezes at little cost at p = 0. H3, the anonymous inputs beat naive under freezes, more than the controls gain without freezes.

## 8. Preliminary results

All numbers below are generated by `scripts/analyze.py` into `results/summary/`. Run IDs are `<condition>-seed<k>` for k = 0, 1, 2 (e.g. `baseline-seed0`), with configs in `configs/<condition>.yaml`. Each run directory records its git commit. All runs use the same algorithm code (`docs/PROGRESS.md`, provenance note).

### 8.1 The baseline learns balance
All three seeds learn smoothly and reach an evaluation return of about 60 after 10M frames (`docs/figures/learning_curves.png`), about 16 minutes per run on one RTX 5070 with 3 runs in parallel.

| Policy (no freezes, 1000 episodes, seed 2026) | Return | Fall rate |
|---|---|---|
| Uniform random actions | −5.77 | 0.346 |
| VMAS built-in balance heuristic | 11.70 | 0.415 |
| MAPPO baseline, mean of 3 seeds [95% CI] | 60.67 [60.14, 61.20] | 0.011 |

**Caveat.** Success rate (package reaching the goal) is 0 for every policy, including the heuristic. On the evaluation seed the package starts 1.54 units from the goal on average and must overlap a 0.1-unit circle within 100 steps. I verified that goal detection works by teleporting the package onto the goal. Return, which was already the pre-registered primary metric, therefore carries the comparison, with fall rate as the main secondary metric (documented as a dated amendment in the design).

### 8.2 Q1: degradation under freezes (baseline policy)

| p | k = 5 | k = 10 | k = 20 |
|---|---|---|---|
| 0 | 60.67 [60.14, 61.20] | 60.67 [60.14, 61.20] | 60.67 [60.14, 61.20] |
| 0.05 | 57.23 [56.84, 57.63] | 55.20 [54.94, 55.47] | 52.61 [52.50, 52.72] |
| 0.1 | 54.73 [54.39, 55.07] | 51.97 [51.39, 52.56] | 49.38 [48.77, 49.99] |
| 0.2 | 50.82 [50.12, 51.53] | 48.07 [47.24, 48.90] | 46.62 [45.89, 47.36] |

(Mean return [95% CI over 3 seeds]; p = 0.01 and 0.02 are in `grid_table.md`.)

![Baseline return under freezes: left, against p for each k (bands are 95% intervals over 3 seeds); right, the same 18 cells against the realised fraction of steps with a frozen agent.](figures/baseline_by_k.png)

- **H1 is supported.** Return falls monotonically with p for every k, and faster for longer freezes. At p = 0.05, k = 10 (a frozen agent on 33% of steps) the loss is about 9%. At p = 0.2, k = 20 (82% of steps) it is about 23%.
- Fall rate rises only from 0.011 to at most 0.028. Freezes mainly **slow the package down** rather than drop it.
- **Exploratory (not pre-registered):** across all 18 (p, k) cells, the return is almost exactly linear in the realised frozen fraction *f*: return ≈ 60.75 − 17.29 f, R² = 0.998 (`results/summary/frozen_fraction_fit.json`, `docs/figures/baseline_by_k.png`). This suggests the total time a teammate is frozen, not how it is split into p and k, drives the loss. I will test this directly in the final project.

### 8.3 Training with freezes and with anonymous team information (H2, H3)

Mean return [95% CI over 3 seeds] in three representative cells (all 18 cells: `results/summary/grid_table.md`; per-cell verdicts: `results/summary/comparisons.csv`):

| Condition | p = 0 | p = 0.05, k = 10 | p = 0.2, k = 20 |
|---|---|---|---|
| `baseline` | 60.67 [60.14, 61.20] | 55.20 [54.94, 55.47] | 46.62 [45.89, 47.36] |
| `naive` | 59.79 [59.13, 60.44] | 54.37 [53.98, 54.76] | 46.16 [45.60, 46.72] |
| `mean_freeze` | 59.81 [59.26, 60.35] | 54.40 [53.98, 54.83] | 46.16 [46.07, 46.25] |
| `set_freeze` | 60.04 [58.97, 61.11] | 54.55 [54.23, 54.87] | 45.66 [45.21, 46.11] |
| `mean_clean` (control) | 61.97 [61.25, 62.68] | 55.40 [54.93, 55.88] | 46.72 [45.69, 47.76] |
| `set_clean` (control) | 61.37 [61.02, 61.72] | 53.76 [53.36, 54.16] | 43.79 [43.02, 44.56] |

![Return against freeze probability p for each k: the baseline and the three freeze-trained conditions (bands: 95% intervals over 3 seeds).](figures/return_vs_p.png)

- **H2 is not supported.** `naive` is below `baseline` in all 18 cells (6 clearly, by the pre-registered non-overlap rule), including at its own training level (54.37 vs 55.20). Training with freezes did not make the policy more robust here.
- **H3 is not supported.** With freezes in training, adding the mean (`mean_freeze`) or the DeepSets set (`set_freeze`) of the other agents changes return by at most about 0.5 relative to `naive`, with no clear difference in any cell. All three freeze-trained conditions stay below `baseline`.
- **Unexpected (controls):** the mean-of-others input helps *without* freeze training. `mean_clean` beats `baseline` at p = 0 (61.97 vs 60.67, clear) and clearly at some light-freeze cells (p = 0.01 with k = 5 or 10, and p = 0.02 with k = 5), but its edge fades to roughly zero at heavier freezes. `set_clean` is clearly *worse* than `baseline` in 8 cells with p ≥ 0.05 (e.g. 43.79 vs 46.62 at p = 0.2, k = 20). A learned team encoding trained without freezes appears to rely on teammates in a way that breaks when one stops responding.
- Fall rates stay low in every condition (at most 0.04), and their intervals overlap, so I make no claim about falls.

### 8.4 Exploratory results (not pre-registered)

- **Masked policy loss (H4, `naive_masked`).** Leaving frozen agents' samples out of the actor loss did not help: it is below `naive` in all 18 cells by at most 0.27, none clearly (54.25 [53.37, 55.12] at p = 0.05, k = 10). So credit for the frozen agent's own ignored action is not what holds freeze training back. A remaining candidate is that freezes add unobservable noise to *every* agent's shared advantage, which masking one agent cannot remove.
- **Frozen-fraction pattern.** For every one of the 7 conditions, return is almost exactly linear in the realised frozen fraction (R² ≥ 0.997; slopes between −16.6 and −21.3 return units per unit frozen fraction; `results/summary/frozen_fraction_fit.json`).
- **Actuator saturation** (`scripts/diagnose_saturation.py`, p = 0.05, k = 10). In all 21 trained policies, unfrozen agents push upward at more than 95% of the force limit on 96.7–98.4% of steps **even when nobody is frozen**. The team has almost no spare force to cover for a frozen teammate, which is a plausible reason for both the linear cost and the lack of recovery. The agents' combined upward force (4 × 0.7) far exceeds the weight of package and beam (gravity 0.05 × mass 10 = 0.5), so they saturate to go faster, not to hold the load. That is why the planned follow-up adds a speed cap rather than reducing the mass (§9).

**What this means for Q2 so far.** In the standard balance task, recovery is probably limited by physics (no spare force), not by missing information. The final project will test this directly by creating a setting where compensation is possible and repeating the comparison there.

## 9. Plan and timeline

| When | Work |
|---|---|
| Oct 13–14 | Environment, baseline, freeze model, unit tests, 7 conditions × 3 seeds, full evaluation grid (done; this document) |
| ~Oct 20 (to be confirmed) | Submit proposal document and video |
| After the fall break | Act on TA/professor feedback; 5 seeds per condition; learning-rate and entropy sensitivity checks for the freeze-trained runs |
| November | **Headroom variant:** cap the package speed (VMAS `max_speed`) so three agents can already reach it, check that agents then stop saturating, and repeat the Q2 comparison there. Test the frozen-fraction pattern directly (same frozen fraction from different p, k). Investigate why `set_clean` is fragile. Optionally repeat on VMAS *wheel*. |
| Week 13 | Final report, packaged code, 30–40 minute defence video |

## 10. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Success rate uninformative (already observed) | Return (primary) and fall rate; optionally a longer horizon as a sensitivity check |
| Seed variance | 5 seeds, seed-level intervals, paired evaluation with common random numbers |
| Hyperparameters tuned for the unmodified task | Small sweep on lr and entropy for the freeze-trained conditions |
| Recovery inputs do not help (observed so far) | Already a valid answer to Q2 for standard balance; test the saturation explanation in the headroom variant; ablate the beam-tilt observation, which may already reveal a freeze |
| Headroom variant changes the task too much | Keep it as a clearly labelled second setting next to standard balance, not a replacement |
| Own MAPPO has a bug | Unit tests; cross-check one condition with BenchMARL if needed |
| Compute | 16–20 min per run (3 in parallel) on one RTX 5070; the 21-run study took about 2 hours of wall-clock time (`results/summary/training_cost.csv`) |

## 11. Team and responsibilities

Solo project. Dewmina Silva Pulle is responsible for all parts: design, implementation, experiments, analysis, report and defence.

## 12. AI-use statement

I used **Claude Code** (Anthropic), an AI coding assistant, in this project. It was used to set up the Python environment, to write first drafts of the code (scenario, MAPPO, evaluation, analysis) and the unit tests, to run the training and evaluation scripts, and to draft this document, the slides, the narration script and my Q and A notes. I am responsible for all of it. I review the code and results, and I must be able to explain every design decision in live Q and A (`docs/qa-prep.md`). Every number in this document comes from a logged run in the repository.

## 13. Reproducibility

`uv sync`, then `scripts/run_all.sh` reproduces every run, the evaluation grid, the tables and the figures. Single runs: `uv run python -m freeze_marl.train --config configs/<condition>.yaml --seed <k>`. Versions (torch 2.11.0+cu128, VMAS 1.5.2, Python 3.12) are pinned in `uv.lock`; hardware is in `docs/ENVIRONMENT.md`. Each run directory stores its config, training log, versions and git commit.

## References

1. S. V. Albrecht, F. Christianos, L. Schäfer. *Multi-Agent Reinforcement Learning: Foundations and Modern Approaches.* MIT Press, 2024.
2. M. Bettini, R. Kortvelesy, J. Blumenkamp, A. Prorok. VMAS: A Vectorized Multi-Agent Simulator for Collective Robot Learning. *DARS*, 2022.
3. M. Bettini, A. Prorok, V. Moens. BenchMARL: Benchmarking Multi-Agent Reinforcement Learning. *JMLR* 25, 2024.
4. C. Yu, A. Velu, E. Vinitsky, J. Gao, Y. Wang, A. Bayen, Y. Wu. The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games. *NeurIPS Datasets and Benchmarks*, 2022.
5. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017.
6. J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. High-Dimensional Continuous Control Using Generalized Advantage Estimation. *ICLR*, 2016.
7. M. Zaheer, S. Kottur, S. Ravanbakhsh, B. Póczos, R. Salakhutdinov, A. Smola. Deep Sets. *NeurIPS*, 2017.
8. J. K. Gupta, M. Egorov, M. Kochenderfer. Cooperative Multi-agent Control Using Deep Reinforcement Learning. *AAMAS Workshops*, 2017.
9. A. Bou et al. TorchRL: A data-driven decision-making library for PyTorch. *ICLR*, 2024.
