# Q and A preparation

Short answers in my own voice, then a walkthrough of the code. Numbers here are only ones that come from files in `results/`. Before the live Q and A, reread this next to the code itself, and change any answer I would not say in my own words.

## Concepts

**What is full parameter sharing?**
All four agents use the same policy network with the same weights. Each agent feeds in its own observation and gets its own action out, so they can still behave differently, because they see different things (for example their own position along the beam). In the code there is exactly one `Actor` object, and its forward pass runs on a tensor shaped `[envs, agents, obs]`. Sharing makes learning more sample-efficient (every agent's experience trains the same network) and is the "swarm" assumption in the project stub.

**How does this connect to the lectures?**
Lecture 9 (Oct 7) said that naive parameter sharing assumes strongly homogeneous agents. It also gave a fix: add an extra input that encodes an agent's role or "character", so one network can play different roles. A freeze makes the team temporarily heterogeneous: for k steps one agent has no actuators. The agents cannot be told who is frozen (the stub forbids it), so the anonymous team summary is my way of giving the shared network context about the team's current state without identities. Lecture 6 covered PPO's ratio clipping, which is the policy loss I use.

**What does "no communication" mean here?**
No agent ever receives a message produced by another agent's policy. At execution time each agent acts only on its own observation. The centralised critic sees everything, but it is only used during training to compute advantages, never when acting.

**Why MAPPO?**
It is the standard strong baseline for cooperative continuous-control MARL, and it is what BenchMARL uses for VMAS. It is on-policy PPO: collect a batch with the current policy, then do several clipped gradient steps on it. The clip stops one batch from moving the policy too far. "Multi-agent" means a centralised critic V(s) during training with decentralised actors. Lecture 6 covered A2C and PPO, so this is the natural next step from the course.

**Why write your own MAPPO instead of using BenchMARL?**
Two reasons. First, I have to be able to explain every line, and BenchMARL adds Hydra configs, TorchRL collectors and TensorDicts on top of the algorithm. Second, my freeze event and my observation variants live inside a VMAS scenario subclass, which my own rollout loop can use directly. To stay comparable to a standard setup I copied BenchMARL's tuned VMAS hyperparameters (gamma 0.9, lambda 0.9, lr 5e-5, 600 envs, 45 epochs, minibatches of 4096, 256x256 tanh MLPs, 10M frames). The trade-off is the risk of a bug in my own code. I reduce it with unit tests and by checking that the learning curves rise smoothly on all seeds.

**What is the critic's input?**
The concatenation of all four agents' 16-number local observations (64 numbers). I keep it identical in every condition, so the only thing that changes between conditions is what the actor sees.

**Why this freeze model?**
It is the stub taken literally, plus one choice the stub leaves open: what happens if a freeze is already running. I chose "no new freeze while one is active", so at most one agent is frozen at a time, matching "one random agent loses control". Per step, if nobody is frozen, a freeze starts with probability p on a uniformly random agent and lasts k steps. The long-run fraction of frozen steps is kp / (kp + 1 - p) (unit-tested). For p=0.05 and k=10 that is about 0.34.

**What exactly happens to a frozen agent?**
VMAS calls `process_action` for each agent after the policy's action has been written into `agent.action.u` and scaled, and before the physics step. My scenario overrides that hook and sets `u` to zero for the frozen agent, so its own control force is zero. Gravity and collisions still act on it, so a frozen agent sags under the beam. Its observation is computed exactly as usual, and the policy still outputs an action, which is stored for learning. The agent is never told it is frozen.

**Why record the frozen agent's action for learning?**
The stub says the agent "makes an action decision" that is not implemented. PPO trains on what the policy chose. While frozen, that choice has no effect, which adds noise to the gradient for those samples. A possible refinement is to mask frozen agents' samples out of the policy loss, but that would use the frozen flag, which the agent cannot observe. I would only do it as a clearly labelled training-time trick.

**What do anonymous and non-ordered mean?**
Anonymous: the extra information never says which agent is which; there are no IDs. Non-ordered: if I swap two teammates, the input is exactly the same. The mean over the others is symmetric by definition. For the set version I shuffle the rows every step and the network applies the same small network phi to each row and sums the results (DeepSets), so the order cannot matter. Both properties are unit-tested.

**Why mean and DeepSets?**
Mean is the simplest permutation-invariant summary: 4 extra numbers, easy to explain, but it blurs individuals together. DeepSets is the general form of a permutation-invariant function (sum over phi of each element, then a network rho). It can learn which summary is useful, for example "is someone below me not pushing?". Comparing the two tells me whether a hand-made summary is enough.

**Doesn't the observation already contain absolute positions? Is that anonymous?**
The standard balance observation includes each agent's own position, so the shared policy can act differently depending on where along the beam an agent is. That is about the agent itself, not an identity of others, and it is part of the unmodified scenario. The stub's anonymity requirement is about the added information about other agents, which is anonymous.

**Why is success rate 0?**
On the evaluation seed the package starts on average 1.54 units from the goal and has to overlap a 0.1-unit circle within 100 steps. No policy I measured (random, VMAS's own heuristic, my trained baseline) gets there. I checked that the goal detection works by teleporting the package onto the goal. So I use return as the primary metric, which I fixed before seeing results, and fall rate as the main secondary metric. I wrote this as a dated amendment in the design document rather than changing the metrics silently.

**How do you get confidence intervals?**
The unit of replication is the training seed. For each trained policy I run 1000 evaluation episodes per (p, k) cell and take the mean. Across the 3 training seeds I take the mean and a 95% t-interval (t = 4.303 for 2 degrees of freedom). With 3 seeds these intervals are wide; I plan 5 seeds for the final report.

**Why do all policies face the same freeze events?**
The freeze schedule has its own random generator, separate from the physics and the policy. With the same evaluation seed, every policy gets the same starting states and the same freeze events. That makes the comparison paired and removes a source of noise.

## Results questions (numbers from `results/summary/`, 3 seeds, preliminary)

**What did you find for Q1?**
Return falls steadily as p and k grow. For the baseline it goes from 60.67 with no freezes to 55.20 at p=0.05, k=10 (about −9%) and 46.62 at p=0.2, k=20 (about −23%). Fall rate stays below 3%, so freezes mostly slow the package rather than drop it. Exploratory: across all 18 cells, return is almost exactly a straight line in the fraction of steps with a frozen agent (baseline: return ≈ 60.75 − 17.29 × fraction, R² = 0.998).

**Why did training with freezes (naive) not help?**
It was below the baseline in all 18 cells (6 clearly). My first guess was that the frozen agent gets blamed for outcomes it did not cause, so I tried masking frozen agents out of the policy loss (exploratory H4). That did not help either. My current best explanation has two parts. First, freezes add noise that no agent can observe to the *shared* advantage of every agent, not just the frozen one. Second, there is nothing useful to learn anyway if no compensation is possible (see saturation below).

**Why did the anonymous team information not help?**
Under freeze training, the mean and set versions are within about 0.5 of naive in every cell, never clearly better. The diagnostic suggests why: even when nobody is frozen, unfrozen agents push upward at more than 95% of the force limit on about 97–98% of steps, in every policy. If you are already pushing as hard as you can, knowing that a teammate is frozen does not let you push harder. That is my leading explanation, and it is exploratory.

**But the agents have far more force than the weight. Why do they saturate?**
Yes: 4 × 0.7 of upward force against about 0.5 of weight (gravity 0.05 × package and beam mass 10). They are not holding the load; they are racing. The reward pays for progress towards the goal each step, so faster is always better, and the best policy pushes at the limit. That is also why a lighter package would not create headroom. A speed cap on the package would, because then extra force stops being useful once the cap is reached.

**Did anything help?**
Without freezes in training, the mean-of-others input helped a little: 61.97 vs 60.67 at p=0 (clear), and also clearly at a few light-freeze cells. But the edge fades as freezes grow. The DeepSets version trained without freezes was clearly *worse* than the baseline under heavier freezes (e.g. 43.79 vs 46.62 at p=0.2, k=20). It seems to rely on its teammates in a way that breaks when one stops responding.

**Isn't a negative result a failure?**
The course grades what I learn. I now know three things I did not before: degradation is smooth and nearly linear in frozen time; training with freezes does not help here; and the likely bottleneck is physical (no spare force), not missing information. That tells me exactly what to test next: a variant with headroom.

**Threats to validity?**
Few seeds. Hyperparameters were tuned for the unmodified task. The beam's angle and angular velocity are already in every agent's observation, so agents can partly notice a freeze through its effect, and extra team information may add little. Success rate is uninformative here. GPU arithmetic is not bit-for-bit deterministic. One environment only (balance).

**What did the AI do?**
I used Claude Code to set up the environment, write first drafts of the code and tests, run the experiments, and draft the documents, slides and script. I am responsible for all of it: I have read the code, I can explain each design choice (this file), and every number comes from a logged run in `results/`.

## Code walkthrough

Order to read: config → scenario → env → networks → mappo → train → evaluate → analysis.

| File | What it does | Key points to explain |
|---|---|---|
| `src/freeze_marl/config.py` | Dataclasses for env and training settings, loaded from YAML with `section.key=value` command-line overrides. | Every experiment is a YAML file in `configs/`; unknown keys raise an error, so typos are caught. |
| `src/freeze_marl/scenario.py` | `FreezeBalanceScenario` subclasses VMAS's balance scenario. | `start_new_freezes` (runs once per step, from agent 0's `process_action`), `process_action` (zeroes `u`), `post_step` (counts down), `observation` (local / mean / set), `info` (fell, reached goal, frozen). Separate RNGs for freezes and shuffling. |
| `src/freeze_marl/env.py` | Builds the VMAS environment with my scenario; observation sizes. | `max_steps` is not passed to VMAS, so `done` means real termination only; the rollout loop handles the 100-step cut-off. `clamp_actions=True`. |
| `src/freeze_marl/networks.py` | `Actor` (shared policy), `SetEncoder` (DeepSets), `CentralCritic`. | Tanh-squashed Gaussian with a learned state-independent log-std; the log-probability includes the tanh correction `log(1 - tanh(z)^2)`. Orthogonal init with a small last layer, so the initial mean action is near zero (exploration comes from the std, which starts at 1). |
| `src/freeze_marl/mappo.py` | Rollout collection, GAE, PPO update. | All envs reset together and run 100 steps; `alive` masks steps after termination. GAE stops at termination and bootstraps from V at the 100-step cut-off. One team advantage per env-step, shared by all agents (shared reward). Separate Adam optimisers and gradient clipping for actor and critic. |
| `src/freeze_marl/train.py` | Training loop, logging, checkpoint. | Writes `config.json`, `train_log.csv`, `actor.pt`, `metadata.json` (versions, git commit, wall time) per run. |
| `src/freeze_marl/evaluate.py` | p x k evaluation grid. | Fresh env per cell, fixed eval seed 2026, deterministic actions, 1000 episodes. |
| `scripts/analyze.py` | Seed-level summaries with 95% t-intervals, figures, slide data. | Unit of replication = training seed. |
| `scripts/reference_policies.py` | Random and VMAS-heuristic scores. | Gives returns a scale. |
| `scripts/build_slides.py` | Inlines result JSON into the deck. | Charts are drawn from data, so slides cannot drift from results. |
| `tests/` | Unit tests. | Frozen action is exactly 0, at most one frozen agent, freezes last k steps, all agents get frozen roughly equally, frozen fraction matches the formula, schedule independent of policy, permutation invariance, GAE by hand. |

### Lines worth knowing by heart
- Zeroing the action (`scenario.py`): `agent.action.u = torch.where(frozen.unsqueeze(-1), torch.zeros_like(agent.action.u), agent.action.u)`
- PPO clipped objective (`mappo.py`): `policy_loss = -torch.min(ratio * adv, clipped * adv).mean()`
- GAE recursion (`mappo.py`): `delta = r_t + gamma * V(s_{t+1}) * not_terminal - V(s_t)`; `A_t = delta + gamma * lambda * not_terminal * A_{t+1}`
- DeepSets (`networks.py`): `self.phi(others).sum(dim=-2)`
