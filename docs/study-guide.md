# Study guide: understand every part before the defence

Work through this in order, with the code open. Each section has the idea in plain words, where it lives in the code, and self-check questions. Answer them out loud without notes; if you can't, reread the code. Line numbers are approximate (they shift as files change); search for the function name instead.

## 0. The whole project in five minutes
Read this first, then say it back in your own words without looking.

- **Setup.** Four agents push a beam with a package on it towards a goal (VMAS balance). They all run one shared policy network, each on its own 16 numbers, with no communication. I trained them with my own MAPPO.
- **The twist.** Now and then one random agent "freezes" for k steps: it still sees and decides, but its force is set to zero, and nobody is told.
- **Q1: how much does that hurt?** Return falls smoothly. It's almost a straight line in "fraction of time someone is frozen". Many short freezes or a few long ones cost about the same.
- **Q2: can anonymous team info fix it?** In normal balance, no: not training with freezes, not a mean of teammates, not DeepSets. Reason: agents already push at their force limit ~98% of the time, so nobody has spare force to cover for a frozen teammate.
- **Backup plan.** Add an energy cost so force has a price, which creates spare force (chosen by a rule written before the pilot). Now training with freezes helps a lot, but team info still adds nothing.
- **Why?** Freeze-trained agents don't react to a freeze; they push a bit harder all the time ("robust in advance"). Even an oracle that says "someone is frozen" doesn't make them react, so it isn't missing information. Measured agent by agent along the beam, there's still no reaction. Longer training freezes or a cleaner credit signal (with the oracle) create a tiny push-back, about 1–2% of a normal push, that doesn't change return. A longer horizon (γ = 0.99) raises return a lot, but by pushing at the force limit again, which brings back the standard task's problem. One lead: with more exploration (entropy bonus), the mean input helped in 4 of 18 cells (3 seeds).
- **How I worked.** H1–H3 and H5–H9 were written down and committed before their experiments; H4 and the saturation diagnostic came after seeing results and are labelled exploratory. Every policy meets exactly the same freezes. Five seeds, 95% intervals, and "clear" only when intervals don't overlap.

---

## 1. The task: VMAS balance
**Idea.** 4 agents under a beam carry a package towards a goal. Each step every agent gets the same reward, 100 × (how much closer the package got to the goal), and −10 if the beam or package touches the floor. An episode lasts at most 100 steps.

**Code.** VMAS's own scenario is `.venv/lib/python3.12/site-packages/vmas/scenarios/balance.py`. Read `reward()` and `observation()` there: the 16 observation numbers are listed in `observation()`.

**Check yourself.**
1. Why does the sum of the shaping reward over an episode equal 100 × (start distance − end distance)? (Hint: it telescopes.)
2. What are the 16 numbers an agent observes? Which of them reveal that the beam is tilting?
3. Why is success rate 0 for every policy, and why is that not a bug? (How did we check?)

## 2. The freeze event
**Idea.** Each step, if nobody is frozen, a freeze starts with probability p on a random agent and lasts k steps. While frozen, the agent observes and decides as usual, but the applied force is 0.

**Code.** `src/freeze_marl/scenario.py`: `start_new_freezes` (line ~65), `process_action` (line ~80; the `torch.where(frozen, 0, u)` line is the whole freeze), `post_step` (count-down). VMAS calls `process_action` after the policy's action is stored and before the physics step: see `vmas/simulator/environment/environment.py`, `step()`.

**Check yourself.**
1. Walk through one step: when is a new freeze drawn, when is the action zeroed, and when does the counter go down?
2. Derive the long-run frozen fraction kp / (kp + 1 − p). Why is it about 0.34 for p = 0.05, k = 10?
3. Why does the freeze use its own random generator? What would go wrong in the comparisons without it?
4. Which unit test proves the frozen force is exactly zero? Which proves the frozen agent varies?

## 3. Policy gradient → PPO
**Idea.** Increase the log-probability of actions that turned out better than expected (positive advantage). PPO limits how far one batch can move the policy: the ratio r = π_new(a|o) / π_old(a|o) is clipped to [1 − ε, 1 + ε], and we take the minimum of the clipped and unclipped objectives (lecture 6).

**Code.** `src/freeze_marl/mappo.py`, `MAPPO.update` (line ~140): `ratio = exp(new_log_prob − old_log_prob)`, `clipped = ratio.clamp(...)`, `policy_loss = −min(ratio·A, clipped·A).mean()`.

**Check yourself.**
1. Why take the *minimum* of the clipped and unclipped terms? What happens when A > 0 and the ratio is already 1.5?
2. We do 45 epochs over each batch with lr 5e-5. Why is reusing the same batch many times OK in PPO but not in plain policy gradient?
3. Why are advantages normalised per batch?

## 4. Advantages with GAE
**Idea.** δ_t = r_t + γ V(s_{t+1}) − V(s_t) is a one-step "surprise". GAE adds them up with weights (γλ)^i, trading bias (small λ) against variance (large λ). At termination there is no future, so we don't bootstrap; at the 100-step cut-off we do.

**Code.** `compute_gae` in `mappo.py` (line ~121). Test: `tests/test_mappo.py::test_gae_matches_hand_computation_and_stops_at_termination`.

**Check yourself.**
1. Compute the test's numbers by hand (γ = 0.9, λ = 1, V = 0.5).
2. Why multiply by `not_terminal`, and why is the last step (a time-out) still bootstrapped?
3. What does γ = 0.9 mean as an effective horizon (about how many steps)?

## 5. The policy network: tanh-squashed Gaussian
**Idea.** The network outputs a mean; the std is a learned parameter. We sample z ~ N(mean, std) and act with tanh(z) ∈ (−1, 1). Because of the tanh, the log-probability needs the correction −log(1 − tanh(z)²).

**Code.** `src/freeze_marl/networks.py`, `Actor.log_prob` (line ~64), `Actor.act`.

**Check yourself.**
1. Why store z (pre-tanh) in the rollout instead of the action?
2. At evaluation we use tanh(mean). Why deterministic?
3. What does `action_std` in `train_log.csv` tell you over training?

## 6. MAPPO: parameter sharing + centralised critic
**Idea.** One actor for all agents (each on its own observation); a critic that sees all observations during training only (CTDE: centralised training, decentralised execution). Lecture 9: parameter sharing assumes homogeneous agents; a freeze makes the team temporarily heterogeneous.

**Code.** One `Actor` object applied to obs of shape [envs, agents, obs]; `CentralCritic` takes `central_state(obs)` (all four local observations concatenated). One team advantage per step, shared by all agents (the reward is shared).

**Check yourself.**
1. If all agents share weights, why don't they all do the same thing?
2. Why may the critic see everything, but the actor may not?
3. Why is the critic's input identical across all conditions? What would be confounded otherwise?

## 7. Anonymous, non-ordered information: mean and DeepSets
**Idea.** Information about the other agents must not carry identities or depend on order. A mean is symmetric. DeepSets: ρ(Σ_j φ(x_j)). A sum doesn't care about order, and Zaheer et al. (2017) show that, under some conditions (e.g. countable inputs, or a fixed set size with a large enough embedding), any permutation-invariant function can be written this way. In our network, φ is `SetEncoder.phi` and ρ is the actor MLP that follows.

**Code.** `scenario.py`, `observation` (mean / shuffled set); `networks.py`, `SetEncoder` (`phi(others).sum(dim=-2)`). Tests: `test_set_actor_is_invariant_to_order_of_other_agents`, `test_extra_observations_are_anonymous_and_permutation_invariant`.

**Check yourself.**
1. Why shuffle the rows if the sum is already order-invariant?
2. What can DeepSets represent that the mean cannot?
3. Is the agent's own absolute position "anonymous"? Why is it allowed?

## 8. Experimental method
**Idea.** Pre-register metrics and hypotheses; the training seed is the unit of replication; 95% t-intervals over seeds; "clear" = intervals don't overlap. All policies face the same initial states and freeze events (common random numbers).

**Code.** `scripts/analyze.py` (`mean_ci`, `compare_conditions`), `src/freeze_marl/evaluate.py`. Design: `docs/EXPERIMENT_DESIGN.md` (read the dated amendments).

**Check yourself.**
1. Why not treat the 1000 evaluation episodes as the sample size?
2. Why is "intervals don't overlap" conservative?
3. Which results are pre-registered and which are exploratory? Why does the difference matter?
4. Why did we pick the headroom setting with a fixed rule and use fresh seeds afterwards?

## 9. The results and their explanation
**Standard balance (5 seeds).**
- Freezes cost return almost linearly in frozen time.
- Training with freezes didn't help; team information didn't help; masking frozen agents out of the loss didn't help.
- Agents push at the force limit ~98% of the time, so no spare force exists.

**Headroom setting (energy cost 0.3, 5 seeds).**
- Saturation drops to about 22%, and freezes hurt more (they now cause falls).
- Training with freezes clearly helps (`h_naive` beats `h_baseline` in all 18 cells), but mean or set information adds nothing on top (H5 not supported).
- Unfrozen agents do not push harder when a teammate is frozen (H6 not supported). Freeze-trained agents push a bit harder all the time instead: robust in advance.
- Even an oracle input (share of teammates frozen) produces no clear reaction or gain (H7 not supported).

**Check yourself.**
1. Explain to a classmate, in two minutes, why "no recovery" in standard balance is physics and not missing information.
2. Why does a speed cap not create headroom but an energy cost does? (`pilot_selection.json`, `payload_speed.json`)
3. The oracle result rules out "weak signal" as the main reason agents do not react. What explanations remain, and how would you test each one?
4. Why was the oracle condition labelled a diagnostic and not a solution to Q2?

## 10. Did the measure hide a reaction? (Phase 6a, H8)
**Idea.** H6 averaged the force change over *all* unfrozen agents. Picture the frozen agent at the left end: the agent next to it might push harder, while the agent at the far right eases off so the beam stays level. Averaged together, that could look like zero. So the new measure looks agent by agent, by position along the beam:
1. At every step, rank the agents left to right by x-position (rank 0 = leftmost).
2. On calm steps (nobody frozen), compute the average upward push of the agent at each rank. That's the "normal" push for that spot on the beam.
3. On freeze steps, for each unfrozen agent: response = its upward push minus the normal push for its rank.
4. Group the responses by distance from the frozen agent (1 = next to it, 2, 3), and for the neighbours also by early (steps 1–3 of the freeze) vs late.

Comparing against the same rank matters: end agents and middle agents push differently anyway, so comparing a neighbour with "all agents" would mix up position with reaction.

**Code.** `src/freeze_marl/reaction.py` (`beam_ranks`, `reaction_summary`), `scripts/diagnose_reaction.py` (runs the episodes), test `tests/test_reaction.py` (a 2-step hand example: work it out on paper). Output `results/summary/reaction_summary.csv`.

**Result.** H8 not supported. Neighbour response: `h_naive` +0.0001 [−0.0010, +0.0012], `h_oracle_freeze` +0.0058 [−0.0038, +0.0153], against a normal upward push of about 0.5–0.9. No Phase 4–5 condition has a neighbour response with an interval above zero. So the earlier average wasn't hiding anything.

**Check yourself.**
1. Why is `beam_ranks` an argsort of an argsort? Try it on [0.3, −0.2, 0.9, 0.0].
2. Why compare with the same *rank*, not the same agent index?
3. If H8 had come out positive, which earlier conclusion would have changed?

## 11. Is the learning problem the bottleneck? (Phase 6b, H9)
**Idea.** If even an oracle signal isn't used, maybe reacting just isn't worth learning in this setup. Three things could make it not worth it, and each gets a "knob":
- **Short horizon (γ).** With γ = 0.9, rewards 10 steps ahead are worth 0.9¹⁰ ≈ 0.35 of a reward now; the effective horizon is about 1/(1 − γ) = 10 steps. A freeze also lasts 10 steps. So the payoff from noticing a freeze and covering for it is small and mostly in the "blurry" future. With γ = 0.99 the horizon is about 100 steps, the whole episode.
- **Short freezes (k40).** Train with freezes 4× longer, so reacting pays off for longer each time. To change only the length, keep the long-run frozen fraction the same: solve 40p / (40p + 1 − p) = 0.345 (the value for p = 0.05, k = 10), which gives p ≈ 0.013.
- **Credit (masked).** The reward is shared, so every agent gets the same advantage. A frozen agent's chosen action gets credit or blame for things it didn't do. The masked loss leaves frozen agents out of the policy loss. It uses the frozen flag only during centralised training (like the critic), never in an observation.
- **All three together, with the oracle input (`h_oracle_all`)**: the best case for reacting.

Each knob is applied to both naive (no extra input) and oracle. The question is whether the oracle-minus-naive gap opens up under a knob: if the information becomes useful only when reacting is worth it, that gap should grow.

**Code.** Only configs change: `configs/h_*_{g99,k40,masked}.yaml`, `h_oracle_all.yaml` (`train.gamma`, `env.freeze_prob`/`env.freeze_duration`, `train.mask_frozen_in_policy_loss`). The masked loss is in `mappo.py` (`MAPPO.update`, the `weight = acted[idx]` branch).

**Result.** H9 not supported (`grid_table_phase6.md`, `reaction_summary.csv`):
- With k40 or the masked loss, *plus the oracle*, the neighbour does push back: +0.0134 and +0.0075, intervals above zero. That's real but tiny (1–2% of a normal push), and the oracle-minus-naive return gap is never clearly positive at p ≥ 0.05, k = 10 or 20.
- γ = 0.99 raises return by about 6 in every cell, but its agents are at the force limit on 90% of calm steps (33% at γ = 0.9). Looking further ahead makes the energy cost worth paying, so the team saturates again. The oracle's gap under γ = 0.99 is clear only at p ≤ 0.02 and biggest at p = 0, so it isn't about freezes.
- k40 trades calm performance (−0.81 with no freezes) for robustness (+0.71 at p = 0.2, k = 20).
- Masking changes nothing clearly. All three together behave like γ = 0.99 alone.

The honest one-liner: better incentives create a tiny reaction, not a useful one, and the longer horizon mostly removes the spare force again.

**Check yourself.**
1. Compute 0.9¹⁰ and 0.99¹⁰. What does that say about how far ahead each agent "cares"?
2. Why match the frozen fraction for k40 instead of keeping p = 0.05? (Hint: what did Q1 say drives the loss?)
3. Why is the masked loss allowed under the stub's rules, but a frozen flag in the observation is not?
4. Why is the return still comparable across γ = 0.9 and γ = 0.99 runs? (Evaluation sums the undiscounted reward.)

## 12. Do the settings matter? (Phase 6c, sensitivity)
**Idea.** The learning rate and other settings were tuned by BenchMARL for balance *without* freezes. Maybe the mean input needs a different learning rate or more exploration to show its value. So `h_naive` and `h_mean_freeze` were retrained with a 3× learning rate and with an entropy bonus of 0.01 (the bonus rewards a wider, more random policy). Only 3 seeds each, so it's a rough check, not a full study.

**Result.** A 3× learning rate changes nothing (mean vs naive: −0.32 to +0.13, never clear). With the entropy bonus, the mean input is clearly better than naive in 4 of 18 cells (+0.73 to +0.96, all with freezes on). Its neighbour response is still about zero, so it's a better default, not a reaction. Three seeds and not pre-registered: a lead to re-test with 5 seeds, not a conclusion.

**Check yourself.**
1. What does the entropy bonus do to the policy's standard deviation over training? Where would you see it? (`action_std` in `train_log.csv`.)
2. Why is a 3-seed check weaker than the 5-seed results?

## 13. How to read the slide charts
- **Forest plots** (results slides): one row per condition, one panel per freeze setting. The dot is the mean over seeds, the bar is the 95% interval, the dashed vertical line is the reference condition. Two rows are "clearly" different only if their bars don't overlap.
- **Q1 chart:** left, return vs p, one line per k (bands = 95% intervals). Right, the same 18 cells vs the realised frozen fraction, with a dashed least-squares line.
- **Reaction chart:** per condition, three dots (neighbour, two away, three away), each with its 95% interval. Zero means "pushes exactly like a calm agent at that spot".

## 14. Practical
- Run `uv run pytest -q` and read each test name: can you say what it protects against?
- Train a short run yourself: `uv run python -m freeze_marl.train --config configs/naive.yaml --seed 9 train.total_frames=600000` and watch the log.
- Change one thing (e.g. `env.freeze_duration=20`) on the command line and predict the effect before running.
