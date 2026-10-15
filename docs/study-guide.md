# Study guide: understand every part before the defence

Work through this in order, with the code open. Each section has the idea, where it lives in the code, and self-check questions. Answer them out loud without notes; if you can't, reread the code and ask me. Line numbers are for commit 286ec58 and may shift slightly.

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

## 10. Practical
- Run `uv run pytest -q` and read each test name: can you say what it protects against?
- Train a short run yourself: `uv run python -m freeze_marl.train --config configs/naive.yaml --seed 9 train.total_frames=600000` and watch the log.
- Change one thing (e.g. `env.freeze_duration=20`) on the command line and predict the effect before running.
