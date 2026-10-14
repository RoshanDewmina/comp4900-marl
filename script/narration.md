# Narration script: COMP4900I Project D proposal

DRAFT IN PROGRESS: slides 11 and 14 are completed after the recovery runs finish.

Read this aloud over `slides/index.html`. *Italics are cues, not words to say.* Numbers match `results/summary/grid_table.md` and `results/summary/reference_policies.json`.

---

## Slide 1 — When a teammate freezes (target 0:45)

Hi, my name is Dewmina Silva Pulle, and this is my project proposal for COMP 4900I, Multi-agent Aspects of Deep Reinforcement Learning. I am doing Project D, which is about freeze events.

The short version: I train a team of agents that all share one policy, and then I make one of them randomly lose control for a while. I want to know how much the team suffers, and whether giving each agent some anonymous information about its teammates helps it cope.

I already have a working baseline and some preliminary results, and I will show those as I go. *Pause.*

## Slide 2 — Motivation (target 1:15)

Here is the motivation. When people train large teams of robots with reinforcement learning, a very common trick is parameter sharing. Every robot runs the same neural network, but each one feeds in its own sensor readings. That makes learning much more efficient, and it scales to big swarms.

But real robots are not perfect. A motor stalls for a second, a battery dips, a controller reboots. For a short time that robot is still there, still sensing and still "thinking", but its commands do nothing.

The rest of the team keeps going. So the question is: does the team notice, and can it make up for the missing teammate, *without talking*? In this project there is no communication channel at all. The only thing an agent has is its own observations.

## Slide 3 — Two research questions (target 1:00)

That gives me two research questions, which come straight from the project stub.

Question one: how does a trained, shared-parameter team degrade as the freeze probability *p* grows, and as the freeze duration *k* grows?

Question two: can I recover the lost performance by giving each agent information about the other agents, where that information has to be *anonymous* and *non-ordered*? Anonymous means no agent IDs. Non-ordered means it cannot depend on which teammate comes first in a list.

The stub also fixes some constraints: full parameter sharing, no communication, and the VMAS balance scenario, with wheel as an optional extra.

## Slide 4 — VMAS balance (target 1:30)

So, what is balance? VMAS is a vectorised multi-agent simulator from Cambridge's Prorok lab. It runs hundreds of copies of a 2D physics world in parallel on PyTorch tensors.

In balance, four agents sit under a long beam, and a heavy package sits on top of that beam. The agents have to carry the package up to a goal, *point at the green circle*, while gravity pulls everything down. If the beam or the package touches the floor, the episode ends with a penalty of minus ten.

Each agent's action is a continuous two-dimensional force. Each agent observes sixteen numbers: its own position and velocity, where the package, the beam and the goal are relative to it, and how the beam is moving and tilting.

The reward is shared by the whole team. Every step, everyone gets one hundred times how much closer the package got to the goal. An episode lasts one hundred steps, and I run six hundred episodes in parallel.

## Slide 5 — The freeze event (target 1:45)

Now my modification: the freeze event. *Point at the timeline.*

Each row is one agent, and time goes to the right. At every step, if nobody is currently frozen, a freeze starts with probability *p*, on an agent chosen uniformly at random. That freeze then lasts *k* steps. So here agent three freezes first, and later agent one, which shows it is not always the same agent.

While an agent is frozen, four things are true. *Go through the cards left to right.* It still perceives: it gets its normal observation, and it is never told it is frozen. It still decides: the shared policy produces an action as usual. But that action is not applied: the force is replaced by zero. Gravity and collisions still act on it, so a frozen agent sags under the beam. And finally, only one agent is frozen at a time: no new freeze can start while one is active.

In the code, this is a small subclass of the VMAS scenario. VMAS has a hook called *process action* that runs after the policy's action is set and before the physics step, and that is where I zero the force. I have unit tests that check the applied force is exactly zero, that the observation does not change, and that every agent gets frozen about equally often.

## Slide 6 — MAPPO with full parameter sharing (target 1:45)

My starting algorithm is MAPPO, multi-agent PPO, with full parameter sharing.

*Point at the diagram.* There is one actor network with one set of weights, theta. Each of the four agents feeds its own observation into that same network and gets its own force out. At execution time that is fully decentralised: no messages, nothing shared except the weights themselves.

During training there is also a centralised critic. It sees all four observations and estimates how good the current situation is, which makes the learning signal less noisy. But the critic is only used for training. The agents never use it when acting.

The policy is updated with PPO's clipped objective, which we saw in lecture six. I copied the hyperparameters from BenchMARL's tuned settings for VMAS, so I am starting from a configuration that is known to work.

One decision I want to point out: I wrote MAPPO myself, in about one hundred and fifty lines, instead of using the BenchMARL library. BenchMARL is great, but it adds a lot of layers, and I want to be able to explain every line of my project. The trade-off is the risk of a bug, which I manage with unit tests and by checking that learning is stable across seeds.

## Slide 7 — Experimental design (target 1:45)

Here is the experimental design. I wrote it down, including the hypotheses, before running the main experiments.

There are six training conditions. The *baseline* never sees freezes during training. *Naive* is the same network, but trained with freezes switched on, at p equals zero point zero five and k equals ten, which means some agent is frozen about a third of the time. Then the two recovery variants, *mean* and *set*, which I will explain in a minute, are also trained with freezes. And there are two controls: the same recovery variants trained without freezes. Those tell me whether any gain is really about freezes, or just about having more information.

Every trained policy is then tested on a grid: six values of p, from zero to zero point two, and three durations k: five, ten and twenty steps.

My main metric is the mean episode return. I also track the fall rate. Every cell uses a thousand episodes, and I train three seeds per condition, so the error bars are 95 percent intervals over seeds. One detail I like: the freeze schedule has its own random number generator, so every policy faces exactly the same freeze events. That makes the comparisons fair.

## Slide 8 — The baseline learns balance (target 1:15)

First result: the baseline learns. *Point at the chart.* This is the evaluation return during training for three seeds. They rise quickly in the first two million frames and then level off at around sixty. The three seeds are almost on top of each other.

To give that number a scale, look at the table. Random actions get about minus six. The heuristic policy that ships with VMAS gets about twelve. My baseline gets sixty point seven, averaged over seeds, and only about one percent of its episodes end with a fall.

One honest caveat: the package almost never actually reaches the goal within one hundred steps. That is true for every policy I tried, including VMAS's own heuristic, because the goal starts on average about one and a half units away. So success rate is not informative here, and that is why return is my main metric. Each training run took about sixteen minutes on my RTX 5070.

## Slide 9 — Degradation (target 1:45)

Now question one: what happens under freezes? *Point at the left chart.*

This is the baseline policy, which never saw a freeze in training, tested with freezes. Each line is a freeze duration. As p goes up, return goes down, and longer freezes hurt more. At p equals zero point zero five with ten-step freezes, return drops from about sixty point seven to fifty-five point two, roughly nine percent. In the harshest setting, p equals zero point two with twenty-step freezes, it drops to forty-six point six, about twenty-three percent lower. So my first hypothesis holds. The fall rate goes up too, but stays small, under three percent. Freezes mostly slow the package down rather than drop it.

*Point at the right chart.* Here is something I did not plan. When I plot the same eighteen cells against the fraction of steps on which some agent was frozen, they fall almost exactly on one straight line, with an R squared of zero point nine nine eight. That suggests what matters is the total time a teammate is frozen, not how it is split into probability and duration. I label this exploratory, since I did not pre-register it, and I want to test it properly in the final project.

## Slide 10 — Recovery idea (target 1:15)

So, how could we recover? The rule is: no communication, and any information about teammates must be anonymous and non-ordered.

I try two ways. *Point at A.* Option A is the simplest: each agent gets the average, over the other three agents, of their position relative to it and their velocity. That is only four extra numbers, and an average does not care about order.

*Point at B.* Option B is DeepSets. Each agent gets the full set of the other three agents' features, shuffled randomly every step. A small shared network, phi, encodes each row, and the results are summed. A sum gives the same answer in any order, so the network cannot rely on order even if it wanted to. Unlike the mean, it can learn what kind of summary is useful.

In both cases the summary goes into the shared actor alongside the agent's own sixteen numbers. The critic stays exactly the same, so the only thing that changes between conditions is what the actor sees. I unit-tested that swapping two teammates gives exactly the same input.

## Slide 11 — Recovery results (target 1:45)

*TO BE WRITTEN after the mean_freeze, set_freeze and control runs are evaluated.*

## Slide 12 — Timeline and risks (target 1:15)

Here is my plan. This week I built the environment, the baseline, the freeze model and the first results, and the proposal is due around October twentieth, which I still need to confirm. After the fall break I will act on the feedback, increase to five seeds, and run some sensitivity checks. November is for the deeper recovery study, and especially for understanding *why* things work or do not. If there is time I will repeat the main experiment on the wheel scenario. The final report, the packaged code and the defence come at the end of term.

The main risks, on the right. Success rate is basically zero for every policy, so I rely on return and fall rate. RL results vary between seeds, so I will use more seeds and always report intervals. My hyperparameters were tuned without freezes, so I will do a small learning-rate and entropy sweep. And if recovery does not work, that is still a valid answer to question two. I would then test why, for example whether the beam's tilt, which every agent already observes, already reveals the freeze.

## Slide 13 — AI use (target 0:45)

A note on AI use, which the course requires me to state. I used Claude Code, an AI coding assistant made by Anthropic. It helped set up the Python environment, wrote first drafts of the code and the unit tests, ran the training and evaluation scripts, and drafted the proposal, these slides and this script.

What stays mine is the choice of project and scope, checking the code and the results, and every decision I will defend in the Q and A. Every number I have shown comes from a logged run in my repository, with its run ID and configuration.

## Slide 14 — Summary (target 0:45)

*TO BE WRITTEN after the recovery results.*
