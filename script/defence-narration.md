# Defence narration: COMP4900I Project D final defence

**Length:** about 3,720 spoken words (italic cues excluded): about 27 minutes at 140 words per minute, about 29 at 130. Pausing on the charts brings it to roughly 30. Recount with `uv run python scripts/narration_stats.py --path script/defence-narration.md`.

Read this over `slides/defence.html` (press F11 or the browser's full screen, then use the arrow keys). *Italics are cues, not words to say.* You don't have to read it word for word. It's written the way you'd say it, so if a sentence doesn't sound like you, change it. Every number matches the slides and `results/summary/`; if you change a number, check it there first.

---

## Slide 1 — When a teammate freezes (target 0:45)

Hey, I'm Dewmina Silva Pulle, and this is my final defence for COMP 4900I. I did Project D on my own, which is the freeze project.

So the one-line version: I've got a team of agents that all share one policy, there's no communication, and every now and then one of them just stops responding for a few steps. I wanted to know how much that hurts, and whether giving the agents some anonymous info about their teammates helps them deal with it.

## Slide 2 — Roadmap (target 0:50)

Here's the plan for the next half hour. I'll start with the setup: the environment, what a freeze is, and the learner. After that, the main results for both questions.

Then the part I actually spent most of my time on. Spoiler: the team never learns to react to a frozen teammate. So the second half is me trying to figure out why, one hypothesis at a time. And at the end I'll talk about what went wrong, how I worked, and how I used AI.

## Slide 3 — Motivation (target 1:00)

So why care? When people train big robot teams with RL, a really common trick is parameter sharing. Every robot runs the exact same network, it just gets its own sensor readings. It learns faster and it scales to big swarms.

But real robots aren't perfect. A motor stalls, a battery dips, a controller reboots for a second. For that moment the robot is still there, still sensing, still "deciding" stuff, but nothing it decides actually happens.

And the rest of the team just keeps going. So the question is, do they notice, and can they make up for it, without talking? Because in this project there's no radio at all. Each agent only has its own observations.

## Slide 4 — Two research questions (target 0:50)

So that gives me the same two questions I had in my proposal. Quick note on timing: I actually started early, so the baseline and the first experiments already existed when I handed the proposal in. The git history shows the real dates.

Question one: how does performance drop as freezes get more likely, that's p, and longer, that's k?

Question two: can I get that performance back by giving each agent info about the others, as long as it's anonymous, so no IDs, and non-ordered, so if you swap two teammates around nothing changes?

And the stub fixes the rest: full parameter sharing, no communication, and the VMAS balance task.

## Slide 5 — VMAS balance (target 1:15)

So this is balance. VMAS is a multi-agent physics simulator that runs hundreds of copies of a 2D world in parallel on the GPU or CPU.

You've got four agents under a beam, and a heavy package sitting on the beam. They have to carry the package up to the goal, *point at the green circle*, against gravity. If the beam or the package hits the floor, that's minus ten and the episode's over.

Each agent picks a 2D force every step. It sees 16 numbers: where it is, how it's moving, where the package and the beam and the goal are, and how the beam is tilting. And everyone gets the same reward: basically a hundred times how much closer the package got to the goal on that step. Episodes are 100 steps long.

## Slide 6 — The freeze event (target 1:15)

Now the twist. Every step, if nobody's frozen right now, there's a probability p that a freeze starts on a random agent, and it lasts k steps. Only one agent can be frozen at a time. That last rule was my choice; the stub just says "one random agent".

And here's the important bit about what frozen means. The agent still sees everything normally. The shared policy still picks an action for it. But the simulator throws that action away and applies zero force instead. Gravity still pulls on it, so it kind of sags. And nobody's told. Not the frozen agent, not its teammates. The only way to notice is from how things move.

For p = 0.05 and k = 10, which is my training setting, some agent is frozen about a third of the time.

## Slide 7 — MAPPO with full parameter sharing (target 1:20)

For the learner I used MAPPO, which is basically PPO from lecture 6 extended to teams.

There's one actor network, and all four agents use it, each on its own 16 numbers. That's the parameter sharing, and at execution time each agent only uses its own view, so no communication. Then there's a critic that sees all four observations together, but only during training, to judge how good a situation is. That's centralised training, decentralised execution.

The PPO part works like this. Every iteration, I run 600 episodes in parallel with the current policy. For each step I estimate an advantage, which is basically "was this better or worse than the critic expected", using GAE. Then the policy gets nudged to make good actions more likely and bad ones less likely, but the ratio between the new and old policy gets clipped, so one batch can't change the policy too much.

It's my own implementation, not BenchMARL. Claude Code drafted it, and I went through it line by line. The whole algorithm file is under 200 lines, so I can actually walk through every line. But I copied BenchMARL's tuned settings for VMAS, so the baseline is a standard one, not something tuned to look good.

## Slide 8 — How I built it (target 1:10)

Here's the whole codebase, more or less. The scenario file is where the freeze lives. It's a subclass of VMAS's balance scenario, and it also adds the team inputs and the energy cost I'll get to later. The MAPPO file has the rollouts, the advantage estimates and the PPO update. The networks file has the shared actor, the DeepSets encoder and the critic.

There's a script to train a run and one to evaluate it over the grid, plus a couple of diagnostics and one analysis script that makes every table and figure from the result files.

And everything's reproducible. Versions are pinned, seeds are fixed, and every run saves its config, its training log, its weights, and the git commit it was trained on.

## Slide 9 — Unit tests (target 1:00)

Because I'm making claims about the freeze, I wanted tests that pin those claims down. There are 24 tests.

The main ones: a frozen agent's force is exactly zero. Its observation doesn't change, only the physics does. A freeze lasts exactly k steps, only one at a time, and it's not always the same agent. The long-run frozen fraction matches the formula. And the freeze schedule doesn't depend on the policy, which matters a lot, because it means every policy gets tested on exactly the same freezes.

On the other side, there are tests that the team inputs really are anonymous and order-free, that the advantage calculation matches a hand calculation, and that with my extra options off, the scenario is exactly standard VMAS balance.

## Slide 10 — Experimental design (target 1:20)

Here's the design. The baseline never sees freezes in training. Naive is the simplest fix: same thing, but trained with freezes on. Then the two recovery ideas: mean, where each agent also gets the average of its teammates' relative positions and velocities, and set, where it gets all of them shuffled, through a DeepSets encoder.

And then the ablations. I also train mean and set without freezes, so I can tell if the extra info helps in general or specifically against freezes.

Every policy gets the same test: six values of p from zero to 0.2, three values of k, a thousand episodes per cell, same freezes for everyone. Five training seeds per condition, and I report the mean with a 95% interval. My rule, which I wrote down before running anything: a difference is "clear" only if the intervals don't overlap. Otherwise it's just suggestive.

## Slide 11 — The baseline learns (target 1:00)

First, a sanity check. Does the baseline actually learn balance? Yeah. These are the five seeds, and they all climb smoothly and end up in the same place.

For scale: random actions get about minus 5.8, VMAS's own hand-written heuristic gets 11.7, and my baseline gets about 61 with no freezes.

One thing that surprised me: success rate, meaning actually reaching the goal, is zero for every policy, even the heuristic. The goal is just too far away to reach in 100 steps. I checked that the goal detection works, and then switched to return and fall rate as my main metrics, and logged that change.

## Slide 12 — Q1: how much do freezes hurt? (target 1:40)

OK, question one. On the left is the baseline under freezes. Each line is a freeze length: light blue is 5 steps, darker is 10, darkest is 20. The x-axis is the freeze probability, and the shaded bands are the 95% intervals over the five seeds. They're really narrow, which is nice.

So it drops steadily. At my training setting, p = 0.05 and k = 10, return goes from about 61 down to 55.35, so about 9% worse. At the harshest setting, p = 0.2 and k = 20, it's down to 46.89, about 23% worse. And longer freezes always hurt more.

But the right plot is the part I like. It's the same 18 cells, but now the x-axis is just the fraction of time someone was frozen. And they all land on one straight line. R squared is 0.998. So basically, it doesn't matter if you get lots of short freezes or a few long ones. What matters is the total time a teammate is frozen.

Also, the package almost never falls in standard balance. Freezes just slow it down.

## Slide 13 — The recovery idea (target 1:00)

So, question two. The idea is to tell each agent about its team without saying who's who.

Option A is just the mean of the other three agents' relative positions and velocities. Four extra numbers. An average doesn't care about order, so that's automatically non-ordered.

Option B is DeepSets. You run each teammate's row through the same small network, then add up the results. A sum doesn't care about order either, but the network can learn a richer summary, like "someone below me isn't pushing". And I shuffle the rows every step just to be safe.

The critic stays the same in every condition, so the only thing that changes is what the actor sees.

## Slide 14 — Does it help in standard balance? (target 1:30)

And the answer in standard balance is no. These are three cells: no freezes, the training level, and the harshest one. Each dot is the mean over five seeds and the bar is the 95% interval.

First surprise: naive, which is trained with freezes, is actually worse than the baseline. In all 18 cells, and clearly in 16. I really expected that one to help.

Second: mean and set are basically on top of naive. The differences are between minus 0.56 and plus 0.23, and never clearly better.

The controls are kind of interesting though. Mean trained without freezes is the best policy with no freezes, but its edge disappears once freezes get heavy. And set trained without freezes is the most fragile. It seems to learn to rely on its teammates, and that breaks when one of them stops pushing.

## Slide 15 — Why nothing recovers (target 1:10)

So why? I measured how hard the agents push. And with nobody frozen, the baseline's agents push upward at more than 95% of their limit on 98% of steps. Every policy in standard balance looks like that.

And it's not because the load is heavy. Four agents can push about 2.8 in total, and the beam plus package only weigh 0.5. They max out to go faster, because the reward pays for progress every step.

So if everyone's already flat out, there's no spare force to cover for a frozen teammate. It doesn't matter what you tell them. Honestly, that was kind of a relief, because it's a property of the task, not a bug in my learner.

## Slide 16 — The backup plan (target 1:20)

This is exactly the backup plan from my proposal: if nothing helps, find out why, and then test a version where the agents have spare capacity.

So I needed a setting where pushing harder is possible but not always worth it. Before running anything, the candidate settings and a rule for picking one were written down. The rule: the force-limit fraction has to be under half, a freeze has to cost at least 5%, and the team still has to make at least half the progress it makes in normal balance.

The energy cost, which charges the team for force, passed at 0.3. The force-limit fraction dropped from 98% to about 23%. The speed cap failed, and I'd actually predicted that in writing: three agents can already reach the capped speed, so losing one barely matters. I ran the main study on fresh seeds, so the seed I used to pick the setting isn't reused.

## Slide 17 — With spare force (target 1:20)

Same kind of chart as before: three cells, one row per condition. Note the returns are lower here because they include the energy cost, so you can't compare them with the standard ones.

And here, things change. With spare force, freezes actually hurt more: the baseline drops by 19% at the training level and by half at the harshest setting, and the package starts falling.

And now training with freezes really helps. Naive beats the baseline in all 18 cells, 12 of them clearly. And it drops the package way less.

But the team information still adds nothing on top. Mean and set are within about 0.4 of naive everywhere, never clearly different. So that's my answer to question two, and it's a no in both settings.

## Slide 18 — Sturdier in advance (target 1:00)

So how does freeze training help, if the extra information doesn't? I checked whether the other agents push harder when someone freezes. They don't. The change is basically zero.

What changes is the default. Freeze-trained agents just push harder all the time, 0.77 versus 0.73 on average, and they're at the force limit about a third of the time instead of about a fifth. And they drop the package way less: a fall rate of 0.011 instead of 0.092.

It's like carrying a sofa with friends who might let go. Basically you grip tighter the whole time.

## Slide 19 — Is it missing information? (target 1:00)

The next obvious question was: maybe the mean and set inputs are just too weak a signal. A frozen teammate only sags a little, so maybe the agents can't tell.

So I cheated on purpose. I gave the agents an oracle input: one number that says what share of their teammates is frozen right now. Still anonymous and order-free, but it's privileged info, so it's an upper bound, not a solution.

And even that didn't do it. Return is basically the same as naive, 18.06 versus 18.10 at the training level, and not clearly different in any cell. When a teammate freezes, the others change their force by 0.007, and the interval includes zero. So even with a perfect signal, they don't react. Which means the problem isn't missing information.

## Slide 20 — Did my measure hide a reaction? (target 1:00)

Then I got a bit suspicious of my own measure. Up to here I'd been averaging over all the unfrozen agents. But picture the frozen agent at the left end of the beam. The agent right next to it might push harder, and the one at the far end might ease off to keep the beam level. Average those two together and you get zero, even though there's a real reaction.

So I added a better measure, and again the prediction got written down first. At every step I rank the agents left to right along the beam. Then I compare each unfrozen agent with what an agent in the same spot normally does when nobody's frozen. *Point at the orange dots.* Orange is the agent right next to the frozen one, blue is two places away, grey is three away.

And for naive and the oracle, the neighbour's change is basically zero: plus 0.0001 for naive, and plus 0.006 for the oracle, with an interval that crosses zero. For scale, a normal upward push is somewhere around 0.6 to 0.9. So no, my old measure wasn't hiding anything. They really don't react.

## Slide 21 — Is it the learning problem? (target 2:20)

So if it's not information, maybe reacting just isn't worth learning in my setup. I came up with three reasons that could be true, and tested each one.

One: the horizon. With gamma 0.9, the agents basically only care about the next ten steps or so, and a freeze also lasts ten steps. So I trained with gamma 0.99, which looks about a hundred steps ahead.

Two: the freezes are short. So I trained with freezes four times longer, k = 40, but rarer, so the total frozen time stays the same.

Three: credit. The reward is shared, so the frozen agent gets blamed or credited for stuff it didn't do. So I left frozen agents out of the policy loss.

Each one with and without the oracle, plus all three at once. *Point at the chart.*

And here's what happened. With longer freezes or the masked loss, plus the oracle, the neighbour does start pushing back a little. It's statistically real, but it's tiny, about 1 to 2% of a normal push. And it doesn't show up in the return. The oracle's advantage over naive is never clearly positive at the freeze levels I care about. So H9 is not supported either.

The gamma one surprised me though. Gamma 0.99 jumps the return by about 6 everywhere, *point at the blue rows*, and the package hardly ever falls. But not because they react. They push at the force limit 90% of the time again, versus a third of the time before. When you look further ahead, paying the energy cost to go faster is worth it. So the longer horizon kind of brings back the original problem: no spare force. Honestly, I didn't predict that one, and it means part of my headroom was just the short horizon.

And the long freezes are a trade-off: about 0.8 worse with no freezes, but clearly better when freezes are heavy.

## Slide 22 — A quick settings check (target 0:50)

Last check. All my settings came from BenchMARL, tuned for balance without freezes. So maybe the mean input just needs different settings to show its value.

I retrained naive and the mean version with a three times higher learning rate, and with an entropy bonus, which makes the policy explore more. Three seeds each, so this is rough.

The learning rate changed nothing. But with the entropy bonus, the mean input was clearly better than naive in 4 of the 18 cells, all with freezes on. It's three seeds, and it wasn't a pre-registered hypothesis, so I'm calling it a lead, not a result. And when I checked, it's still not a reaction. It's a better default again.

## Slide 23 — Answers (target 1:00)

So, putting it together.

Question one: freezes cost return smoothly, almost exactly in proportion to how long a teammate is frozen.

Question two: anonymous team information doesn't bring the performance back. If there's no spare force, nothing helps. With spare force, training with freezes helps, but the mean, DeepSets, and even the oracle add nothing at the tuned settings. The one exception is that small entropy lead.

And the why: the team never learns a useful reaction. Better incentives only create a tiny push-back, and a longer horizon just makes them max out again.

## Slide 24 — What went wrong (target 1:20)

OK, so what went wrong. Honestly, quite a lot.

First, my hypotheses were wrong. I really expected freeze training and team info to help in standard balance, and neither did. I only understood why after I added the force diagnostic.

Second, success rate turned out to be useless, because it's zero for everything. I had to change my main metric early on, and I logged that as a dated change in my design file.

Third, my first idea for adding spare force, the speed cap, didn't work.

And then the boring engineering stuff. WSL on Windows shuts down its Linux VM when you close the last terminal, and that killed three training runs at about 7.9 million out of 10 million frames. I had to rerun them, and now everything long runs inside tmux. A script lost its executable permission after I edited it from Windows, which stopped a whole queue. And my early runs saved the git commit at the end of training instead of the start, so I went back and checked that the algorithm code didn't change in between.

## Slide 25 — How I worked (target 1:00)

The thing I'd definitely keep is writing the prediction down before running the experiment. Most hypotheses went into my design file and got committed before the runs. The few ideas that came from looking at results, like the force diagnostic, are labelled exploratory. And when something changed, it got a dated note instead of an edit. Which is good, because pretty much every hypothesis flopped, and I couldn't quietly change the plan.

Second, paired tests. Every policy sees exactly the same starts and the same freezes, so small differences are real and not just luck.

And third, when something didn't work, I measured why instead of trying random fixes. My main takeaway is that "it didn't work" isn't worth much until you know why. Most of this project is me finding out why.

## Slide 26 — Limits and next steps (target 1:00)

Some limits. It's one task, and most conditions use one training freeze level. Five seeds can rule out big effects but not small ones. And the headroom reward includes the energy cost, so you can't compare those returns directly with standard balance.

If I had another month, the first thing I'd try is difference rewards. That means paying each agent the team reward minus what the team would've got if that agent had been frozen. And the neat thing is a freeze is exactly the "do nothing" action, so the simulator can actually compute that. It's basically a new algorithm though, so it didn't fit. After that: training over a range of freeze lengths, the wheel scenario, and maybe project E, where the agents go blind instead of frozen.

## Slide 27 — How I used AI (target 0:50)

As the course requires, here's how I used AI. I used Claude Code, which is Anthropic's coding assistant. It set up the environment, wrote first drafts of the code and the tests, ran the training and analysis on my PC, and drafted the report, the slides, and this script.

I chose the project and the scope, made the main calls, and went through the code and results so I can explain all of it. Every number I've shown comes from a logged run in the repo, and the charts on these slides are drawn straight from the result files.

## Slide 28 — Summary (target 0:30)

So that's it. Freezes cost a predictable amount of return, and no amount of anonymous team info taught my agents to cover for a frozen teammate.

The code, the data and the report are all on GitHub. Thanks for watching.
