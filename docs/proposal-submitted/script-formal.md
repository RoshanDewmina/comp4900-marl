# Video script — Project D proposal (about 6–7 minutes)

Open `slides.html` in Chrome, press **F** for full screen, and use the **→** arrow key to move between slides. Read the text under each heading. You don't need to say it word for word; it's fine to say it in your own way.

---

## Slide 1 — Title

Hi, I'm Dewmina Silva Pulle, and this is my preliminary project design for COMP 4900I. I'm doing Project D on my own. The project asks a simple question: if a team of robots shares one policy, and one robot randomly stops responding for a while, can the team still do its job?

## Slide 2 — The environment

The environment is VMAS *balance*. Four robots stand under a long beam, and a heavy package sits on top. The team has to carry the package to a goal above them without letting it fall to the floor.

Each robot only sees its own local view: where it is and how it's moving, where the beam and package are, and where the goal is. There is no communication. Every step, each robot chooses a push force, and the whole team shares one reward: they get reward for moving the package closer to the goal, and a penalty if it falls.

All four robots use the same policy network, which is called parameter sharing. It's like one brain copied into every robot, each fed with its own view.

## Slide 3 — The complication

Now the twist, the freeze event. At every step, with probability *p*, one random robot freezes. The freeze lasts *k* steps, and only one robot can be frozen at a time.

The important part is what freezing means. The frozen robot still sees everything and still picks an action, but the simulator ignores that action and applies no push at all. Gravity still acts on it. And nobody is told about it, not the frozen robot and not its teammates. They can only notice from how things move.

## Slide 4 — The goal and why it matters

The goal stays the same: keep carrying the package, even when a teammate is frozen.

I have two questions. First, how much does performance drop as freezes get more frequent and longer? Second, can the team recover if each robot also gets information about its teammates that is anonymous, so no names or IDs, and unordered, so swapping teammates around changes nothing?

Why does this matter? Think of warehouse robots carrying a shelf, or drones lifting a parcel. In real life a motor can stall or a controller can restart for a second. If the others don't adjust, the load falls. Also, sharing one policy assumes every robot behaves the same, and a frozen robot breaks that assumption.

## Slide 5 — The baseline

My baseline is standard balance with no freezes, solved with MAPPO. MAPPO is just PPO, which we covered in the policy optimisation lecture, extended to many agents.

It has two parts. The actor is the shared network that picks each robot's action from its own view. The critic sees everyone, but only during training, to judge how good a situation is. That's centralised training with decentralised execution.

I picked MAPPO because it's the standard strong method for VMAS, and I'll take its settings from the BenchMARL benchmark so the baseline is fair. I picked balance because losing a pusher has a direct, visible effect: the package tips or falls.

## Slide 6 — How I plan to solve it

My plan has three steps. First, measure the damage: take the trained baseline and test it with freezes. Second, the simplest fix: train with freezes switched on, so the team gets used to them.

Third, my main idea: give each robot a summary of its teammates that hides who is who. I'll try two versions. One is just the average of the teammates' positions and velocities, and an average doesn't change if you shuffle the teammates. The other is DeepSets: run each teammate through the same small network and add the results up. A sum also doesn't care about order, but it can learn a richer summary.

If none of this helps, my backup plan is to find out why. For example, the robots might already be pushing at full strength, so there's no spare force to cover for a frozen teammate. Then I'd test a version where they have spare capacity, and try longer or more frequent freezes during training. A clear "no, and here's why" is still a valid answer.

## Slide 7 — How I will test it

To compare fairly, every method gets exactly the same test: freeze probabilities from zero up to 0.2, freeze lengths of 5, 10 and 20 steps, and the same random freezes for everyone.

"Better" means a higher team reward and fewer dropped packages at the same freeze rate. To make sure it isn't luck, I train each method five times and report averages with 95% confidence intervals. I'll also check that the new methods aren't worse when there are no freezes at all.

And to check that each part is actually needed, I train the average and DeepSets versions both with and without freezes. That tells me whether extra information helps in general, or helps specifically against freezes. Comparing with no extra information shows whether the DeepSets part is needed.

## Slide 8 — Timeline

This is a solo project, so I do everything. After feedback and the fall break, I build the baseline and add the freezes, then measure the effect of freezes in mid-November, work on the recovery methods through the end of November, and keep the backup plan in reserve. The defence video is due December 6 and the report and code December 11. Thanks for watching.
