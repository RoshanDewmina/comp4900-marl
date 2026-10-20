# Video script — Project D proposal (about 6–7 minutes)

Open `slides.html` in Chrome, press **F** for full screen, and use **→** to go to the next slide. This is a guide, not something to read word for word. If you say it a bit differently, that's better.

---

## Slide 1 — Title

Hey everyone, I'm Dewmina, and this is my preliminary project design for 4900I. I'm doing Project D, and I'm doing it solo.

So the basic question is pretty simple. Say you've got a team of robots that all share the same policy, and one of them just randomly stops responding for a bit. Can the rest of the team still get the job done?

## Slide 2 — The environment

Okay, so the environment is VMAS *balance*. You've got four robots under this long beam, and there's a heavy package sitting on top. The team has to get that package up to the goal, which is that red circle there, without dropping it on the floor.

Each robot only sees its own stuff: where it is and how it's moving, where the beam and the package are, and where the goal is. They can't talk to each other at all. Every step, each one picks how hard to push, and they all share one reward. So they get rewarded for moving the package closer to the goal, and they get penalised if it falls.

And the important part is that all four use the exact same network. That's parameter sharing. I kind of think of it as one brain copied into every robot, and each copy just gets its own view.

## Slide 3 — The complication

So here's the twist, which is the freeze event. Every step there's some probability *p* that a random robot freezes, and it stays frozen for *k* steps. Only one robot can be frozen at a time.

Now, what "frozen" means is actually the interesting bit. The robot still sees everything, and it still decides what it wants to do. But the simulator just ignores that, and the robot doesn't push at all. Gravity still acts on it though. And nobody gets told, not the frozen robot and not its teammates. The only way they could notice is from how things are moving.

## Slide 4 — The goal and why it matters

The goal doesn't change: keep carrying the package, even when one of your teammates is frozen.

I've got two questions. First, how much worse does the team do as freezes get more common and longer? And second, can we get that performance back if each robot also gets some info about its teammates? But that info has to be anonymous, so no IDs, and it has to be unordered, so shuffling the teammates around doesn't change anything.

Why do I care? Honestly, think about warehouse robots carrying a shelf together, or a few drones lifting one parcel. In real life a motor stalls or a controller restarts for a second, it happens. And if the others don't adjust, the whole thing falls. Plus, sharing one policy kind of assumes every robot behaves the same, and a frozen robot breaks that.

## Slide 5 — The baseline

So for the baseline, it's just normal balance with no freezes, and I'm solving it with MAPPO. MAPPO is basically PPO, which we saw in the policy optimisation lecture, but for multiple agents.

There are two parts. The actor is the shared network that picks each robot's action from its own view. Then there's the critic, which gets to see everyone, but only during training, just to judge how good things are going. So that's centralised training, decentralised execution.

I went with MAPPO because it's pretty much the standard strong method for VMAS, and I'll take the settings straight from the BenchMARL benchmark, so I won't be tuning the baseline myself. And I picked balance because when you lose a robot that's pushing, you actually see it: the package tips or falls.

## Slide 6 — How I plan to solve it

So my plan is three steps. First, just measure the damage. Take the trained baseline and throw freezes at it.

Second, the simplest fix: train it with freezes turned on, so the team gets used to them.

And third, the main idea. Give each robot a little summary of its teammates that hides who's who. I'll try two versions. The first is just the average of where the teammates are and how fast they're moving, and an average doesn't care what order they're in. The second is DeepSets: you run each teammate through the same small network and add everything up. A sum also doesn't care about order, but it can learn something a bit richer than a plain average.

If none of that works, the backup plan is to figure out *why*. One guess I have is that the robots might already be pushing as hard as they can, so there's literally no spare force to cover for someone. In that case I'd try a version where they've got some spare capacity, like a small cost for pushing, and also try longer or more frequent freezes during training. And honestly, if it still doesn't work, a clear "no, and here's why" is still an answer to the question.

## Slide 7 — How I will test it

To keep it fair, every method gets the exact same test. Freeze chances from zero up to 0.2, with a thousand test episodes each, freezes that last 5, 10 or 20 steps, and the same random freezes for everyone.

"Better" just means a higher team reward and fewer dropped packages at the same freeze rate. And so it's not just luck, I train each method five times and report the average with 95% confidence intervals. I'll also make sure the new methods aren't worse when there are no freezes at all.

And to check that each part actually matters, I train the average and the DeepSets versions both with and without freezes. That way I can tell if the extra info just helps in general, or if it actually helps with freezes specifically. And comparing against no extra info at all tells me if the fancier DeepSets part is actually needed.

## Slide 8 — Timeline

This is a solo project, so it's all me. After feedback and the fall break, I'll build the baseline and add the freezes, then measure the freeze effect in mid-November, work on the recovery methods through the end of November, and keep the backup plan ready in case I need it. Then the defence video is December 6th, and the report and code are December 11th. That's it, thanks for watching!
