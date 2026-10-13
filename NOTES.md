# COMP4900I – MARL project notes (written 2026-10-13)

## Status
- Chosen: **D (freeze)** on VMAS **balance** first. Solo (allowed per Lecture 1).
- **F (LongPacMan)**: for fun, separate, feasibility only until D has a baseline.
- Compute: roshan-pc-1 was offline in Tailscale at 2026-10-13 (last seen ~1h before). Nothing installed yet; baseline waits for the PC.

## Open items (need confirming, not assumed)
- Proposal deadline: Lecture 9 (Oct 7) said "20th?" — likely Oct 20, phrased as a question. Confirm with the TA.
- Whether a solo student still has to join a "project team" in Brightspace (Tools > Groups, 44 teams).
- TA (from Sep 16 announcement): Adam Koziak, adamkoziak@cmail.carleton.ca, office hours Tuesdays 9:00-10:00 AM on Zoom. Professor Zinovi Rabinovich office hour: Wednesdays 11:30-12:30 after class (in person or MS Teams).
- Gradebook (checked 2026-10-13) already has three unreleased items: Preliminary Project Design, Project Outcome Defence Video, Project RnD Report. Their assignment folders return "not found" for students, so they are not visible/released yet. No "demo" item exists.
- Rubrics are not published yet (professor said he is changing them).

## Proposal contents (per Lectures 1 and 9)
Document plus a short recorded video (~15-20 min, talk over slides):
1. The specific problem.
2. Starting algorithm.
3. How you will test it (experiments).
4. Team members and responsibilities (solo: just you).
Graded on what you learn, not on reaching the end goal.

## D – freeze project plan
Question (from Project-D-definition): performance of a parameter-sharing, no-communication MARL on VMAS balance (or wheel) as a function of a "freeze" probability; can the algorithm recover?

Freeze event: at random intervals one random agent (not always the same) loses control for k steps. It still receives normal observations and picks an action, but the chosen action is replaced by the default zero-acceleration action.

Stages:
1. Baseline: MAPPO-style training on balance with full parameter sharing, no freezes. Establish reward/success numbers and seeds.
2. Degradation curve: run the trained policy (and retrained ones) under freeze probability p and duration k sweeps. Report return and success vs p.
3. Recovery: let agents observe anonymous, non-ordered info about the others (e.g. mean or sum over other agents, or a permutation-invariant pooling). Retrain with freezes on, compare to stage 2.
4. Stretch: same study for E (blind agent), or for wheel.

Implementation notes (from docs fetched 2026-10-13, not yet tried):
- VMAS scenarios subclass BaseScenario; `process_action` is an optional hook, which is where a freeze can zero an agent's action.
- BenchMARL runs VMAS tasks (`task=vmas/balance`, `algorithm=mappo`) and has a documented path for custom tasks (examples/extending/task).
- Not verified: balance's observation layout, and how BenchMARL handles shared critic parameters.

## F – LongPacMan feasibility (spike result)
- The pacman.holenet.info link in the project stub is **The Pac-Man Dossier** (a written guide to the original game, v1.0.27, 2015). It describes ghost rules but is **not a simulator** and has no source code or API.
- Ghost rules from the Dossier: modes (chase, scatter, frightened) switch on timers; ghosts cannot reverse at will and choose direction only at intersections; each ghost has its own chase target (Blinky targets PacMan, Pinky 4 tiles ahead, Inky uses Blinky + PacMan, Clyde chases until 8 tiles away).
- So F needs an environment from somewhere: write a small grid PacMan following the Dossier's rules, or find an existing one. I did not find a verified existing Python env with learnable ghosts (web search was inconclusive). The CS188 Berkeley Pacman framework is the likely candidate, but I have not confirmed it.
- Two training stages are needed: a strong PacMan (the stub says "best PacMan trained in the standard environment"), then ghosts trained against it. The stub notes a 2025 team (Airuehia, Tu, Ding) got close but did not fully solve it.
- The past defence recording has no captions, so I could not search it. Watch it for the environment they used: https://mediaspace.carleton.ca/media/COMP5801G+2025+--+Project+Defence+--+Near+Win+PackMan/1_chxjizl3
- Verdict: feasible only as a small research spike. Do not start until D has a baseline.

## Draft email to the TA
Subject: COMP4900I project idea — Project D (freeze), solo

Hi Adam,

I'm planning to do Project D (agent freeze in a parameter-sharing MARL on VMAS balance) as a solo project, which the professor said was fine in Lecture 1. I'll measure performance as a function of freeze probability and duration, then try to recover performance by giving each agent anonymous, non-ordered information about the others.

Could you let me know if the scope looks right, whether the proposal deadline is Oct 20, and where to submit the document and the recorded video? Also, do I need to join a project team in Brightspace even though I'm working alone?

Thanks,
Roshan
