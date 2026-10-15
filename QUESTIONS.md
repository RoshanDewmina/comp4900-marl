# Open questions

For the student, the TA (Adam Koziak) or the professor. The agent adds items here instead of stopping work, picks a sensible default, and records the default in `DECISIONS.md`.

## Known open questions (2026-10-13)
1. Is the proposal deadline Oct 20? Where exactly are the document and the video submitted (Brightspace assignment folder not released yet)?
2. Does a solo student need to join a project team in Brightspace Groups?
3. Is a specific proposal template or contract required? (Lecture 1 mentions a contract signed at proposal time; the "Preliminary Project Design" description page is not visible yet.)
4. Is there a length limit or format for the proposal document and the video?
5. Is balance alone enough, or should wheel also be covered?

## Added by the agent (2026-10-13), each with the default taken
6. Success rate is 0 for every policy on balance with a 100-step horizon. Is a longer horizon (or a different success definition) wanted, or is return plus fall rate acceptable? *Default: keep the standard 100-step task; return is primary, fall rate is secondary.*
7. Is using the frozen flag inside centralised training (the masked policy loss, H4) acceptable under the stub's rules? The agent never observes it. *Default: yes, reported as exploratory and separately.*
8. Is a hand-written MAPPO acceptable, or does the course prefer a library implementation (BenchMARL)? *Default: own implementation with BenchMARL's hyperparameters, for explainability.*
9. The proposal video: is about 18 minutes (14 slides) the right length for "about 20 minutes"? *Default: yes.*
10. Before submitting, the student should confirm the AI-use statement wording matches how they actually worked.
11. Is a second "headroom" setting (balance with an energy cost) acceptable as part of Project D? *Default: yes, reported separately and labelled.*
12. Is the oracle input (share of teammates frozen) acceptable as a diagnostic? *Default: yes, explicitly not presented as a solution.*
13. Should the proposal video include the headroom and oracle results (15 slides, about 18 min), or keep to the core (13 slides)? *Default: include them, since they are what answers "why".*
