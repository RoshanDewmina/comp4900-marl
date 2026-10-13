# Project stubs from Brightspace (Course Projects > Project Ideas/Stubs)

Verbatim-as-read on 2026-10-13. Text files were displayed in the Brightspace viewer.

## Project D (SELECTED)
Consider a MARL that uses full parameter sharing (swarm-like behaviour), but no communication, and is capable of solving at least one of the following scenarios of VMAS:
* balance
* wheel

Now, modify the scenario so that at random intervals one random agent (not necessarily the same) loses control for 'k' steps -- a freeze event. More specifically, while the "frozen" agent continues to receive its usual perceptions and makes an action decision, the chosen action is not implemented. Instead, a default "zero-acceleration" action takes affect.

Goal: What will be the performance of the solution algorithm under these conditions as a function of the "freeze" probability? Can you modify the algorithm to recover the performance? You can expand the sensory input of the agent to include information about other agents, but this information should be anonymous and non-ordered.

## Project E (not selected; possible stretch)
Same as D, but at random intervals one random agent loses perception for 'k' steps -- a "blind" event. The blinded agent's chosen actions continue to be implemented as usual, but its observations are supplanted by a neutral "all-zeros" signal or "white noise". Goal: performance as a function of the "blind" probability; modify the algorithm to recover; the (non-blinded) sensory input may include information about other agents, but it must be anonymous and non-ordered.

## Project F, LongPacMan (not part of the graded project; for-fun feasibility only)
Consider PacMan environment. https://pacman.holenet.info/ (this is the "Pac-Man Dossier" written guide, NOT a simulator).
Normally RL is applied on the PacMan side. Here MARL is applied on the side of the Ghosts.
Goal: Assuming ghost rules of motion are limited as per the PacMan Dossier, can we teach the Ghosts to play against the best PacMan (trained in the standard environment) so as to maximise the time a level is played? Can we create a strategy for Ghosts that forces an adaptive PacMan to learn to play as long a game as possible in the standard environment?
Extension of the Winter 2025 project "The Agony of Defeat: MARL for Near-Win PacMan Capture" by Paul Airuehia, Tony Tu, Jingyu Ding.

## Projects A, B, C (communication; not selected)
A: Multiple speakers know their relative position in space. The listener does not know this and must learn to fuse guidance from multiple sources; order of arrival is scrambled. Goal: algorithm so speakers and listener learn to communicate; show a speaker's identity or spatial position is coded in the learned message.
B: Speakers aware of relative positions; listener also recognises them. Order of arrival fixed, each message clearly from a specific speaker. Random communication failures sometimes block one speaker's message; non-blocked speakers detect this and contribute independently (no central decider) to the blocked speaker's channel; contributions superimpose. Goal: learn to communicate; show the speakers' contribution strategies to the blocked channel are correlated.
C: As B, but arrival order is fixed without speaker ids a priori; failures can block one or more speakers so the number of messages varies. Goal: show how communication strategy and performance depend on the probability of communication failure.
