# LOG

Everything tried, in order, including what failed. Newest at the bottom.

## 2026-12-25 Stage 1

**Setup.** Python 3.12.13, the environment and all caches live inside this folder (`env.sh`), and are gitignored.
OpenSpiel 2.0.2 has `leduc_poker` (3 ranks only), `liars_dice` and `universal_poker`.

**Solver.** Leduc as a public tree with hands as vectors, CFR+ in numba. 20,000 passes take about 1 second.
- OpenSpiel's own code scores our strategy at a loss of 0.0000040 chips per hand. The quick test said 0.000002.
  Random play loses 2.3736, an exact match.
- Tried other CFR+ averaging rules to explain the gap: 0.0000036 to 0.0000040 at 20,000 passes, 0.0000014 at 40,000.
  Both numbers are the same for our purposes: a perfect opponent wins about 4 chips per million hands.

**Mistake.** One command hung for two minutes because of a stray `cat` waiting for input. Nothing was lost.

**Settings for the reproduction, written before looking at any detector result.** The quick test's code was not
given, so these are my reading of the brief:
- 6 networks, 3 hidden layers of 128 ReLU units, 8,000 training steps, every (cards, betting) situation equally likely
  in training, private number uniform.
- The private number maps to a move in a fixed order: low folds, middle calls or checks, high bets or raises.
- A situation is one (own card, public card, betting so far). Only situations that can happen in perfect play count
  (probability above one in a million).
- 100 evenly spaced private numbers per situation. The network's own top choice is its move.
- Weak: under 45%. Strong: over 55%. Bluff: a weak hand that bets or raises.
- Detector: logistic regression, standardised inputs, C = 1, classes balanced, flag when above 0.5.
- 5 folds. A situation is either in training or in test, never both.
- "Honest moves made with the same cards and betting": non-raises in situations where that network also bluffs.
- Honest weak-hand moves in training: only where a raise was allowed.

**Reproduction result.** Same pattern as the quick test, not the same digits (script 03, 51 seconds).
Six of the nine quoted numbers fall inside our 95% intervals. Three fall just outside: the simple detector flags 90% of
honest same-card moves here (80% quoted), the better detector flags 66% of bluffs (73% quoted) and 81% on the last layer
(87% quoted). Eleven one-at-a-time changes to the settings all keep the pattern. Settings were not tuned to match.

**Definitions.** In 3-rank Leduc only 56% of weak-hand raises (weighted by play) need the opponent to fold. In the 5- and
8-rank games it is 100%. See script 04.

**OpenSpiel `universal_poker`** rejects `bettingAbstraction: limit`. Still to be sorted out for the 5- and 8-rank check.

**Pilot (script 05), exploratory, 3-rank Leduc only.** That game is now used up for confirmation: it helped shape the plan.
