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

### What the pilot taught us (all exploratory, all on 3-rank Leduc)

1. **The better detector from the quick test reads nothing beyond "weak hand" + "about to raise".** At a situation where
   the network sometimes bluffs, compare its raises with its quiet moves (same cards, only the private number differs).
   A detector that adds up a hand signal and a raise signal moves the same way for weak and strong hands, so it is right
   for one and wrong for the other: 50%. The quick test's better detector scores 50 to 52% at every layer (script 05).
2. **First version of the main test looked great and was mostly wrong.** A reader trained on the mismatch between hand and
   move scored 86% in the last layer (script 05), then 92% after balancing usual and unusual raises. But an untrained
   network scored 59 to 75%, which should not happen.
3. **Cause: the private number.** Low numbers always folded and high numbers always raised. Bluffs are rare, so they always
   sat at the very top of the number line. Fix: every situation gets its own random order of moves along the line. The
   untrained network then falls to chance and the trained one to 64 to 69%.
4. **Second loophole: how often the network raises in that spot.** That alone scored up to 63%. Fix: compare weak and strong
   hands only at equal raise odds (matched weights). Raise odds alone now score exactly 50%.
5. **After both fixes** (script 06): last layer 65% [59, 70] and 66% [58, 73] in two separate sets of 6 networks, 12 of 12
   networks above half. Untrained 42 to 49%. Splitting the same situations by who acts or by facing a bet gives 58 to 62%,
   so the signal may be a general habit of the network and not special to bluffing. Unproven either way.

The numbers in points 2 and 3 came from earlier versions of scripts 05 and 06; the versions in git give the final ones.

**OpenSpiel `universal_poker`** accepts our limit betting with `bettingAbstraction: fcpa` (moves: fold, call, bet), so it can
probably check the 5- and 8-rank games. To be confirmed in stage 2.

### The pilot's 65% does not hold up (found by an independent code review, then confirmed here)

- **Flaw.** When facing a bet, a weak hand's alternative to raising is mostly *folding*; a strong hand's is mostly
  *calling*. So the step "raise minus quiet" differs between weak and strong hands even with no bluff signal at all.
- **Check.** Same test, same networks, but the reader sees only which move was made: 64% and 65%. Only "raise" combined
  with the public card: 65% and 64%. The last hidden layer: 65% and 64%. The dull readers explain all of it.
- **Conclusion.** Point 5 above is withdrawn. The pilot gives no evidence for a signal beyond hand and move. It does not
  show there is none, either: the test was not clean enough to tell.
- **Fix.** Compare a weak and a strong hand inside the *same* public situation, with the *same* quiet move. Then anything
  public, and the move itself, cancels out.
- The review also found that the interval code failed when a resample had no usable comparison. Fixed with the redesign.

### Main test redesigned, then rehearsed on a game outside the study

- **Too few clean comparisons at one stake.** Same public situation, same quiet move, a weak and a strong hand that both
  mix: 18 spots in the 5-rank game, 26 in the 8-rank game, 4 in all of Liar's Dice. At 12 stakes: 52 and 90. More raises
  per round or a 13-rank deck added little.
- **Second leak, caught by our own tests.** A made-up network with only dull signals still scored about 60%, because weak
  hands sometimes fold, so "how often does it raise" can be counted two ways. Fix: only use tables where nobody has bet
  yet. The network can then only check or bet, and folding doesn't exist. Also, the two hands' betting odds must be within
  25 points of each other.
- **The made-up dull network** (hand, bet, table, four odds codes, confidence) now scores 52 to 53%. A planted bluff signal
  scores 100%.
- **New rule: new cards.** A network with a separate betting code for each card would pass on cards the reader has seen
  (99%) and fail on cards it hasn't (50%). Only the second counts as "a bluff signal".
- **Rehearsal** (script 09): six type A networks on 6-rank Leduc at 12 stakes, exact loss 0.05 to 0.06 chips per hand.
  Last layer: 62% [54, 69] on familiar cards, 53% [47, 59] on new cards. Untrained 50 to 53%. Dull readers at or below
  50%. If the real study looks like this, the answer will be close to "no".
- **Slow runs.** The test suite once hung for over a minute using 10 seconds of CPU: other jobs had pushed the machine's
  load to about 300. Since then our jobs run at low priority with 3 processes. A library solver was also replaced by our
  own (checked against the library), because the test needs thousands of tiny fits.
