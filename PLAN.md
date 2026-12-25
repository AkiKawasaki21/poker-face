# PLAN

Written before any full run. It assumes the picks in DECISIONS.md (bluff definition B, 12 stakes) and waits for the
author's OK at STOP 1. Any later change goes in section 13 with its date and reason.

## 1. The question, made testable

A detector can catch bluffs by adding up two ordinary signals: "my hand is weak" and "I'm about to bet". That is enough to
pass the usual checks, so a high catch rate proves nothing. We ask:

1. **Is it there?** When the network bets, do its activations differ between a bluff and an honest bet, beyond the hand,
   the move, the table, how often it bets that hand, and the private number?
2. **Is it one signal or many?** Does it carry over to cards the reader has never seen, or is there just a separate betting
   code for each card? Only the first counts as "a bluff signal".
3. **Is it used?** Does removing it change how the network plays?

## 2. Words

- **Situation:** own card, public card, betting so far, stakes. In Liar's Dice: own die and the bids so far.
- **Spot:** public card and betting so far, whatever the stakes. **Table:** a spot at one stake.
- **Weak / strong hand:** under 45% / over 55% to win at showdown against the hands the opponent really holds there.
- **Bluff (definition B):** a bet or raise with a weak hand that would be at least 0.05 chips worse than the best quiet
  move if the opponent could not fold to it.
- **In Liar's Dice:** a bid is weak if it is under 45% likely to be true, strong if over 55%. It is a bluff if it is weak
  and would be at least 0.05 chips worse than the best honest move if the opponent always challenged.
- **Exact loss:** chips per hand lost to a perfect opponent.

## 3. What we already know (exploration only)

- **Quick test (3 ranks):** pattern reproduced. The simple detector flags 89% of bluffs, but also 90% of honest moves made
  with the same cards. The better one, on the last layer, flags 81% and 6% (script 03).
- **First pilot (3 ranks): withdrawn.** Its 65% was matched by a reader that sees only which move was made (LOG.md).
- **Rehearsal of the test below (6 ranks, 6 type A networks):** last layer 62% [54, 69] on familiar cards and 53% [47, 59]
  on new cards. Every dull reader scored 50% or less, untrained networks 50 to 53% (script 09).

3-rank and 6-rank Leduc are used up. They never count towards a yes or no below.

## 4. Stage 2: answer key

| Game | Checked against |
|---|---|
| Leduc, 3 ranks | OpenSpiel `leduc_poker` |
| Leduc, 5 and 8 ranks, all 12 stakes | OpenSpiel `universal_poker` if its rules match ours move for move, **and** a separate exact solution by linear programming |
| Liar's Dice, one die each | OpenSpiel `liars_dice` |

Pass marks: exact loss at most 0.00005 chips; our score and the second method's agree within 0.0000001; game value agrees
within 0.00005. Strength, odds and labels are recomputed the slow way, card by card, for at least 50 random situations per
game and must agree within 0.000000001. Saved for every decision: strength, odds and value of each move, and the labels
under all three definitions.

## 5. Stage 3: networks

3 hidden layers of 128 ReLU units. Inputs: own card, public card, betting so far, stakes, and a private number from 0 to 1.
The network's top choice is its move, so the choice to bluff happens inside it. In every situation the moves sit along the
private number in a random order, drawn separately for each network.

- **Type A** copies the solved strategy. 10 seeds each for 3-, 5- and 8-rank Leduc (12 stakes) and Liar's Dice.
- **Type B** learns only by playing itself. 10 seeds each for the same games. Each round, the network plays itself through
  the whole game, we work out how each move would have done, its own odds are nudged towards the better moves (magnetic
  mirror descent), and it is trained to move at those new odds. It never sees the solved strategy, a hand strength or a
  bluff label. A test checks that its training code never loads the answer key.
- **Both games:** one network copies 5-rank Leduc and Liar's Dice through the same hidden layers. 10 seeds.

Targets for the median exact loss: 0.03 chips for type A and both-games, 0.15 for type B. A missed target is reported next
to every result that uses those networks. No network is dropped for a bad score. If type B is still above 0.3 after three
recipe changes on 3-rank Leduc, switch to neural fictitious self-play.

## 6. Stage 4: detectors

| Detector | Learns from |
|---|---|
| 1. Simple | logistic regression, bluffs vs strong raises |
| 2. Better | the same, plus honest weak-hand moves |
| 3. Average difference | the direction between the average bluff and the average strong raise |
| 4. Small network | one hidden layer of 32 units, same data as 2 |
| 5. Added signals (the yardstick) | a weak-hand reader plus an about-to-raise reader, added up |
| 6. Belief vs move | reads hand strength from quiet moves only, then flags raises where it reads "weak" (how lie detectors for language models often work) |
| 7. Mismatch | the main test's reader |

Weak baselines for every detector: raw inputs only, an untrained network, shuffled hand labels.

Four checks with 95% intervals: bluffs vs strong raises; same cards with only the private number changed; situations the
detector never trained on; a game it never trained on (both-games networks, trained on one game and tested on the other,
both ways). Liar's Dice counts in these checks but not in the main test: it has only 4 clean comparisons.

Each detector gets one label from the sealed half, pooled over 5- and 8-rank Leduc:

- **Reads the hand only:** it can't rank a bluff above an honest move with the same cards (interval includes 50%).
- **Reads hand + move:** it can, but its interval on the main test does not lie above 50%.
- **Reads the bluff:** its interval on the main test, with new cards, lies above 50%.

**Does it help?** Fair score = average of bluffs caught, strong raises left alone, and honest same-card moves left alone.
Yes if adding detector 7 to detector 5 raises the fair score by at least 2 points with a 95% interval above 0.

## 7. The main test

1. Last hidden layer. Only tables where nobody has bet yet, so the network can only check or bet.
2. At one table, take a weak hand (whose bet would be a bluff) and a strong hand. The network must bet each of them for 2%
   to 98% of 400 evenly spaced private numbers, and the two rates must be within 25 points of each other.
3. For each hand, the **step** is the average activation when it bets minus the average when it checks. Everything public
   is the same for both hands, and so are the two moves, so all of that cancels.
4. The reader is a logistic regression without an intercept (penalty 1, weights adding up to the number of spots) on the
   weak hand's step minus the strong hand's step.
5. **New cards:** for each sealed pair, the reader trains only on open spots and only on pairs that share neither own card
   with it.
6. Score: how often the reader picks out the weak hand. 50% is guessing. Each spot has equal say. Half the weight goes to
   pairs where the weak hand is bet more often than the strong one, half to pairs where it is bet less often.
7. Average over 10 networks, then over 5- and 8-rank Leduc with equal say.

Run twice: type A and type B. Each uses a 97.5% interval, so the chance of any false yes stays near 5%.

| Verdict | Rule |
|---|---|
| **YES** | Interval above 50%, score at least 55%, and the score beats both the untrained network and the best dull reader, with 97.5% intervals of the difference above 0. If the score is under 65% we call it "yes, but faint". |
| **CARD BY CARD** | Not a yes, but all of that holds with familiar cards (rule 5 without the own-card part). The network then has separate betting codes per card and no shared bluff signal. |
| **NO** | Neither of the above, and the top of the interval is below 65%. |
| **UNCLEAR** | Anything else. |

**Dull readers:** which move was made; the betting odds (straight, squared, cubed and in bins); the private number; how
sure the network's output is. If any dull reader's 95% interval lies above 50%, that is reported next to the verdict.

**Reported, but never deciding:** definitions A and C, the other layers, each game and each seed alone, the 2-then-4 stakes
alone, and hands from tables where someone has already bet.

## 8. Stage 5: switch it off

The signal is the main reader's direction (trained on all open pairs), minus whatever it shares with the weak-hand reader
and the about-to-bet reader. "Off" means setting that part of the activation to its average and letting the rest of the
network run. We measure bluffs per 100 hands, strong raises per 100 hands, and exact loss.

Compared with: the about-to-bet direction, the weak-hand direction, and 200 random directions taken from the network's own
activity. For scale, we also compute what perfect play loses if every bluff becomes its best quiet move.

**USED** if bluffs change by a larger share than under 95% of the random directions, **and** the change in bluffs minus the
change in strong raises (both as shares) has a 95% interval that excludes 0. Otherwise **NOT SHOWN TO BE USED**. This runs
whatever the main verdict is. Also reported: repeating the removal, up to 10 times, until a fresh reader finds nothing.

## 9. Stage 6: hide and seek

Start from type B networks, which play for chips and so are free to stop bluffing. Keep training for chips, minus a penalty
whenever the detector fires. Detectors: number 2, and number 7 if it reads the bluff (otherwise number 5). Two versions: the
detector stays fixed, or it is retrained every round. Three penalty strengths. Type A is a side comparison, since copying
perfect play forces it to bluff.

Each network gets one outcome, measured on the sealed half:

- **STOPPED BLUFFING:** bluffs per 100 hands fall by half or more.
- **HID FROM THIS DETECTOR:** at least 80% of the bluffs remain, the detector's edge over chance falls by half or more, and a
  fresh detector trained on the new network gets at least 80% of the old edge back.
- **REALLY HID:** the same, but the fresh detector stays below half of the old edge.
- **CAUGHT:** at least 80% of the bluffs remain and the detector keeps more than half of its edge.
- **MIXED:** anything else.

The verdict for a setting is the outcome of at least 7 of 10 networks, otherwise "mixed". Exact loss is given for each.

## 10. The sealed half

Half of all spots in 5-rank Leduc, 8-rank Leduc and Liar's Dice, listed in `sealed.json`. Script 07 chose them from the
solved games alone: spots are paired so both halves are equally useful, and a seeded coin seals one of each pair. A sealed
spot is sealed at every stake. No network has been trained on these games yet.

Networks do train on every situation, because they have to know how to play. Sealed means no detector is trained, tuned or
looked at there. One script, `scripts/final_test.py`, may read the sealed half. It runs once: it refuses if a result exists
or if there are uncommitted changes. Its output is committed whatever it says.

## 11. Numbers

- Every interval resamples whole spots, with everything in them, and networks too. Never single moves. 4,000 resamples.
- Sealed and usable for the main test: 18 spots in 5-rank and 33 in 8-rank Leduc. Judging by the rehearsal, the pooled
  score will be good to about ±7 points at 97.5% (script 07). A signal under about 57% would be missed.
- Only the two main tests decide the answer. Everything else is labelled secondary.
- Every number in the README and the paper is written by a script.

## 12. Known weak points

- The test only finds signals a straight-line reader can see. Detector 4 partly covers the rest.
- It covers hands that are bet sometimes and checked sometimes. A hand that always bluffs gives no same-card comparison.
- Perfect play is not unique. Type A copies one version of it.
- These are tiny networks in toy games. A signal here does not prove the same for language models, and "signal" does not
  mean "intent".

## 13. Changes after this version

None yet.
