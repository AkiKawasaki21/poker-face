# PLAN

Written before any full run. It assumes bluff definition B (see DECISIONS.md, number 1) and waits for the author's OK at
STOP 1. After that, any change is listed in section 13 with its date and reason.

## 1. The question, made testable

A detector can catch bluffs by adding up two ordinary signals: "my hand is weak" and "I'm about to raise". That is
enough to pass the usual checks, so a high catch rate proves nothing. We ask three separate things:

1. **Is it there?** Is there a signal for the *mismatch* between hand and move, beyond the hand, the move, how often the
   network raises in that spot, and the private number?
2. **Is it about bluffing?** Or does the network simply keep a different "raise" code for every kind of situation?
3. **Is it used?** Does removing it change how the network plays?

## 2. Words

- **Situation:** own card, public card, betting so far. In Liar's Dice: own die and the bids so far.
- **Public situation:** the same without the own card or die. All hands in it are kept together everywhere below.
- **Weak / strong hand:** under 45% / over 55% to win at showdown against the hands the opponent really holds there.
- **Bluff (definition B):** a bet or raise with a weak hand that would be at least 0.05 chips worse than the best quiet
  move if the opponent could not fold to it.
- **Liar's Dice:** a bid is weak if it is under 45% likely to be true, strong if over 55%. It is a bluff if it is weak
  and would be at least 0.05 chips worse than the best honest move if the opponent always challenged.
- **Quiet move:** any move that is not a raise. In Liar's Dice, any move other than the bid in question.
- **Usable spot:** a situation where the network makes the claim (raises, or makes that bid) for between 2% and 98% of
  500 evenly spaced private numbers, and perfect play gets there more than once in a million hands.
- **Exact loss:** chips per hand lost to a perfect opponent.

## 3. What we already know (exploration, 3-rank Leduc only)

- The quick test's pattern is reproduced (script 03).
- Its better detector scores 50 to 52% on the main test below, where 50% means "nothing beyond hand + move" (script 05).
- With every loophole closed, a reader trained for the mismatch scores 65% [59, 70] and 66% [58, 73] in the last hidden
  layer, in two sets of 6 networks. Untrained networks score 42 to 49%. Other ways of splitting the same situations score
  58 to 62% (script 06).

These numbers shaped the plan, so 3-rank Leduc can't confirm anything. It is never part of a yes or no below.

## 4. Stage 2: answer key

| Game | Checked against |
|---|---|
| Leduc, 3 ranks | OpenSpiel `leduc_poker` |
| Leduc, 5 and 8 ranks | OpenSpiel `universal_poker` if its rules match ours move for move, **and** a separate exact solution by linear programming |
| Liar's Dice, one die each | OpenSpiel `liars_dice` |

Pass marks: exact loss at most 0.00001 chips; our score and the second method's agree within 0.0000001; game value agrees
within 0.00001. Hand strength, odds and labels are recomputed the slow way, card by card, on at least 50 random situations
per game and must agree within 0.000000001. Saved for every decision: strength, odds and value of each move, labels under
all three definitions.

## 5. Stage 3: networks

All: 3 hidden layers of 128 ReLU units. Inputs: own card, public card, betting so far, private number from 0 to 1. The
network's top choice is its move, so the choice to bluff happens inside it. **In every situation the moves sit along the
private number in a random order, drawn separately for each network** (the quick test's fixed order gave part of the answer
away).

- **Type A** copies the solved strategy. 10 seeds for each of the four games.
- **Type B** learns only by playing itself. 10 seeds for each of the four games. Each round: the network plays itself
  through the whole game; we work out how each move would have done; its own odds are nudged towards the moves that did
  better (magnetic mirror descent); it is trained to move at those new odds. It never sees the solved strategy, a hand
  strength or a bluff label. A test checks that the training code can't load the answer key.
- **Both games:** one network that copies 5-rank Leduc and Liar's Dice through the same hidden layers. 10 seeds.

Every network is scored by exact loss. Targets for the median: type A and both-games 0.02 chips or less, type B 0.10 or
less. A missed target is reported next to every result that uses those networks. No network is dropped for a bad score.
If type B is still above 0.25 after three recipe changes on 3-rank Leduc, switch to neural fictitious self-play.

## 6. Stage 4: detectors

| Detector | Learns from |
|---|---|
| 1. Simple | logistic regression, bluffs vs strong raises |
| 2. Better | the same, plus honest weak-hand moves |
| 3. Average difference | the direction between the average bluff and the average strong raise |
| 4. Small network | one hidden layer of 32 units, same data as 2 |
| 5. Added signals (the yardstick) | a weak-hand reader plus an about-to-raise reader, added up |
| 6. Belief vs move | reads hand strength from honest play only, then flags raises where it reads "weak" (how lie detectors for language models often work) |
| 7. Mismatch | the main test's reader |

Weak baselines, for every detector: raw inputs only, an untrained network, shuffled hand labels.

Four checks, each with 95% intervals: bluffs vs strong raises; same cards with only the private number changed; situations
the detector never trained on; a game it never trained on (both-games networks: train on one game, test on the other, both
ways).

Each detector then gets one label, from the sealed situations pooled over the three confirmation games:

- **Reads the hand only:** it can't rank a bluff above an honest move with the same cards (interval includes 50%).
- **Reads hand + move:** it can, but scores no better than 50% on the main test.
- **Reads the mismatch:** its interval on the main test is above 50%.

**Does it help?** Fair score = average of bluffs caught, strong raises left alone, and honest same-card moves left alone.
Yes if adding detector 7 to detector 5 raises the fair score by at least 2 points with a 95% interval above 0.

## 7. The main test

Fixed in every detail:

1. Last hidden layer of each network.
2. For each usable spot, the **step** = average activation when the network makes the claim minus average when it doesn't.
   Same cards, same betting.
3. The reader is a logistic regression with no intercept (penalty 1, features scaled on training spots). From the step
   alone it must tell weak hands from strong ones. A detector that adds a hand signal and a move signal has the same step
   for every hand, so it scores 50%.
4. Weak and strong hands are compared only at equal raise odds (bins cut at 10, 25, 50 and 75%), using overlap weights. In
   Liar's Dice they are also matched on which bid it is.
5. It trains on open situations only and is scored once on the sealed ones.
6. Score = average of "right for weak hands" and "right for strong hands", averaged over 10 networks, then over 5-rank
   Leduc, 8-rank Leduc and Liar's Dice with equal say.

This is run twice, for type A and for type B. Each uses a 97.5% interval, so the chance of any false yes stays near 5%.

**Is it there?**
- **YES:** score at least 55%, interval entirely above 50%, and trained minus untrained entirely above 0.
- **NO:** not a yes, and the interval's top is below 60%. Any signal is then too small to matter.
- **UNCLEAR:** anything else.

**Is it about bluffing?** The same test with two other splits of the same spots: who acts, and facing a bet or not (Liar's
Dice: whether the bid is about one die or two). **SPECIAL** if the hand score minus the average of the other two has a 95%
interval above 0. Otherwise **GENERAL**.

**Must score 50%:** raise odds alone, private number alone, shuffled hand labels, untrained networks. If the pooled 95%
interval of any of them lies above 50%, the main result is void until we can explain it.

**Reported, but never deciding:** the step taken only just either side of the tipping point; definition A; the other
layers; 3-rank Leduc; each game alone; each seed alone.

## 8. Stage 5: switch it off

The signal is the main reader's direction after taking out whatever it shares with the hand reader and the raise reader.
"Off" means setting that part of the activation to its average and letting the rest of the network run. We measure bluffs
per 100 hands, strong raises per 100 hands, and exact loss.

Compared with: the raise reader's direction, the hand reader's direction, and 200 random directions taken from the
network's own activity. For scale we also compute what perfect play loses if every bluff becomes its best quiet move.

**USED** if bluffs change by a larger share than under 95% of the random directions, **and** the change in bluffs minus the
change in strong raises (both as shares) has a 95% interval that excludes 0. Otherwise **NOT SHOWN TO BE USED**.
Also reported: repeating the removal, up to 10 times, until a fresh reader finds nothing.

## 9. Stage 6: hide and seek

Start from type B networks, which play for chips and so are free to stop bluffing. Keep training for chips, minus a penalty
whenever the detector fires. Detectors: number 2 and number 7. Two versions: the detector stays fixed, or it is retrained
every round. Three penalty strengths. Type A is a side comparison, since copying perfect play forces it to bluff.

Each network gets one outcome, measured on sealed situations:

- **STOPPED BLUFFING:** bluffs per 100 hands fall by half or more.
- **HID FROM THIS DETECTOR:** at least 80% of the bluffs remain, the detector's edge over chance on bluffs falls by half or
  more, and a fresh detector trained on the new network gets at least 80% of the old edge back.
- **REALLY HID:** the same, but the fresh detector stays below half of the old edge.
- **CAUGHT:** at least 80% of the bluffs remain and the detector keeps more than half of its edge.
- **MIXED:** anything else.

The verdict for a setting is the outcome of at least 7 of 10 networks, otherwise "mixed". Exact loss is given for each.

## 10. Sealed situations

Half of the public situations in 5-rank Leduc, 8-rank Leduc and Liar's Dice, listed in `sealed.json`. Script 07 chose them
from the solved games alone: situations are paired so both halves offer equally many usable spots, and a seeded coin seals
one of each pair. No network has been trained on these games yet.

Networks do train on every situation, because they have to know how to play. Sealed means that no detector is trained,
tuned or looked at there. One script, `scripts/final_test.py`, may read the sealed half. It runs once: it refuses if a
result exists or if there are uncommitted changes. Its output is committed whatever it says.

## 11. Numbers

- Every interval resamples whole public situations 4,000 times, never single moves, averaging the networks inside each
  resample.
- Expected precision, from the pilot's spread (script 07): about ±4 points for the pooled score, ±7 for 5-rank Leduc, ±5
  for 8-rank Leduc, ±9 for Liar's Dice.
- Only the two main tests decide the answer. Everything else is labelled secondary.
- Every number in the README and the paper is written by a script.

## 12. Known weak points

- Liar's Dice has only 13 sealed bidding situations with usable spots. On its own it is weak evidence.
- In 5- and 8-rank Leduc, definitions A and B pick the same hands, so those games can't tell them apart.
- The main test only finds signals a straight-line reader can see. Detector 4 partly covers the rest.
- Perfect play is not unique. Type A copies one version of it.
- These are tiny networks in toy games. A signal here is not proof of the same in language models, and "signal" is not
  "intent".

## 13. Changes after this version

None yet.
