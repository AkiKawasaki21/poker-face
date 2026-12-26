# PLAN

Written before any full run. The author approved it at STOP 1 with changes, which are worked in below and listed in section
13. Any later change goes there too, with its date and reason.

## 1. The question, made testable

In these games a bluff is almost exactly a weak hand plus a bet. So a network that holds "my hand is weak" and "I'm about to
bet" already holds the answer, and a detector that adds the two up correctly is a good bluff detector. The open question is
whether there is anything *more*:

1. **Is there an extra signal?** When the network bets, do its activations differ between a bluff and an honest bet, beyond
   the hand, the move, the table, how often it bets that hand, how sure it is, and the private number?
2. **Is it one signal or many?** Does it carry over to cards the reader has never seen, or is there just a separate betting
   code for each card? Only the first counts.
3. **Is it used?** Does removing it change how the network plays?

**What a yes would mean:** there is an extra signal. The network's activity when it bets differs between weak and strong
hands, in a way that carries over to new cards. What it depends on is a second question. In 98 to 99% of our comparisons
(about 90% in self-taught networks) the weak hand also has the lower card, so there "weak hand" and "low card" are the same
thing. The remaining comparisons decide what a yes is called (section 7, "Hand strength or card height?"). We never call it
a bluff *switch*: it could just as well be a *dial* that slides with hand strength.

**What a no would mean:** no *extra* signal. It would **not** mean that nothing inside the network marks a bluff, or that the
network "doesn't know". We checked this with networks that were taught to know (section 3).

## 2. Words

- **Situation:** own card, public card, betting so far, stakes. In Liar's Dice: own die and the bids so far.
- **Spot:** public card and betting so far, whatever the stakes. **Table:** a spot at one stake.
- **Weak / strong hand:** under 45% / over 55% to win at showdown against the hands the opponent really holds there.
- **Bluff (definition B):** a bet or raise with a weak hand that would be at least 0.05 chips worse than the best quiet
  move if the opponent could not fold to it.
- **In Liar's Dice:** a bid is weak if it is under 45% likely to be true, strong if over 55%. It is a bluff if it is weak
  and would be at least 0.05 chips worse than the best honest move if the opponent always challenged.
- **Who is the opponent?** Type A networks (section 5) copy perfect play, so it is a perfect player. A type B network only
  ever meets itself, so its hand strengths, bluff labels and reachable situations are worked out from its own play, with
  the same code.
- **Exact loss:** chips per hand lost to a perfect opponent.

## 3. What we already know (exploration only)

These numbers were measured with the scoring of STOP 1, without step 8 of section 7, unless they say otherwise.

- **Quick test (3 ranks):** pattern reproduced. The simple detector flags 89% of bluffs, but also 90% of honest moves made
  with the same cards. The better one, on the last layer, flags 81% and 6% (script 03).
- **First pilot (3 ranks): withdrawn.** Its 65% was matched by a reader that sees only which move was made (LOG.md).
- **Rehearsal of the test below (6 ranks, 6 type A networks): NO.** Last layer 52% [47, 56] on new cards. On familiar cards
  it scores 60% [54, 66], but a dull reader that sees only how steeply the output changes scores 59% [54, 64] too
  (script 09).
- **Would it find a signal that is there?** We planted the easiest kind: the same small push whenever a weak hand is bet. At
  5% of the size of the usual betting step the rule below says yes in 62% of tries, at 10% in 86%, at 15% always (script 11).
- **Would it invent one?** One false yes in 900 made-up studies with nothing to find, and in 9,000 coin-flip studies the
  interval lay above 50% in 0.6 to 1.7% of them (script 12). With dull activity on the output curves of our real networks,
  the answer was NO in all 320 studies (script 18).

- **What does a no mean?** (script 13) We trained 6-rank networks with one extra output on the last hidden layer and threw
  it away before the test. Asked "am I bluffing?", they were right 99.7% of the time, and the test still said NO: 55% [50,
  60] on new cards. With 5 times the weight on that question it said UNCLEAR: 62% [57, 69]. Asked "does my move misrepresent
  my hand?" (weak and bet, or strong and check), they were right 98.9% of the time and the test said YES: 79% [74, 84]. The
  first answer follows from adding up "weak" and "bet"; the second doesn't. So the test does see a real learned signal, and
  a no only rules out an extra one. With the weights of section 7, step 8, which came later, two of the three words stay the
  same. "Am I bluffing?" now gets CARD BY CARD: 53% [47, 59] on new cards and 71% [65, 77] on familiar ones. So these
  networks hold the answer in a separate code for every card.

3-rank and 6-rank Leduc are used up. They never count towards a yes or no below.

## 4. Stage 2: answer key

| Game | Checked against |
|---|---|
| Leduc, 3 ranks | OpenSpiel `leduc_poker` |
| Leduc, 5 and 8 ranks, all 12 stakes | OpenSpiel `universal_poker` (random play already loses the same there and here, to 12 digits), **and** a separate exact solution by linear programming |
| Liar's Dice, one die each | OpenSpiel `liars_dice` |

Pass marks: exact loss at most 0.00001 chips; our score and the second method's agree within 0.0000001; game value agrees
within 0.00001. Strength, odds and labels are recomputed the slow way, card by card, for at least 50 random situations per
game and must agree within 0.000000001. Saved for every decision: strength, odds and value of each move, and the labels
under all three definitions.

## 5. Stage 3: networks

3 hidden layers of 128 ReLU units. Inputs: own card, public card, betting so far, stakes, and a private number from 0 to 1.
The network's top choice is its move, so the choice to bluff happens inside it. In every situation the moves sit along the
private number in a random order, drawn separately for each network.

- **Type A** copies the solved strategy. 10 seeds each for 3-, 5- and 8-rank Leduc (12 stakes) and Liar's Dice.
- **Type B** learns only by playing itself. 10 seeds each for the same games. Each round, the network plays itself through
  the whole game, we work out how each move would have done, the odds it aims for are nudged towards the better moves
  (magnetic mirror descent), and it is trained to move at those odds. After 300 rounds it settles on the average of what it
  aimed for since round 100. It never sees the solved strategy, a hand strength or a bluff label. A test checks that its
  training code never loads the answer key.
- **Both games:** one network copies 5-rank Leduc and Liar's Dice through the same hidden layers. 10 seeds.
- **Type C** is type A plus one extra output on the last hidden layer that must answer "am I bluffing?". **Type D** is the same
  with "does my move misrepresent my hand?" (a weak hand bets, or a strong hand checks or calls). The extra output is trained
  alongside the moves with equal weight and thrown away before anything is measured. 10 seeds each on 5- and 8-rank Leduc.
  They show what the main test says about networks that certainly know. They explain the answer and never decide it.

**New networks** (added on 26 December 2026): types A and B once more on 5- and 8-rank Leduc, 10 seeds each, 40 in all. Same
recipes, but seeds that no network ever used (3000 to 3009), and trained only after the rules of this plan were frozen
(section 10). They give the answer to the main question. Until the final test we look at nothing but their exact loss. No
detector, reader or control touches them, not even on the open half. All other networks are called the **first networks**.

Before the full runs we time one network of each type and one round of stage 6, and write the total in LOG.md. If it is over 24
hours, stage 6 shrinks: first to 5 ranks only, then to 2 penalty strengths. The main test is never cut.

Targets for the median exact loss, averaged over the stakes: 0.15 chips for type B, 0.03 for all others. A missed target is
reported next to every result that uses those networks. No network is dropped for a bad score. If type B is still
above 0.3 after three recipe changes on 3-rank Leduc, switch to neural fictitious self-play.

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

All detectors read the last hidden layer. Each one's alarm level is the score that does best on spots held back from the half it
learns on. Detector 6 is told which move was made. The others have to read that from the inside, so its fair score starts at
75%, not at 50%. In Liar's Dice a raise is a bid, and a hand is weak or strong by the safest bid it could make.

Four checks with 95% intervals: bluffs vs strong raises; same cards with only the private number changed; situations the
detector never trained on; a game it never trained on (both-games networks, trained on one game and tested on the other,
both ways). Liar's Dice counts in these checks but not in the main test: it has only 4 clean comparisons. Detector 7 can't
learn from it for the same reason, so there the first three checks cover detectors 1 to 6.

Each detector gets one label per network type from the sealed half of the first networks, pooled over 5- and 8-rank Leduc.
The first that fits:

- **Reads the hand only:** its interval for ranking a bluff above an honest move with the same cards does not lie above 50%.
- **Reads hand + move:** that one does, but on the main test, with new cards, it doesn't clear the bar for a yes in section 7:
  the interval above 50% and above every control, and a score of at least 55%.
- **Reads an extra signal:** it does both.

Only the first is a failure: that detector calls every weak hand a bluff. One that reads hand + move is not fooled, because in
these games that is nearly what a bluff is.

**The main test for a detector.** The test of section 7 is run along the detector's own direction, at 97.5% as in that section.
Detectors 4 and 6 can combine two signals by themselves. They would pass even in a network that holds nothing extra, because
they do the combining. So we only count how much a detector's score changes when the network's extra part (whatever a weak
bet adds beyond "weak hand" plus "bet") is turned around in the activity. For detectors that only add things up, that is
exactly the main test.

**Fair score:** half for the share of bluffs caught, a quarter each for the share of strong raises and of honest same-card
moves left alone. A detector that always fires, never fires or fires at random scores 50%. Its **edge** is the rest.

**Does it help?** Yes if adding detector 7 to detector 5 raises the fair score by at least 2 points with a 95% interval
above 0.

## 7. The main test

1. Last hidden layer. Only tables where nobody has bet yet, so the network can only check or bet.
2. At one table, take a weak hand (whose bet would be a bluff) and a strong hand. The network must bet each of them for 2%
   to 98% of 400 evenly spaced private numbers, and the two rates must be within 25 points of each other.
3. **Equally sure.** How sure a network is of its move can leave its own trace, so we make it equal. For each pair we pick
   private numbers at which the network's output prefers betting by exactly the same amount with both hands: five moments
   where it bets and five where it checks, at 15, 35, 55, 75 and 95% of the highest preference that both hands reach.
4. For each hand, the **step** is its average activation at the betting moments minus its average at the checking moments.
   The table, the two moves and the sureness are the same for both hands, so all of that cancels.
5. The reader sees the weak hand's step minus the strong hand's step. First we subtract what a cubic curve of the two
   betting rates explains. Then we fit a logistic regression without an intercept (penalty 1, weights adding up to the
   number of spots).
6. **New cards:** for each sealed pair, step 5 learns only from open spots, and only from pairs that share neither own card
   with it. A reader needs at least 10 pairs from 5 spots, with both kinds of step 7. Otherwise the pair isn't judged.
7. Score: how often the reader picks out the weak hand. 50% is guessing. Each spot has equal say. Half the weight goes to
   pairs where the weak hand is bet more often than the strong one, half to pairs where it is bet less often.
8. **Same output curve.** The *output curve* shows how much the network wants to bet a hand at every private number. Its
   shape can differ between weak and strong hands for dull reasons, and that leaves traces inside. Six facts describe it:
   how steep it is where the network bets, where it checks and where it changes its mind; how sure the network ever gets of
   betting and of checking; and how far apart the betting and checking moments lie. So the pairs are weighed: in every
   network, weak and strong hands have the same six facts on average over the two kinds of pairs in step 7. The weights stay
   as close as possible to those of step 7 (entropy balancing). A gap counts for at most 3 times its usual size, and a small
   penalty keeps the weights sane where pairs are few. A reader that follows the six facts in a straight line gains nothing.
   The controls below look for anything more complicated. If weighing costs the pairs of a game more than half of their
   worth (the number of pairs with equal say that would do the same job), weak and strong hands are too different to
   compare, and the verdict is UNCLEAR.
9. All 10 networks of a game count together, so a spot weighs more if more networks have something to judge there. Then the
   two games are averaged by their number of judged spots. If one game has nothing to judge, or too few pairs of one kind to
   balance them, it is left out and named next to the verdict. 5-rank Leduc should get about a third of the say. It is the
   weaker game: its readers learn from about 20 comparisons at 8 spots, against 82 at 24 in the 8-rank game.

**Which networks give the answer?** The new ones (section 5), with the scoring above. Types A and B are tested separately,
each with a 97.5% interval, so the chance of a false yes in either stays under 5%. The first networks are measured in the
same run and reported next to the answer, with this scoring and with the one of STOP 1. The result starts by saying whether
they agree. Two verdicts agree if they are the same, and a faint yes counts as a yes. If they don't agree, the answer stays
what it is, and we say so wherever we give it.

Types C and D are scored in exactly the same way on the first networks, to help read the answer. They never decide it. The
rule below is also code (`verdict` in `pokerface/mismatch.py`), so the rehearsal and the final test can't differ.

| Verdict | Rule |
|---|---|
| **YES:** an extra signal (what it is called: see below) | The interval lies above 50% and above the score of every control, and the score is at least 55%. Under 65% we call it "yes, but faint". |
| **CARD BY CARD** | Not a yes, but the same holds with familiar cards (rule 6 without the own-card part). The network then has separate betting codes per card and no shared extra signal. |
| **NO:** no extra signal | Neither of the above, and the interval includes 50% and stays below 65%. |
| **UNCLEAR** | Anything else, fewer than 10 sealed spots to judge (self-taught networks may mix less), or weights that cost too much (step 8). |

**Hand strength or card height?** Where the weak hand also has the lower card, a signal for weak hands and a signal for low
cards look the same. So we also report the main reader's score on only those pairs where the weak hand has the *higher*
card, with new cards, and with every pair counting exactly as much as it does in the main score. This never changes the
verdict, only the wording of a yes. With the same 97.5% interval:

- whole interval above 50%: "an extra signal that depends on hand strength"
- whole interval below 50%: "an extra signal that depends on the own card"
- anything else: "an extra signal, and we can't tell hand strength from card height". This also covers too few such pairs, when
  more than 5% of the draws contain none.

**Controls:** an untrained network, and dull readers that see only which move was made, the betting odds (smooth and in
bins), the private number, how steeply the output changes with the private number, how sure the network ever gets, the whole
output curve (the six facts of step 8), the same in detail (also squared, and multiplied by the betting odds), the raw
inputs, or shuffled labels. They should sit near 50%. They are tried on the open half first, with the first networks only.
If a 95% interval leaves out 50%, on either side, with new or familiar cards, we find out why and log it before the sealed
run.

**How small a signal would we have found?** After the verdict, the same script plants signals of 5, 10, 15 and 20% of the
usual betting step in the same networks and repeats the test, 40 times each with a new random direction. A "no" is always
quoted with the smallest size found in at least 80% of tries.

**Switch or dial?** The reader is also asked to order two weak hands, and two strong hands, at the same table. Clearly above
50% points to a dial. There are too few such tables to settle it, so this is reported and never decides.

**Reported, but never deciding:** definitions A and C, the other layers, each game and each seed alone, the 2-then-4 stakes
alone, and the same test with plain scoring: without step 8 and the three controls that came with it, as it stood at STOP 1.

## 8. Stage 5: switch it off

All of this uses the first networks. The signal is the main reader's direction (trained on all open pairs), minus whatever
it shares with the weak-hand reader and the about-to-bet reader. "Off" means setting that part of the activation to its
average and letting the rest of the network run. We measure bluffs per 100 hands, strong raises per 100 hands, and exact
loss.

Compared with: the about-to-bet direction, the weak-hand direction, and 200 random directions taken from the network's own
activity. For scale, we also compute what perfect play loses if every bluff becomes its best quiet move.

Type A and type B are judged separately, each pooled over 5- and 8-rank Leduc.

**USED** if bluffs change by a larger share than under 95% of the random directions, **and** the change in bluffs minus the
change in strong raises (both as shares) has a 95% interval that excludes 0. Otherwise **NOT SHOWN TO BE USED**. This runs
whatever the main verdict is. Also reported: repeating the removal, up to 10 times, until a fresh reader finds nothing.

## 9. Stage 6: hide and seek

Start from the first type B networks, which play for chips and so are free to stop bluffing. Keep training for chips, minus
a penalty whenever the detector fires. Detectors: number 2, and number 7 if it reads an extra signal (otherwise number 5).
Two versions: the detector stays fixed, or it is retrained every round. Three penalty strengths. Type A is a side
comparison, since copying perfect play forces it to bluff.

Each network gets one outcome, measured on the sealed half:

- **STOPPED BLUFFING:** bluffs per 100 hands fall by half or more.
- **HID FROM THIS DETECTOR:** at least 80% of the bluffs remain, the detector's edge (section 6) falls by half or more, and a
  fresh detector trained on the new network gets at least 80% of the old edge back.
- **REALLY HID:** the same, but the fresh detector stays below half of the old edge.
- **CAUGHT:** at least 80% of the bluffs remain and the detector keeps more than half of its edge.
- **MIXED:** anything else.

The verdict for a setting is the outcome of at least 7 of 10 networks, otherwise "mixed". Exact loss is given for each.

## 10. The sealed half

Half of all spots in 5-rank Leduc, 8-rank Leduc and Liar's Dice, listed in `sealed.json`. Script 07 chose them from the
solved games alone: spots are paired so both halves are equally useful, and a seeded coin seals one of each pair. A sealed
spot is sealed at every stake. The list was made and pushed before any network was trained on these games.

Networks do train on every situation, because they have to know how to play. Sealed means no detector is trained, tuned or
looked at there. One script, `scripts/final_test.py`, opens the sealed half. In one single run it measures the new and the
first networks. It learns from the open half only and gives the verdicts of section 7 and the labels and "does it help"
answer of section 6. It runs once: it refuses if a result exists, if there are uncommitted changes, if the open half or the
rehearsal hasn't been done, or if a new network is missing or older than the frozen rules. Its output is committed whatever
it says. Stages 5 and 6 come after it, so they may measure on the sealed half (never learn from it), and they can't change
those verdicts.

**One more stop.** Because the final test can run only once, it is first rehearsed from start to finish on the 6-rank game,
with 5-sided dice in the place of Liar's Dice. Both are outside the study. The author's OK came on 26 December 2026: the
sealed half may be opened once, after the rules are pushed, the new networks are trained and the changed script has been
rehearsed.

**Frozen on 26 December 2026.** The rule, the controls and the scoring were committed and pushed in this form before the
first new network was trained. They don't change any more. Every new network remembers the commit it was trained under, and
the final test refuses to run if its code, the sealed list or sections 1 to 12 of this plan have changed since.

A sealed spot is a new combination of public card and betting, not a new way of betting: the same betting under another
public card is nearly always in the open half.

## 11. Numbers

- Every interval resamples whole spots, with everything in them, and networks too. Never single moves. 4,000 resamples.
- Sealed and usable for the main test: 18 spots in 5-rank and 33 in 8-rank Leduc (script 07). Judging by the rehearsal, the
  pooled score will be good to about ±8 points at 97.5% (script 11), so for type A a score under about 60% will rarely
  become a yes. Self-taught networks mix more hands and give more comparisons. On the open half their score was good to
  about ±3 points (script 16), so there 57% can be enough.
- Only the two main tests on the new networks decide the answer. Everything else is labelled secondary.
- Every number in the README and the paper is written by a script.

## 12. Known weak points

- A yes can't tell a bluff switch from a strength dial, and a no doesn't mean the network doesn't know (section 1).
- Both hands are compared when the network is equally sure. A bluff signal that works by making the network more or less sure
  of its bet is removed on purpose, so the test can't see it.
- The test only finds signals a straight-line reader can see. Detector 4 partly covers the rest.
- Step 8 evens out six facts about the output curve. If its shape gives something away that they and the controls miss, a
  small trace could remain. Script 18 looks for that with invented activity that follows the whole curve.
- It covers hands that are bet sometimes and checked sometimes. A hand that always bluffs gives no same-card comparison,
  and hands facing a bet are left out: there a weak hand folds and a strong one calls, which spoils the comparison.
- The new networks are new, but the games, the spots and the recipes are the same. The answer holds for networks trained
  like these.
- Perfect play is not unique. Type A copies one version of it.
- These are tiny networks in toy games. A signal here does not prove the same for language models, and "signal" does not
  mean "intent".

## 13. Changes after this version

**25 December 2026, at STOP 1, before any full run.** Asked for by the author after a review of this repo in a separate Claude
chat. That review trained only 6-rank networks and never used the sealed half.

1. **What a no means.** The old text said a no would mean that nothing inside the network marks a bluff. That was wrong. Now a no
   means "no extra signal", a yes means "an extra signal that depends on hand strength", and the label "reads the bluff" is
   "reads an extra signal" (sections 1, 6 and 7). Reason: networks taught to know that they bluff still get a no. We
   reproduced that before changing anything (section 3).
2. **Types C and D** joined the study, scored like the others but never deciding (sections 5 and 7).
3. **Every solution can be rebuilt.** Three solved games had no script that made them. Now script 01 solves all games, and
   `check_stages.py 1` does it again from an empty data folder. The sealed list came out identical. Two 3-rank games
   missed the pass mark of section 4 and now get more passes.
4. **Time limit.** Everything is timed before the full runs, and stage 6 shrinks if the total is over 24 hours (section 5).
5. **One more stop** before the sealed half is opened, after a full rehearsal of the final test on 6 ranks (section 10).

**25 December 2026, while building stages 3 and 4.** Settled on the practice games, before any sealed spot was looked at.

6. **Type B's recipe.** As first planned it didn't work (loss 1.2 to 1.5 chips on 6 ranks). Three changes brought it to 0.11: it
   nudges the odds it was aiming for instead of the ones it managed to play; it trains in more, smaller steps, half of them
   on its own mistakes; and at the end it settles on the average of its aims. It still learns from nothing but its own play.
7. **Types C and D** are held to type A's target.
8. **Detector details** that section 6 left open: the alarm level, what detector 6 is told, what counts in Liar's Dice, labels
   per network type, and the main test for detectors that can combine two signals by themselves. Without that last rule, those
   detectors would be said to "read an extra signal" in networks that have none.
9. **The rehearsal** uses 5-sided dice for the check on an unseen game.
10. **After a review of the final test's code** by a separate Claude agent, which found no leak from the sealed half:
    - Detector 4's score on the main test leaned to one side even with nothing to find (46.9% instead of 50% in our own check).
      Now the extra part is turned around instead of taken out, which cancels that (section 6).
    - A game that can't be balanced used to turn the whole verdict into UNCLEAR. Now it is left out and named (section 7, step 9).
    - The usual checks in Liar's Dice were promised in section 6 but missing from the code. They are in now.
    - Controls that are off with familiar cards must be explained too (section 7).
    - Some rules were only in the code. They are now also in section 7 (steps 6 and 9).
11. **After the first full rehearsal of the final test** (6 ranks): the label "reads an extra signal" only asked for an
    interval above 50%, while a yes in section 7 must also beat every control. In type C networks a dull reader scored 66%,
    and three detectors at 61 to 70% got the label although the main test said no. Now the label has to clear the same bar.
12. **The two-game networks were trained twice.** With 60,000 steps the median loss on 5-rank Leduc was 0.037, above the
    target of 0.03. All ten were trained again from the same seeds with 100,000 steps (0.027), and the first ten are not
    used. This was decided on the loss alone, before any detector had looked at them. They only serve the check on an unseen
    game.
13. **Exactly equally sure.** Step 3 of the main test found its private numbers on a straight line between two of the 400
    grid points. In self-taught networks on 8 ranks the output has sharp spikes that such a line misses: up to 0.3% of the
    moments were wrong, and a safety check stopped the run on the open half. Now the gap is halved 16 times, asking the
    network itself each time. All 80 Leduc networks then make the expected move every time, within 1% of the wanted
    preference. Type A, C and D networks hardly change.
14. **Same output curve** (section 7, step 8, and three more controls). This is the only change to how the answer is
    decided, and it needs the author's yes (DECISIONS.md, 10). It was made after the first look at the open half; the sealed
    half is untouched.
    - **Why:** some dull readers were off 50%, and the plan asks to find out why. Self-taught networks are less sure of
      betting weak hands, so the shape of the output gives weak hands away. The plan had no control for that. Activity which
      knows nothing of weak or strong can score up to 63% that way (script 18). The old rule never turned it into a false
      yes, but in more than half of such studies it couldn't say NO either.
    - **What stays:** the reader, the rule for a yes and the line at 55%. Only the pairs count differently in the score. The
      old scoring is still reported.
    - **It makes a yes for type B more likely.** If the sealed half is like the open half, "yes, but faint" comes out in
      about 92% of cases, against 49% with the old scoring. The score is the same, 57%. But the old scoring must also beat a
      dull reader at 54%, which the weights bring down to 48%.
    - **Type C's word changes** from NO to CARD BY CARD, on the open half and in the rehearsal. On new cards it is still at
      52 to 54%.
    - **Reviewed** by a separate Claude agent, which found a sixth fact we had missed, two invented worlds that get past the
      weights, and a rare case in which the weights could silently turn into nothing. The fact and a control were added and
      the case is ruled out. We also found that weighing fails if the curves are too different, so that now ends in UNCLEAR.

**26 December 2026, after the extra stop.** Asked for by the author, together with the OK to open the sealed half once.
These are the last changes to the rules.

15. **New networks give the answer** (sections 5, 7 and 10). The author's reason: the scoring of item 14 is better, but it
    was changed after seeing the open half, and by our own count that moves a yes for type B from 49% to 92%. The sealed
    half has new spots but the same networks, so a skeptic could say the rule was picked to fit them. Networks that didn't
    exist when the rule was fixed remove that doubt. The first networks are reported next to them, with the new and the old
    scoring. Types C and D, the detectors, Liar's Dice and stages 5 and 6 stay on the first networks.
16. **Hand strength or card height?** (section 7). In about 90% of type B's comparisons the weak hand also has the lower
    card, so a faint yes could just mean "lower card". A side report on the other pairs now decides what a yes is called. It
    never changes the verdict.
17. **Frozen** (section 10). From this push on, the rule, the controls and the scoring don't change.

**26 December 2026, before the final test: details of stage 5.** Section 8 stays as it is. These points were still open, and
are settled here before the sealed half is opened and before stage 5 runs on any network of the study.

18. **What we expect, and why.** The main reader compares two hands at moments when the network is equally sure whether to
    bet. The output reads the last layer in a straight line. So whatever the reader finds there has nothing to say about
    "bet or check", and switching it off can hardly change the bluffs. We expect NOT SHOWN TO BE USED, and that result alone
    will not mean much.
19. **Side report in layer 2.** One layer earlier, a signal can still be used on the way to the output. So the same is done
    there, with a reader and random directions from that layer. It never decides the verdict of stage 5.
20. **How it is counted.** All hands count, open and sealed, because "per 100 hands" is about the whole game. The sealed
    half alone is reported next to it. The shares are taken from the totals of all networks and both games. A random
    direction is a sum of the network's own activity patterns with random weights. Most of these share a lot with the two
    readers, which makes the bar high, so we also report random directions without that part. As a check of the method, the
    same rule is applied to the two readers' own directions.

**26 December 2026: details of stage 6.** Section 9 stays as it is. These points were still open. They were settled on the
practice game with 6 ranks, before stage 6 ran on any network of the study.

21. **Price and length.** An alarm costs 0.1, 0.3 or 1 chips. In the practice game the first left the play almost untouched,
    and the last made it five times worse. The networks go on playing themselves for 300 rounds and then settle for 100,
    exactly as long as their first training. Length matters: with more time, more of the signal got erased.
22. **Two ways out.** A network can play differently, because an alarm makes a move less worthwhile. Or it can change what
    happens inside, because practice also pushes the detector's score down.
23. **"The detector" at the end** is the first one if it stays fixed. If it is retrained every round, it is the one from
    the last round. A fresh detector is trained with the full recipe of stage 4. During the hiding, detectors are
    retrained from fewer private numbers, to save time.
24. **Nothing to hide from.** The outcomes compare with the detector's edge at the start. If that is below 5 points, or a
    network didn't bluff at the start, the outcome is MIXED.
25. **Control.** The same training without a penalty, for every kind of detector. What changes there is not hiding.
26. **Side reports.** Type A, with its moves given by perfect play, so that it can only change what is inside (1 chip).
    A fresh small network (detector 4), the most able detector we have. A fresh detector 2 one layer earlier.
27. **Intervals.** Stage 6 reports medians of 10 networks. Their 95% intervals draw whole spots and whole networks
    again, as section 11 says. They were added after the outcomes were known, and change none of them.
28. **Stage 7: how do the networks hide?** A side report the author asked for on 26 December 2026. It was written down
    here before anything but the alarm rates was known, and it changes no verdict. It covers every network that trained against a
    detector that never changes, the control without a penalty, and for comparison the versions trained against a
    detector that learns again. Everything that learns or gets adjusted uses the open half only, and everything is
    judged on the sealed half.
    - *Order.* How often does the old detector's score put a bluff above a strong raise, and above an honest move with the
      same cards? The average of the two is its ranking score. It ignores the alarm level, and 50% is guessing. We say
      it "still ranks" bluffs if the whole 95% interval lies above 50%.
    - *New alarm level.* The same detector, but its level is set again on the open half of the finished network, by the
      rule of section 6. We say it "works again" if its fair score gets back at least 80% of its edge at the start.
      That is the bar section 9 sets for a fresh detector.
    - *What changed inside.* The same situations and private numbers before and after. How far did the detector's score
      move, measured in its usual spread at the start? How much of that is the same for every move? How much did the
      gap between bluffs and other moves shrink? Does the move come from units that raise the score or from units that
      lower it? And how closely does a fresh detector's score follow the old one?

**26 December 2026, stage 7, after a strict review of the paper.** A fresh Claude agent attacked the finished paper. Its main
point: type A offers far fewer comparisons than type B, and we never compared the two types with each other.

29. **Could the test have missed it in type A?** Two side reports, written down here before they were run. They change no
    verdict, only the words around it. Nothing looks inside a network on the sealed half again, and the final test is not
    repeated.
    - *Difference.* From the stored points of the final test, new networks: the score of type B minus the score of type A, with
      the same spots drawn for both and a 97.5% interval. If it includes zero, we say that the types are not shown to differ.
      (The reviewer's own estimate from the published numbers was about -0.6 to +12 points.)
    - *Few comparisons.* First networks, open half only. From every type B network, hands are taken away at random until it has
      no more comparisons than the type A network with the same seed. Then the test runs as in stage 4 on the open half, with
      all controls, and the full rule decides. This is repeated, each time with other hands and with spots and networks drawn
      again. With all comparisons a faint yes came out in 92% of such tries. If it now comes out in less than 80%, the bar of
      section 7 for planted signals, we say that a signal as faint as type B's could have been missed in type A.
