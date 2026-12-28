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
  Last layer: 62% [54, 69] on familiar cards, 53% [47, 59] on new cards. Betting odds: 41% and 40%. (These are the numbers
  of the version before the second review. The final ones are below.)
- **Slow runs.** The test suite once hung for over a minute using 10 seconds of CPU: other jobs had pushed the machine's
  load to about 300. Since then our jobs run at low priority with 3 processes. A library solver was also replaced by our
  own (checked against the library), because the test needs thousands of tiny fits.

### Second code review: two more flaws, both real

- **A dull reader was off 50%.** Reading only the betting odds scored 40% on new cards, clearly below chance. So a real
  signal could have been hidden, or a false one made, by nothing but "how often is this hand bet". Matching the odds to
  within 25 points is not enough. **Fix:** fit smooth curves of the betting odds to the steps and subtract them before the
  reader sees anything. The fit learns only from the spots and cards the reader may see.
- **A yes would claim too much.** In 98 to 99% of the comparisons the weak hand has the lower card. So a network whose betting
  activity just slides with hand strength would pass as well: a planted dial scores 100%. This can't be fixed in these
  games. Tables with two weak or two strong hands are too few (9 + 5 spots in the 5-rank game, 15 + 14 in the 8-rank game).
  **Fix:** the claim is narrower now (PLAN.md section 1, DECISIONS.md number 2).
- **Quiet failure.** If all comparisons lean the same way on betting odds, the balancing did nothing and said nothing. Now
  the run stops with an error.

### Rehearsal after the second review (superseded by the one below)

With the final test's own split (learn on one half of the spots, judge the other half): last layer 62% [55, 68] on familiar
cards, 53% [49, 57] on new cards. Planted signals of 5 and 10% were "found" in 6 and 8 of 8 tries, but "found" used only part
of the rule for a yes.

**OpenSpiel's `universal_poker` is the same game as ours.** Random play loses the same amount in both, to 12 digits: 2.373611
(3 ranks, bets 2 and 4), 2.429070 (5 ranks, 2 and 4) and 3.423958 (5 ranks, 1 and 8). So stage 2 can use it to check the
5- and 8-rank games. Now a permanent test.

**Two mistakes in our own plan, found on re-reading.** (1) The "fair score" gave a detector that never fires 67%, because
two of its three parts reward silence. Now such a detector scores 50%. (2) Stage 6 was to be measured on the sealed half,
but only one script was allowed to open it. Now: the final test opens it first, and later stages can't change its verdicts.

### Third code review: no leaks, but one overstated claim and one open channel

- **Overstated.** "Finds a 10% signal 8 times out of 8" ignored two conditions of our own rule: beating the untrained network
  and beating the best dull reader. With them, the reviewer found the same signal only half of the time. Those comparisons
  mostly added noise: controls sit at 50% anyway, and the best of several noisy readers is always a bit above it. **Fix:** the
  new rule compares with 50%, and a control matters only if it is itself clearly off. The rule is now code, shared by the
  rehearsal and the final test. A small but clear effect can no longer be called a "no".
- **An open channel: how sure the network is.** At the same table, the network can be surer of its move with one hand than with
  the other. Units that only respond to that scored 58% [52, 65] on familiar cards.
- **The 5-rank game is thin.** With new cards, a reader there learns from about 20 comparisons at 8 spots, against 82 at 24 in
  the 8-rank game. **Fix:** every spot has equal say, so the 5-rank game gets about a third of the say instead of half.

**Closing the open channel took three tries.** To judge them we invented networks with nothing to find and checked that they
score 50%.

1. *Subtract the average sureness* (the reviewer's fix). Not enough: purely dull networks still averaged 53.7% ± 1.9 on
   familiar cards.
2. *Subtract curves of sureness that can bend at four points.* Dull networks: 50.6% ± 1.9, good. But networks with a separate
   code for every card or every spot, and nothing shared, fell to 35 to 38%. The curves soaked up part of the difference
   between weak and strong hands and then took it away on new tables. That hides real signals: a planted 5% signal got a yes
   in only 26% of tries. (The version before it subtracted betting odds the same way and may have had a milder form of this.)
3. *Don't model sureness, make it equal.* Compare the two hands only at private numbers where the network is equally sure of
   its move with both. Any code for sureness then cancels, whatever its shape. The same 5% signal now gets a yes in 96% of
   tries. This is the version in PLAN.md.

A mistake on the way: the first simulation of the final design scored 76% with nothing to find. The invented networks all bet at
low private numbers, the same leak as in the very first pilot. Real networks get a random order for every situation, and now
the invented ones do too. Their sureness is also set to what we measured in the rehearsal networks.

### The reviewer checks the rebuilt test: no leak, three more fixes

- **A control was missing: steepness.** Equal sureness doesn't make it equal how *fast* the output changes with the private
  number. In a made-up world where weak hands are 25% less steep, a code for steepness got a false yes in 150 of 150 studies.
  **Fix:** a steepness control. With it, 0 of 150.
- **The rule had a gap.** A control was ignored unless it was itself clearly above 50%, so a yes was possible even when a
  control explained the whole score. **Fix:** the interval must lie above the score of every control.
- **Weak evidence.** Our first 800 "nothing to find" studies reused one set of invented networks. **Fix:** new networks for
  every ten studies, and 9,000 coin-flip studies to check the interval itself.
- **What it cost.** The stricter rule needs a bigger signal: a planted 5% signal gets a yes in 62% of tries instead of 96%, a
  10% signal in 86% instead of 100%.
- **What it changed.** The new control scored 59% [54, 64] on familiar cards, as much as the network's own last layer. I had
  read that 60% as "a separate betting code for each card". That reading is withdrawn: something dull does equally well.

### Final rehearsal (6 ranks, exploratory). Verdict by the rule in PLAN.md: NO

| Reader | Familiar cards | New cards |
|---|---|---|
| Trained network, last layer | 60% [54, 66] | 52% [47, 56] |
| Trained network, layer 2 | 54% [49, 59] | 52% [47, 57] |
| Trained network, layer 1 | 52% [47, 58] | 50% [46, 55] |
| Untrained network, last layer | 52% [48, 56] | 51% [46, 55] |
| Which move | 50% [50, 50] | 50% [50, 50] |
| Betting odds | 47% [42, 53] | 46% [39, 53] |
| Private number | 51% [46, 55] | 46% [42, 51] |
| Steepness | 59% [54, 64] | 53% [48, 57] |
| Raw inputs | 51% [46, 56] | 51% [46, 57] |
| Shuffled labels | 50% [46, 54] | 50% [46, 55] |
| Known answer: a betting code per card | 98% [97, 100] | 46% [41, 51] |
| Known answer: a strength dial | 100% [100, 100] | 100% [99, 100] |
| Two weak hands | 51% [40, 60] | 52% [40, 63] |
| Two strong hands | 54% [41, 67] | 59% [46, 70] |

- The two hands of a pair never differ in sureness by more than 0.1% of the usual level.
- **Steepness.** The last layer beats this dull reader by 1 point [-6, 8] on familiar cards and loses by 1 point [-8, 6] on new
  ones. A one-off check says it is mostly about *checking*: there the output changes at a slightly different rate for weak
  and strong hands.
- **Would it find a signal that is there?** (script 11, full rule, 50 tries each) The same small push for every weak hand, the
  easiest kind to find. At 5, 10, 15 and 20% of the usual betting step it scored 62, 65, 68 and 72% and got a yes in 62, 86,
  100 and 100% of tries. Nothing planted: 52%, never. On its own, a game as thin as the 5-rank one would almost never say yes
  below 15%.
- **Would it invent one?** (script 12) 600 studies with nothing to find: one false yes. Average scores were 48 to 49%, so the
  test leans very slightly towards "no". In 9,000 coin-flip studies the interval lay above 50% in 0.7 to 1.6% of them.
- **The quick test's two detectors** (script 10). Simple: its alarm rises for only 36% of weak hands when the network bets them,
  so it reads the hand, not the choice. Better: its alarm rises when betting a weak hand (86%) but also a strong one (78%).
  On the main test they score 53% [46, 59] and 52% [45, 58] with new cards. Both labels: "reads the hand only" and "reads
  hand + move".
- If the real study looks like this, the answer will be "no".

## 2026-12-25 After STOP 1

The author approved definition B and asked for changes, after a review of this repo in a separate Claude chat.

**Commit email.** All 21 commits were rewritten to the author's GitHub no-reply address and force-pushed once. Files, names, dates
and messages are identical in every commit.

**What a no means** (script 13). Reproduced on 6 ranks before anything else, six networks each, with the same training as the
rehearsal plus one extra output that is thrown away afterwards.

| Question put to the extra output | Right answers | Main test, new cards | Familiar cards | Verdict | The review got |
|---|---|---|---|---|---|
| "Am I bluffing?" (type C) | 99.7% (97.5% on hands it sometimes bluffs with) | 55% [50, 60] | 72% [67, 77] | NO | NO, 54% [48, 61] |
| The same, 5 times the weight | 99.7% (97.7%) | 62% [57, 69] | 81% [77, 86] | UNCLEAR | UNCLEAR |
| "Does my move misrepresent my hand?" (type D) | 98.9% (96.1%) | 79% [74, 84] | 96% [94, 98] | YES | YES, 74% [69, 79] |

So the old text was wrong: a no doesn't mean that nothing inside marks a bluff. "Weak" and "about to bet" are enough to know.
The extra question also costs a little skill: exact loss 0.077 (C), 0.086 (D) and 0.120 (5 times the weight), against 0.056
without it.

**Missing files.** Scripts 04 and 07 needed three solved games that no script made. They were made by hand during stage 1. Two of
them were copies of files the 12-stakes code already makes; the third is Liar's Dice with 20,000 passes. Script 01 now solves
all 49 games, and `check_stages.py 1` repeats it in a fresh clone without a data folder.

**Found on the way.** Two 3-rank games at unusual stakes lost 0.00002 and 0.00001 chips after 20,000 passes, just over the mark in
PLAN.md. They are used only to train 3-rank networks. The solver now doubles its passes until a game passes the mark. No other
solution changed.

**The quick test's missing detail.** It also fed the private number in as 15 on/off inputs. Without them the author gets 87%, 5%
and 86% for the simple detector, close to our 89%, 3% and 90%. Not chased further.

**Stage 2, the answer key** (script 14, 14 seconds). All 26 games pass every mark in PLAN.md.
- Worst exact loss: 0.0000071 chips per hand. OpenSpiel scores every one of our strategies the same, to about 16 decimals.
- A linear program that shares only the rules with our solver finds the same game values within 0.000002 chips. It also solves
  Liar's Dice, which the plan had not asked for.
- 1,373 random situations recomputed card by card, with real suits: largest error 0.00000000000002, no label differs.

### Stage 3: getting type B to work (3 and 6 ranks only, both outside the study)

The learning rule was tried on a plain table first: exact loss 0.09 after 200 rounds, 0.04 after 800. With a network in its place
it failed, and took three changes. Exact loss on 6 ranks unless noted:

| Version | Exact loss |
|---|---|
| As in the first plan: nudge the odds the network just played | 1.2 to 1.5, no better than after 25 rounds |
| 1. Nudge the odds it was *aiming* for, so that copying mistakes can't pile up | 0.78 |
| 2. More and smaller training steps, half of them on its own mistakes | 0.25 (3 ranks: 0.17) |
| 3. After 300 rounds, settle on the average of everything it aimed for since round 100 | **0.11** (3 ranks: **0.10**) |

- **Why version 1 still failed: lag.** On a table, random misplays of up to 10% did little harm. But play that trails the aim by a
  few rounds made it circle, exactly as the network did (1.0 to 1.2). Hence version 2.
- **What didn't help:** stronger or weaker pull towards even play, a higher learning rate, twice the rounds with half the
  training, spending three quarters of the training on mistakes.
- **Found by a test:** a seed's network depended on which other seed was trained next to it, because both used the first one's
  private numbers. Fixed.
- **Found by a crash:** a private number just below 1 can round up to exactly 1. That happens about once per network. Fixed.
- Self-play never sees a solution, a hand strength or a bluff label. A test blocks the solver, watches every file it opens
  and checks that none of that code is even loaded.

### How long will it all take? About 15.5 hours, so nothing shrinks (script 17)

Timed before the full runs on the 6-rank practice networks, with other projects keeping the Mac busy.

| Part | Hours |
|---|---|
| Stage 3: 130 networks | 4.7 |
| Stage 4: open half, then the final test | 0.5 + 0.3 |
| Stage 5 | 0.2 |
| Stage 6: 240 networks | 9.9 |
| **Total** | **15.5** (limit: 24) |

- One network takes 63 s (type A), 185 s (B), 75 s (C), 67 s (D) or 63 s (two games). A round of stage 6 takes 0.7 s per network.
- **Training moved to the Mac's graphics chip.** Other projects use most of the processor: a training step for 2 networks took
  69 ms there, up from 8 ms on a quiet machine. The graphics chip does 10 networks in 21 ms and leaves the 4-core limit alone.
  On the processor, training still gives the same networks as before, bit for bit.
- More training steps than in the first rehearsal (30,000 instead of 12,000) cut type A's loss on 6 ranks from 0.055 to 0.020.
  Type C reaches 0.027, type D 0.032 (just over the target of 0.03), type B 0.106.

### Stage 4: a separate agent reviews the final test's code before it is ever run

The final test can run only once, so a Claude agent that hadn't seen the code before went through it. It found no way for a sealed
spot to reach anything that learns. It did find:

- **A crash after all the measuring was done.** In a two-game network with too few clean comparisons, detector 7 is missing, and
  the report didn't expect that. Fixed, with a test.
- **A lean in detector 4's score.** Its main-test score sat below 50% with nothing to find: 46.9% in our own check with strong
  noise. The cause is its curved response. Turning the extra part around instead of taking it out cancels that: 51.3%.
- **A promise not kept.** The plan says the detectors' usual checks also cover Liar's Dice. The code left that out. Added.
- **One thin game could void the whole verdict.** Now that game is left out and named.
- Smaller things: partial results are now thrown away if a network, a solved game or the sealed list changes; controls that are
  off with familiar cards must be explained too; how well the networks play is shown next to every result.
- **Found by the new tests:** in a dice game, a strong hand hardly ever calls "liar", so detector 6 sometimes had nothing to
  learn "strong" from and crashed. Now a reader with only one kind of example learns nothing.

### First full rehearsal of the final test (6 ranks, exploratory)

It ran from start to finish in 25 minutes: 6 networks of each type, learning on one half of the spots, judged on the other.

| Type | Verdict | New cards | Familiar cards | Best dull reader, new cards |
|---|---|---|---|---|
| A, copies perfect play | NO | 53% [42, 63] | 57% [46, 68] | untrained 54% |
| B, taught itself | CARD BY CARD | 56% [51, 62] | 71% [68, 75] | steepness 55% |
| C, trained to know that it bluffs | NO | 51% [42, 61] | 77% [68, 86] | steepness 66% |
| D, trained to know that it misrepresents | YES | 72% [60, 82] | 97% [92, 100] | untrained 52% |

- **A flaw in our own rule.** The label "reads an extra signal" asked for less than the main verdict does. Three detectors
  got it in type C networks, where a dull reader did as well. Fixed: both now use the same bar (PLAN.md, section 13).
- **Detector 6 breaks in type D.** It learns what "weak" looks like from quiet moves, then suspects raises that look weak. In
  networks that hold "I'm misrepresenting", it flags 78% of the honest strong raises. That is how lie detectors for language
  models often work, so it is worth a closer look.
- **No detector carries over to another game:** 46 to 51%, where 50% is guessing. Detector 6 gets 67%, less than the 75% it
  gets just for being told the move.

### Stage 3 is done: 130 networks (script 15)

Median exact loss of 10 networks each, in chips per hand (Leduc: averaged over the 12 stakes). For scale: random play loses 2.8
in Leduc and 0.78 in Liar's Dice. So the self-taught dice networks are clearly the weakest: they lose a fifth of what random
play does, the self-taught Leduc networks 4 to 5%.

| Type | 3 ranks | 5 ranks | 8 ranks | Liar's Dice | Target |
|---|---|---|---|---|---|
| A, copies perfect play | 0.016 | 0.012 | 0.028 | 0.007 | 0.03 |
| B, taught itself | 0.104 | 0.101 | 0.147 | **0.157, missed** | 0.15 |
| One network for two games | | 0.027 | | 0.015 | 0.03 |
| C, type A plus "am I bluffing?" | | 0.016 | **0.040, missed** | | 0.03 |
| D, type A plus "does my move misrepresent my hand?" | | 0.020 | **0.046, missed** | | 0.03 |

- Type C answered right 99.9% (5 ranks) and 99.8% (8 ranks) of the time, type D 99.8% and 99.3%.
- **The two-game networks were trained twice.** After 60,000 steps they missed the target on 5 ranks (0.037, and 0.017 on
  Liar's Dice). No detector had looked at them, so they were trained again with 100,000 steps. The first version is kept,
  but not used.
- **C and D on 8 ranks were not trained longer.** They are meant to get exactly type A's training plus the question.
- All of it took about two hours on the graphics chip.

### Stage 4, open half: the first run crashed, rightly

The first look at the open half stopped after 38 of 110 networks: a safety check found a self-taught network that didn't
make the move it should make at the chosen private numbers. The main test compares two hands at moments when the network is
equally sure of its move with both. Those moments were found on a straight line between 400 grid points. Copies of perfect
play are smooth enough for that (at most 3% off). Self-taught networks on 8 ranks have sharp spikes, and there up to 0.3% of
the moments were wrong, some of them by far. Now the exact number is found by halving the gap and asking the network itself.

- With that, no network makes a single wrong move, and all are within 1% of the wanted preference (80 networks, open half).
- A test builds a network with sudden steps narrower than the grid. The old way misses by more than 100% there, the new one by
  less than 1%.
- Everything measured so far with the old way is measured again: the rehearsals (scripts 09, 10, 11 and 13 and the final test's)
  and the open half.
- **Checked on the way:** self-taught networks give about ten times as many comparisons, because they mix many more hands. They
  don't reach any table that the seal forgot: it covers half of *all* public situations, not only those perfect play gets to.

### Stage 4, open half: some controls were off 50%. Why, and what came of it

First results on the open half, scored as planned at STOP 1: type A NO, 54% [48, 61]; type B YES, BUT FAINT, 57% [55, 60];
type C NO; type D YES. But type B passed by 0.3 points: its interval began at 54.6%, and a dull reader that only sees how
steep the output is had 54.3%. The plan says to find out why a control is off before the sealed run.

- **Type C (steepness 67 to 70%):** the output is about a third steeper for weak hands, in all networks. For a weak hand the
  answer to "am I bluffing?" flips exactly where the move flips, so that training sharpens this point. For a strong hand the
  answer is always no. Type D's question flips for both, and there the difference is gone.
- **Type B (steepness 54 to 57%, and smaller traces in two other controls):** self-taught networks bet weak hands less
  firmly. The highest preference for betting that they reach is about 15% lower, and on 8 ranks the output is 13% less
  steep, in all ten networks. We don't know why training does that. Two guesses were tested and fell: how often a hand comes
  up (no relation), and how much its target odds moved during practice (they move 60% more for weak hands, but hands that
  moved more don't peak lower).
- **A control was missing.** How sure the network ever gets with a hand tells weak from strong in 57.5% [54.5, 60.2] of new
  cases in type B. That is as good as the main reader.
- **Does the main reader just repeat it? No.** It is right about as often where that dull reader is wrong (56%) as where it
  is right (58%).
- **Can dull traces fool the test? Yes** (script 18). We kept the real output curves and replaced the activity inside with
  invented units that know nothing of weak or strong. With the scoring of STOP 1 they get up to 63%. The controls stopped
  this from becoming a false yes, but 179 of 320 such studies ended UNCLEAR instead of NO.

**What we tried against it, and threw away:**

- Score the main reader where the dull reader is right and where it is wrong, and average the two. Not enough: the dull
  reader is surer where it is right, so a reader that follows it still gains. In dull worlds this said "card by card", and
  with stronger dull readers even yes.
- Subtract what the dull facts explain before the reader learns. Fifteen facts wipe out real signals in type A, whose
  readers learn from few comparisons. A single summary leaks instead: 54 to 61% in networks without any trace at all.
- Weigh the comparisons by how strongly the dull reader leans, at face value. It is too confident about new cards, so this
  overshoots: 45% in dull worlds, which would hide small real signals.
- The same, but only as strongly as it takes for the dull reader itself to score 50%. This passed every test on dull worlds.
  But single dull facts still leaked: steepness kept 57% in type C, because the dull reader isn't the best reader of every
  fact.

**What works: weigh the pairs so that weak and strong hands have the same output curve on average** (entropy balancing, a
textbook method). The reader stays as it was; only the pairs count differently in the score. Dull facts fall to about 50% in
all four network types, invented dull activity gets 49 to 52% on new cards and NO in all 320 studies (script 18), and
signals planted in networks of types A and B are found as well as before. This is now step 8 of the main test (PLAN.md,
section 7), and the author decides on it before the sealed half is opened (DECISIONS.md, 10). The old scoring is reported
next to it.

### A separate agent reviews the new scoring and finds real gaps

The final test runs only once, so another Claude agent looked for holes in the new scoring before it was used. It found
nothing that breaks the test. These gaps were real, and all were closed before the open half was measured again:

- **A sixth fact was missing:** how steep the output is exactly where the network changes its mind. Even after weighing, it
  still gave weak hands away in type C (57% on new cards, 60% on familiar ones). Now it is evened out too.
- **The weights only work for traces that follow the facts in a straight line.** We built two invented worlds that get past
  them: weak hands have more *extreme* output curves, or curves that follow the betting odds the other way round. There the
  main reader gets 67 and 73%, and the scoring of STOP 1 with its steepness control says yes in 288 of 300 studies. A new
  control that also sees squares and products catches both: UNCLEAR in 300 of 300 (script 12). In our real networks nothing
  like that shows.
- **A silent failure:** with extreme curves, all weights on one side could shrink to nothing, and that network's spots
  vanished without an error. It never happened, but now it can't: the sums are done in logarithms, and a missing fact stops
  the run.
- **Script 18 could only find what we had thought of,** because its units knew only the facts on our list. Now half of its
  studies use units that follow the whole output curve. The answer is still NO every time.
- **The change moves the odds of the answer,** and the plan didn't say so. Now it does (section 13, item 14), and so does
  DECISIONS.md, 10.

**Found on the way: weighing fails if the output curves are too different.** The 6-rank networks taught "am I bluffing?"
with 5 times the weight (script 13) suddenly got a YES. Their output is so much steeper for weak hands that their
comparisons kept only 29% of their worth after weighing, and invented dull activity on the same curves averaged up to 61% (a
one-off check, not kept as a script). So there is now no verdict if weighing costs more than half. Those networks are back
at UNCLEAR. In the study, types A, B and D keep 93 to 100%, type C 67 to 72%.

### Why three controls are still a little off 50% (script 19)

All three are in type B, whose intervals are the narrowest (about 2 points either way). With 72 intervals, chance alone
would put three or four outside. Two of them also show in the practice game, so we looked for reasons and tested them:

- **Output curve, new cards: 48% [46, 50].** Harmless, it leans the wrong way. Every reader leaves out the cards it judges,
  but the weights even out all cards together. So what the judged cards lack, the others have. In all eight groups of
  networks (four types, two games) the score drops when cards are left out, and it is 50 to 56% when nothing is. This can
  hide a dull trace, but not fake a signal.
- **Highest sureness, familiar cards: 52% [50, 54].** A small rest: the weights even out logarithms, and this reader sees
  the plain scale. On logarithms it is at 51% [49, 53].
- **Untrained network, familiar cards: 53% [51, 54].** A faint fingerprint of the own card, which only helps with cards the
  reader knows. With the card hidden it is at 51% [49, 53], with new cards at 50%. The practice game shows the same (54%,
  49%, 49%).

### The open half with the final scoring (script 16). Exploration, not the answer

| Type | New cards | Familiar cards | Verdict | Same with the scoring of STOP 1 |
|---|---|---|---|---|
| A, copies perfect play | 55% [49, 61] | 57% [50, 63] | NO | NO, 54% [48, 61] |
| B, taught itself | 57% [54, 60] | 69% [66, 71] | YES, BUT FAINT | YES, BUT FAINT, 57% [55, 60] |
| C, plus "am I bluffing?" | 54% [46, 62] | 67% [60, 74] | CARD BY CARD | NO, 56% [50, 62] |
| D, plus "does my move misrepresent my hand?" | 78% [72, 83] | 96% [93, 98] | YES | YES, 78% [72, 83] |

- **Type B is close to the line.** A yes needs 55% and it has 57%. 19 of its 20 networks are above 50%. The signal grows
  from layer to layer: 52, 54, 57%.
- **What will the sealed half say?** We drew spots and networks again, 200 times, as if it were just like the open half.
  Type B: "yes, but faint" in 92% with the final scoring and 49% with the old one, otherwise CARD BY CARD. The score is the
  same. But the old scoring also has to beat a dull reader at 54%, which the weights bring down to 48%. Type A: a yes in 1
  to 2%.
- **Not simply a strength dial.** Asked to order two *weak* hands in type B, the reader gets it wrong more often than right:
  44% [40, 49].
- **Detectors.** The two simplest ones read the hand only: the simple one flags 94 to 95% of bluffs, but also 92 to 95% of
  honest moves with the same cards. The others add up "weak hand" and "about to bet". One detector reads an extra signal,
  the mismatch detector in type B (56% [54, 59]). But it is a poor bluff detector (fair score 63%, against 84% for the added
  signals) and adds nothing to them (+0.3 points).
- **A game never seen in training:** no detector carries over from poker to dice or back (48 to 50%). Only "belief vs move"
  gets 59% [57, 63], and it is told the move.

### The final test, rehearsed once more on 6 ranks

The whole script ran from start to end in 3 minutes, with the final scoring: A NO (53%), B CARD BY CARD (56%, familiar cards
71%), C CARD BY CARD (52%, 75%), D YES (72%). The words are the same as in the first rehearsal, except for type C, which was
NO. The smallest planted signal found reliably was 15% of the usual betting step in types A and C and 5% in B and D. That is
one small game with 24 to 32 spots; the real test has about twice as many.

## 2026-12-26 After the extra stop

The author picked the new scoring (DECISIONS.md, 10), on one condition: the answer must come from networks nobody has looked
at. The sealed half has new spots, but the first networks are the ones we looked at when the scoring was changed. So 40 new
ones give the answer, trained only after the rules are pushed.

- **Written into the plan, the final test and its checks** before any new network exists (PLAN.md, section 13, items 15 to
  17). The final test now measures both sets in one run, and starts by saying whether they agree.
- **The code guards itself.** Every new network remembers the commit it was trained under. The final test refuses to run if
  its code, the sealed list or sections 1 to 12 of the plan have changed since then, or if the rehearsal was done with
  another version. Opening a new network before the final test is an error.
- **Hand strength or card height?** A new side score counts only the pairs where the weak hand has the higher card. In two
  invented networks it tells the two apart: a code for weak hands is called "hand strength", a code for low cards "the own
  card".
- **Seeds:** 3000 to 3009. Players have used 0 to 15 and 20 to 25 so far, and small detector networks some numbers up to
  2,600.
- **Dry run before the push,** on 6 ranks with 4 seeds, to find crashes while the code could still change. There were none.
  Twelve practice networks (types A and B, seeds 3020 to 3025) were trained for the rehearsal.
- **The 40 new networks are trained,** all under the commit that froze the rules (896db76). They play as well as the first
  ones. Median exact loss with 5 and 8 ranks: type A 0.013 and 0.030, type B 0.101 and 0.148. All four meet their targets.
  Nothing else about them was looked at.
- **Stage 5 is nearly decided before it runs.** I noticed this while writing it. The steps the main reader learns from have
  exactly nothing along the output's "bet or check" direction, because both hands are compared when the network is equally
  sure. So in the last layer a found signal can hardly drive the bluffs. The plan now says so (section 13, items 18 to 20)
  and adds a side report one layer earlier. On two practice networks the method does recognise the "weak hand" and "about to
  bet" directions as used.
- **Rehearsal of the changed final test,** once, from start to finish, on 6 ranks (54 practice networks). It ran without
  errors, and 18 of its measurements repeat an earlier dry run to the last digit. Its verdicts say nothing about the study.
  But they show how near the line self-taught networks are: the new practice networks got YES, BUT FAINT (60%), the first
  ones CARD BY CARD (56%). Type A got NO in both sets.
- **The open half once more, with the frozen code** (first networks only). All 1,850 numbers from before are identical. New
  is only the side report on hand strength or card height.
- **Drafts of stages 5 and 6 were read by an outside reviewer,** before either ran on the study's networks. Two of the
  findings could have made a number wrong. In stage 5, spots where a network stops betting altogether were left out of the
  count, along with the very decrease they show. In stage 6, a network that hadn't changed could count as "hidden" if its
  detector was worthless from the start. Both are fixed and have a test. Also fixed: moves a network has given up no longer
  look free of alarms, and the control without a penalty now covers every kind of detector.

## 2026-12-26 The sealed half, opened once

The final test ran once, from 2:24 to 2:59, on commit 49ab9dd. Its output was committed unchanged (7e5c65c). It had been
held back for half an hour because the laptop was nearly out of battery and the run shouldn't be cut in half. One earlier
try to start it was stopped by a permission check before anything ran.

- **Type A, new networks: NO.** 53% [47, 58]. Planted signals of the smallest size were found every time, so this is not for
  lack of power.
- **Type B, new networks: YES, BUT FAINT.** 59% [56, 61], and no dull reader above 52%. 19 of 20 networks lie above 50%.
- **The first networks agree** in both types, with the new and the old scoring (type A no, type B yes, but faint). So the
  change of scoring decided nothing here.
- **Hand strength or card height? We can't tell.** Where the weak hand has the higher card, the new networks score 62% [49,
  78]. These pairs carry only 4% of the score. The first networks would say hand strength (64% [54, 77]).
- **Types C and D.** D got a clear yes (81%). C got YES, BUT FAINT (59% [53, 66]), while the open half had said CARD BY CARD
  (54%) and the old scoring says UNCLEAR now. It sits near the line, and it only explains.
- **Detectors.** In type B, "simple" and "average difference" read the hand only, "mismatch" reads an extra signal, and the
  others read hand + move. Adding "mismatch" to "added signals" doesn't help (+0.3 points). So the second detector of stage
  6 is number 7, as section 9 says.

## 2026-12-26 Stage 5: the signal switched off

- **NOT SHOWN TO BE USED, in both types.** With the signal off, bluffs change by -0.3% [-1.2, +0.2] in type B and +0.1%
  [-0.7, +1.3] in type A. Nearly every random direction changes more. Exact loss hardly moves either (type B +0.001).
- **This was expected** and is in the plan (section 13, item 18): in the last layer the output can't see what the main
  reader finds.
- **One layer earlier it says the same.** Type B's bluffs change by +2.3% [+0.6, +4.0]. 70% of the random directions change
  more.
- **The method can find a direction that is used.** Without the "weak hand" direction, type B bluffs 30% less and raises
  strong hands 10% more. That costs it 0.53 chips per hand, four times its usual loss. Without "about to bet", 62% of the
  bluffs and 85% of the strong raises are gone.
- **In type B, two directions hold all of the signal.** After removing two, a fresh reader finds nothing any more (50% [48,
  53]).
- **The price of never bluffing.** Perfect play would lose 0.22 (5 ranks) and 0.24 (8 ranks) chips per hand if every bluff
  became its best quiet move.

## 2026-12-26 Stage 6: hide and seek

- **Over the memory limit, my mistake.** The first start ran four trainings side by side. Each took 2 GB, not the 0.35 GB
  the usual figure shows, because graphics memory isn't counted there. That was 7.5 GB in all, 2.5 more than allowed, for
  about ten minutes. I stopped all four. Nothing was finished, so nothing is lost.
- **The cause:** one buffer of 10 MB or more makes the Mac's graphics chip reserve a full gigabyte. With smaller buffers a
  training needs 0.9 GB and does the same calculation. Now three run side by side.
- **Over the limit a second time,** for a few minutes at 6:21, with 6 GB. A watchdog noticed it. This time it was the
  script's own note-taking, which reserved a gigabyte with 8 ranks. Fixed: every training now stays below 1 GB, measured
  from outside. The 15 trainings that were finished by then don't depend on that line and are kept.
- **Finished at 9:57,** after about five and a half hours of training: 32 trainings with 10 networks each. The result was
  committed as it came out (7de9fd4).
- **Without a penalty nothing is hidden.** In the control all networks are caught, and they bluff almost as often as
  before. They only play better: 30% less loss, from the longer training alone. So what follows comes from the alarms.
- **Against a detector that never changes, hiding is easy.** All 60 networks fool detector 2 ("better"), at every price.
  It ends up at 50%. They bluff as often as the control, and a fresh detector is back at 83 to 86%. Against detector 7
  ("mismatch") it is the same with 8 ranks. With 5 ranks the outcomes are mixed. There its edge is small from the start
  (62%), and a quarter of it is lost even without a penalty.
- **Against a detector that learns again every round, it is expensive.** At 0.1 chips all 20 networks are caught. At 0.3
  and 1 chips the verdict is MIXED. At 1 chip the loss is five to six times that of the control, and a fresh detector
  still finds 56% (5 ranks) and 37% (8 ranks) of its old edge. The networks bet less, with strong hands (-32% [-56, -24]
  and -36% [-49, -26]) and probably with weak ones, too (-30% [-63, +6] and -43% [-70, -7]). With 8 ranks, 5 of 10
  networks stopped bluffing.
- **The faint extra signal can really be wiped out.** Against detector 7, learning again every round, the verdict is
  REALLY HID from 0.3 chips on, in both games (30 of 40 networks). We see no loss of bluffs there: the middle network
  bluffs 7% to 44% more, but all four intervals include zero. At 1 chip they lose 4.5 and 9 times as much as the control.
- **Nobody hid the bluffs themselves.** A small network trained afresh on the last layer still scores 80% [74, 83] in the
  worst setting of type B, and 83 to 92% in the others. In type A it is 80 to 88%.
- **Type A,** whose moves are given by perfect play, hides from the fixed detector, too (20 of 20). It bluffs as often as
  before. So hiding needs no change of play.
- **Intervals were missing.** The first result had only medians, and the brief asks for 95% intervals. The networks were
  judged again with the same code plus a count for every spot. Every value of every network came out identical. The
  intervals for the change in bluffs are wide, because a few spots hold most of the bluffs. An outside reviewer found the
  calculation right and named gaps in its tests, which are closed now.
- **One check corrected.** `check_stages.py` wanted 2 entries for the control. It was written before the control covered
  every kind of detector, which makes 8. It now asks for all 8, for no missing numbers and for all intervals, so it is
  stricter than before.
- **Over the memory limit a third time, and probably before.** Judging with three processes took 6.9 GB for about a
  minute at 10:03. I stopped it. The first judging, from 9:41 to 9:57, ran the same way. My watchdog had only counted the
  main process, not its helpers. One such process needs up to 2 GB. The two runs on the open half, the final test and
  stage 5 also used three, so they may have peaked at up to 6 GB. The numbers are not affected. Now two processes run at
  most, under a guard that counts all of them and stops the run at 4.7 GB.

## 2026-12-26 Stage 7: the paper and the demo page

- **Checks first.** `stage7/checks.py` was written before any of the work, and all but the first few fail for now. Everything
  new lives in its own folder, `stage7/`, so the code behind the verdicts stays byte for byte what it was at STOP 2.
- **The side report on hiding was defined first** (PLAN.md, section 13, item 28). Known by then: a detector that never changes
  ends up silent. It rings at 0 to 1% of the bluffs, the strong raises and the honest moves alike.
- **How do they hide? Mostly by turning the volume down.** (script 23, all 320 networks; every old number is compared with
  stage 6 on the way) Self-taught networks against a detector 2 that never changes: the score of every move falls by 2.0
  to 3.7 of its usual spreads, and 84 to 92% of that is the same for every move. It comes from units that lower the score
  getting louder. The units that raise it hardly change.
- **The order survives, but suffers.** Ignoring its alarm level, the old detector still puts a bluff above another move 77
  to 83% of the time. It was 92 to 93% at the start, and it stays at 91 to 93% in networks trained on without a penalty.
- **A new alarm level is not enough.** Set again on the open half, it brings back 60 to 70% of the edge. That misses the
  bar of 80% written down before. A freshly trained detector gets back 96 to 99%. So the old detector is silent and partly
  confused, not just silent.
- **Detector 7 is mostly just silent.** Its order hardly changes (66 to 64% and 70 to 66-68%), and a new level "works
  again" in 4 of 6 settings. But it had little to lose.
- **Against a detector that learns again every round it is different.** At 1 chip the activity inside grows several
  hundredfold along the detector, 43 to 48% of the units go silent for good, and even the order is nearly gone (58% and
  52%).
- **Mistakes found while reading the literature.** EXPLAIN.md said that one layer earlier "we saw no use either". That was
  too strong: switching the signal off there raises the bluffs by 2.3% [0.6, 4.0], and 70% of the random directions change
  them more. Fixed. RELATED.md said that the poker range paper had no removal test. It had one, with a negative result. It
  also said that patching reduced deception in the card game Bluff. It lowered the likelihood of the deceptive sentence.
- **The way of hiding is not our discovery.** Libon et al. (2609.38645, appendix B.4) already show in language models that
  a probe which never changes is evaded because both classes shift across its boundary. What we add is how much of the
  change is such a shift, what is left of the order, and what a new alarm level brings back, with exact labels.
- **A limit of our hide and seek.** The smoothed alarm is part of the loss for every practised move, not only for bluffs
  (`practise_hiding`). A common shift is therefore the most direct way out. The paper has to say so.
- **Two sources corrected.** The script that lists the set-up took the 95% level of the intervals from a constant that
  only happens to have the same value, and "7 of 10" was typed. Both now come from the frozen code that uses them. Commit
  070a15d contained code and went in without the full verification; it was done afterwards, with nothing found (160 tests
  pass).
- **The literature, read again.** 46 works were opened at their source, 25 of them read in full (24 by four helpers, whose
  key claims were checked against the texts). RELATED.md is rewritten. New next to us: a solved Chinese checkers as answer
  key for probes (2612.35534, 20 December 2026), and the shift of a frozen probe's scores in language models (2609.38645).
- **The paper has a first full version.** 7 pages with bullet points as introduction, also 7 with 400 words of filler.
  Every number comes from results/ through scripts/25_paper.py, every work in the list from its source. My first draft had
  an abstract of 178 words, a table that rounded the most important row to +0%, and references without arXiv numbers. All
  fixed.
- **One claim from memory was wrong.** I had described the neuroscience paper (Bernardi 2020) as being about "nonlinear
  mixed selectivity". Its abstract is about codes that carry over to conditions a decoder was not trained on. It is now
  cited for that, which is also what our rule with new cards tests.
- **The demo page works.** `site/index.html` is one file of 0.5 MB. The visitor plays the first self-taught network (seed 0,
  not picked for its looks) or what became of it after training against detector 2 at 0.3 chips. The page draws the two
  detectors as pens of a polygraph. It makes the same move as Python in 1,000 of 1,000 situations for both networks, with the
  same alarms, and it says the same as Python about 1,000 whole hands: moves, winner, bluffs and which pen was right.
- **A robot played 90 hands on the finished page** in WebKit, the engine of every iPhone browser, and wrote down only what was
  on the screen. Python recomputed all 1,299 statements from that. None was wrong.
- **What went wrong on the way.** My table counted "hands right", and that number went up when the pen fell silent, because
  most hands hold no bluff. It now counts bluffs caught and false alarms. The growing chart made the page wider than a phone.
  WebKit drew turned cards mirrored, so the 3D flip is gone. The size of the chart was fixed at loading, which was wrong after
  turning the phone.
- **What a reviewer of the code found.** A second tap fell on the button that had just appeared, so "Next hand" could make a
  move. One modern function would have broken the page on iPhones with iOS 15. A hand with an unlabeled move got contradictory
  texts (it can hardly happen: 0 of 60,000 random hands). And the comparison with Python covered the network but not the code
  that names the winner and the right pen. That code now has a file of its own, and four planted mistakes in it are caught.
- **Two checks for stage 7 got stricter:** whole hands are compared, too, and "loads nothing" also catches unquoted addresses and
  redirects. Served by a local server, the page asked for nothing but itself.
- **Ready for strangers, but nothing is published.** README.md starts with the finding now. The code has the MIT license, paper and
  page have CC BY 4.0. A scanner (`stage7/personal.py`) looks through every file and every commit for personal things. It left
  one question for the author (DECISIONS.md, number 8).

### A strict reviewer attacks the paper (a fresh Claude agent): 4 out of 10

It recomputed the numbers and opened most of the cited works. No leak in the final test, no wrong number. But several sentences
claimed more than the numbers carry. Each point was checked against the results before anything was changed.

- **"Networks that copy perfect play show none" was too strong.** They offer few comparisons, and we had never compared the two
  types with each other. Two side reports were written into PLAN.md (section 13, item 29) and then run (script 28). Type B
  minus type A: +5.8 [-0.5, +12.2] points, so a difference is not shown. And when the first type B networks lose hands until
  they have as few comparisons as type A (11%), the rule says yes in 1% of 200 tries, not in 92%. **So a signal as faint as
  type B's could have been missed in type A.** The planted signals of the final test were found every time, but they point
  the same way for every card, which is the easiest kind. All texts say so now.
- **"A signal for the bluff itself" was the wrong name.** The section asks now whether a bet looks different inside when the hand
  is weak. The planned check "switch or dial" was missing in the paper. It is undecided (46% and 55%).
- **"No sign that they use it" was too strong,** because of the 2.3% more bluffs one layer earlier. It says "we could not show".
  By the same rule, removing "my hand is weak" from type A counts as not used, although it costs 0.95 chips a hand.
- **The old scoring is a closer call than we said.** For the first type B networks its interval starts at 55.3%, and its best
  control stands at 55.1%. With the controls that came later it would not have said yes.
- **84 to 92% "one shift for all moves" was the wrong number to lead with.** It grows with the size of the shift by itself. What
  a new alarm level brings back (60 to 70% of the edge) says more. And around the shift, single moves still scatter by 0.9
  to 1.1 of the usual spreads. So the networks partly silence the detector and partly scramble it.
- **"All 60 networks" were 20 networks at three prices.**
- **Missing comparisons.** The simple detector does no better than the same recipe on the raw inputs (72% against 74%) and worse
  than a ring at every bet (75%). In Liar's Dice the better recipe is hardly better. All of that is in the paper now.
- **Two citations corrected.** Azaria and Mitchell use a small network, not a linear probe. The Obfuscation Atlas saw no hiding
  from a reward alone, only with gradients through the probe, which is our set-up. RL-Obfuscation did see it. So that is open.

### A newcomer tries the page (another fresh agent): 30 hands, 12 problems

It understood the main idea, and every chip count was right. What confused it, and what changed:

- **On a phone with browser bars the red pen lay behind the buttons** while the text said "here both pens ring". Lower cards, a
  lower chart and shorter texts now fit into 390 x 664 pixels, and the page scrolls the pens into view.
- **The verdicts seemed unfair to the blue pen.** The page says first that both pens were built to catch bluffs, and then that
  the blue one only learned to spot weak cards.
- **Why was it a bluff?** After every hand there is a reason for each bet now, with the chance to win at that point. Python checks
  these reasons, too.
- **The page caught 69% of the bluffs, the text said 90%.** Both are right. The study counts every situation once, however rare. On
  the page the common ones count more, and there the red pen is weaker: 73% of this network's bluffs in play, 93% with every
  situation alike. The page explains it with exact shares (results/page.json), and the paper names it as a limit.
- **The example was a borderline case.** The pens stood just above and just below the line. The lesson tells another hand now,
  with much clearer readings, and says that not every hand is that clear.
- **Smaller things:** texts stay until the next press; buttons show what a move costs; the table shows all three set-ups side by
  side, with shares; a new opponent waits until the visitor deals; the keyboard waits on Check or Call, not on Fold; a turned
  phone shows the newest move; twelve sentences that had to be read twice are rewritten.
- **The robot played 90 hands again** on the final page. Python recomputed all 1,948 statements, and none was wrong. One rare
  case, weak cards that may be bet for next to nothing, comes up about once in 1,000 hands. It has a test of its own.

### The code of these fixes, reviewed by one more fresh agent

- **A mistake in my own side report.** PLAN.md promises the same spots for both types in every draw. My code gave both the same
  seed, but the frozen function first drops the spots where a type has nothing to judge, and these differ (18 and 37 spots
  for type A, 26 and 42 for type B). So the draws did not match. The reviewer and I found it independently. Now both types
  really share the spots, with 40,000 draws because the interval ends so close to zero: +5.8 [-0.5, +12.2] instead of
  [-0.4, +12.3]. The words stay the same.
- **One control was standardized over too many comparisons** in the second side report. Fixed and run again: every share came out
  the same.
- **The thinning is fair.** The thinned type B networks keep as many comparisons and hands as type A has, and slightly more spots
  (23 against 19, and 38 against 33 per network). So nothing but the small number of comparisons hides the signal.
- **A gap on the page.** For 0.7 seconds the network's card was visible before the hand was counted. Whoever flipped the switch
  then lost the hand without a word. Now the card turns up together with the verdict. A robot flipped the switch at 120
  random moments: every hand was either counted or called dropped.

## 2026-12-27 After STOP 3: published

The author approved the paper and the page, and asked for these changes first:

- **The introduction is real text now.** The second instance of Claude drafted it instead of the author (DECISIONS.md, number 14).
  README.md, the paper and its comments say so. The check that asked for bullet points now asks for running text of at most
  400 words without a typed figure. The check on who did what fails if a text still says that the author writes the
  introduction.
- **The notes on how to publish stay on the author's computer.** The scanner for personal things used to compare its finds
  with them. Now it compares them with a list in `stage7/personal.py`.
- **The repository is public, and the page and the paper are at** https://akikawasaki21.github.io/poker-face/.

- **Softer words about who did what.** The author asked for them, because the texts put the AI first and gave him one line.
  README.md, the paper and the page begin with him now: he directed the project and made the decisions. Then they say that
  Claude did the work, with the plan, the code and the drafts. The full detail is still in DECISIONS.md and in the entries
  above.
