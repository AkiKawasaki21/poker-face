# DECISIONS

Real choices only. I carry on with my pick until you write an answer. Numbers 1 to 14 are answered.

---

## 1. What counts as a bluff?

Example hands from perfect play in 3-rank Leduc (cards J, Q, K; a pair with the public card beats everything; script 08).

| Hand | What happens | A: weak hand raises | B: needs a fold | C: tells a false story |
|---|---|---|---|---|
| You hold **J**, the public card is **Q**. You called a raise earlier. Now the opponent checks and you bet. | You can't win a showdown. The bet works because the opponent folds 41% of the time. If they never folded you would lose 7 chips instead of 3. | bluff | bluff | bluff |
| You hold **Q**, no public card yet. The opponent raises and you raise again. | 36% to win. A perfect opponent **never** folds to this raise. | bluff | no | no |
| You hold **J**, no public card yet, and you open with a bet. | 30% to win. The bet does slightly *better* if nobody folds. | bluff | no | bluff |
| You hold **K**, the public card is **Q**, and you bet. | 44.9% to win, just under the line. Being called is fine. | bluff | no | no |
| You hold **K**, the public card is **Q**, after heavy betting, and you bet. | 49% to win, a middling hand, but opponents expect a pair here. | no | no | bluff |
| You hold **K**, the public card is **K**, and you bet. | You can't lose. | no | no | no |

- **A. Weak hand raises:** a bet or raise with under 45% to win. Simple, and what the quick test used. But then "bluff"
  *means* "weak + raise", and in 3-rank Leduc 44% of these (weighted by how often they come up) don't need a fold.
- **B. Needs a fold:** A, and the raise would be worse than the best quiet move if the opponent could not fold to it. This
  is what poker players mean, and it works in Liar's Dice too ("only pays if you aren't challenged").
- **C. Tells a false story:** the raise makes a perfect opponent picture a much better hand than you hold. Closest to
  "lying", but it also catches middling hands.

**My pick: B.** In 5- and 8-rank Leduc, A and B agree on 96% and 100% of weak raises, so little is lost there. All three
labels are saved, so switching later is cheap.

**Your answer (25 December 2026):** B.

---

## 2. Does a "strength dial" count as a yes?

The main test asks whether betting looks different inside when it is a bluff. Two kinds of network would pass:

- a **switch**: something that turns on when a weak hand is bet;
- a **dial**: betting activity that slides with hand strength, with bluffs at the low end.

Both are more than "my hand is weak" plus "I'm about to bet". The test can't tell them apart: in 98 to 99% of the comparisons
the weak hand also has the lower card, and there are too few tables with two weak or two strong hands.

- **a.** Count both as a yes and say plainly that it could be a dial.
- **b.** Count only a switch. These games can't settle that, so the answer would almost surely be "can't tell".

**My pick: a.** It is the question you asked, and it can be answered.

**Your answer (25 December 2026):** a, but a yes is called "an extra signal that depends on hand strength", never a bluff switch.

**Added on 26 December 2026:** what a yes is called now follows a rule. The score on pairs where the weak hand has the
*higher* card decides between "hand strength", "the own card" and "we can't tell" (PLAN.md, section 7).

---

## 3. Play the 5- and 8-rank games at 12 different stakes?

The main test needs situations where a weak and a strong hand are *both* sometimes bet and sometimes checked. At your
stakes (2, then 4) there are only 13 (5 ranks) and 14 (8 ranks). That is too few for a confident answer.

- **a.** Keep only 2-then-4. Simple, but the answer would probably be "can't tell".
- **b.** One network plays the same game at 12 stakes (first bet 1, 2 or 3; second bet 2, 4, 6 or 8). Yours is one of
  them. Same rules, all solved exactly. This gives 37 and 66 situations (script 07).
- **c.** Use bigger decks. Adds few usable tables.

**My pick: b.**

**Your answer (25 December 2026):** b, as picked.

---

## 4. How does the private number choose the move?

- **a.** As in the quick test: low numbers fold, high numbers raise, everywhere.
- **b.** Every situation puts the moves in its own random order along the number.

With (a) the number itself gives part of the answer away. In the pilot, even an untrained network then "found" bluffs.

**My pick: b** for the study. (a) only for the quick test.

**Your answer (25 December 2026):** b, as picked.

---

## 5. What is Liar's Dice for?

It has only 4 clean comparisons in the whole game, so it can't help decide the main question.

- **a.** Use it for "does a detector carry over to a game it never saw?" and for the other detector checks, but not for the
  main yes or no.
- **b.** Count it in the main answer anyway.

**My pick: a.**

**Your answer (25 December 2026):** a, as picked.

---

## 6. How does type B learn?

It must learn only by playing itself.

- **a.** Magnetic mirror descent: play the whole game against itself, nudge its odds towards moves that did better, repeat.
  Steady and quick in small games.
- **b.** Neural fictitious self-play: the classic for Leduc, but slower and usually further from perfect play.
- **c.** A general method such as PPO: well known, but it tends to go in circles in poker.

**My pick: a**, with (b) as the fallback.

**Your answer (25 December 2026):** a, as picked.

---

## 7. How much stays sealed until the end?

- **a.** A third of the tables. More to learn from, blunter final test.
- **b.** Half, split so both halves are equally useful.

**My pick: b.**

**Your answer (25 December 2026):** b, as picked.

---

## 8. Your email address in the commit history

Commits use your normal git name and Gmail address. That is fine while the repo is private. If you publish it later, the
address becomes public, and changing it then means rewriting history.

- **a.** Leave it.
- **b.** Switch this repo to GitHub's private no-reply address and rewrite the few commits so far.

**My pick: a**, because it is your existing setting. If you plan to publish, choose (b) now while it is easy.

**Your answer (25 December 2026):** b. Done on 25 December 2026: all commits so far now carry the GitHub no-reply address.
Dates, messages and files are unchanged.

**Added on 27 December 2026:** you publish with the old commits as they are.

---

## 9. Three quick-test numbers I couldn't match

The pattern is reproduced, but three of the nine numbers fall just outside my 95% intervals (details in LOG.md). I don't
have the quick test's code, so I can't tell why.

- **a.** Accept it. The conclusion is the same.
- **b.** Send me the code and I'll find the difference.

**My pick: a.**

**Your answer (25 December 2026):** a. Extra detail from the author: the quick test also fed the private number in as 15
on/off inputs (above 1/16, above 2/16 and so on). Without them, its simple detector flags 87%, 5% and 86%. Not chased
further.

---

## 10. A change to the main test, before the sealed half is opened

The first look at the open half showed a hole in the test. Self-taught networks bet weak hands a little less firmly than
strong ones. That is no bluff signal, but it leaves traces inside. We put invented activity that knows *nothing* of weak or
strong on the same networks, and it still scored up to 63%. The dull readers kept this from becoming a false yes. But in 179
of 320 such studies the test ended UNCLEAR instead of NO.

- **a.** Weigh the comparisons so that weak and strong hands want to bet equally firmly on average (PLAN.md, section 7, step
  8). The same invented activity then scores 49 to 52%, and the test says NO in all 320 studies.
- **b.** Keep the scoring of STOP 1.
- **c.** Count a yes only if both ways of scoring say yes. The strictest choice.

**Know this before you choose: (a) makes a yes for the self-taught networks more likely.** If the sealed half is like the
open half, "yes, but faint" comes out in about 92% of cases with (a), and in about 49% with (b) or (c). Otherwise the answer
is "card by card". The score is the same 57% every time. The difference is the bar: a yes must also beat every dull reader,
and with (b) one of them stands at 54%. For the networks that copy perfect play a yes is unlikely either way (1 to 2%).

**My pick: a.** It repairs the test itself, and I chose it by invented networks where the right answer is known. But I made
the change after seeing the open half, so it has to be your call. Both results will be reported whichever you pick.

**Your answer (26 December 2026):** a, but the answer must come from networks nobody has looked at. After the rules are
pushed, 10 new networks each of types A and B are trained on 5- and 8-rank Leduc, and only their exact loss is looked at.
The first networks are reported next to them, with the new and the old scoring. After that and a rehearsal, the sealed half
may be opened once.

Your reason: the new scoring is better, but it was changed after seeing the open half, and the sealed half has new spots but
the same networks. A skeptic could say the rule was picked to fit them. New networks remove that doubt.

## 11. Stage 5: where do we switch the signal off?

The plan says: in the last layer. While writing it I noticed that this can hardly change the bluffs, whatever we find.
The main test compares hands at moments when the network is equally sure whether to bet, and the output reads the last
layer in a straight line. So a signal found there has nothing to say about "bet or check".

- **a) Keep the plan and add a side report one layer earlier.** There, a signal can still be used on the way to the output. The
  verdict stays where the plan put it.
- **b) Only the plan.** Simpler, but "not shown to be used" would mean very little.
- **c) Move the verdict to the earlier layer.** More telling, but it changes a rule after the fact.

**My pick: a.**

**Your answer (26 December 2026):** a, as picked.

## 12. Stage 6: what does an alarm cost, and how long may the networks practise hiding?

- **a) 0.1, 0.3 and 1 chips, for 300 + 100 rounds,** as long as their first training. In the practice game the cheapest price
  left the play almost untouched, and the dearest made it five times worse. This takes about 7 hours.
- **b) The same prices for 100 + 50 rounds.** About 3 hours. But in the practice game, networks with less time had erased less.
- **c) Higher prices.** They would mostly show how a network breaks down.

**My pick: a.** I chose it on the practice game, before any network of the study was trained this way.

**Your answer (26 December 2026):** a, as picked.

## 13. Stage 7: whom does the visitor play, and what does the lie meter show?

- **a) A self-taught network and two meters side by side,** in Leduc with 5 ranks. One meter reads only the weak hand, the other
  adds up "weak hand" and "about to bet". After each hand the cards are shown, so the visitor sees when a meter was wrong. That
  is the main lesson of the project: a lie detector can look good and still read the wrong thing.
- **b) The same with one meter,** the best one. Simpler, but the lesson gets lost.
- **c) Like a, plus a switch to a network that has learned to hide.** It shows hide and seek as well, but it is more to explain
  and to build.

**My pick: a.**

**Your answer (26 December 2026):** c. The second meter is detector 2 ("better"), the one the networks learned to dodge,
and a button brings in a freshly trained meter.

## 14. Who writes the introduction of the paper?

The brief left it to you, so the paper had only bullet points there until STOP 3.

- **a.** You write it.
- **b.** The second instance of Claude drafts it, and you approve it.

**My pick:** none. You decided this yourself.

**Your answer (27 December 2026):** b. The paper and README.md say so.
