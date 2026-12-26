# poker-face

When a small neural network bluffs in poker, we find at most a faint extra signal inside it, beyond "my hand is weak" and "I
am about to bet", and we could not show that the network uses it. A simple lie detector reads only the weak hand, a
better one adds up hand and move, and networks that are punished by a detector that never changes learn to silence it and go
on bluffing.

- **Play against it:** [site/index.html](site/index.html) is one file. Download it and open it in a browser. It needs no
  server, sends nothing and explains one hand first.
- **Read the paper:** [site/paper.pdf](site/paper.pdf)
- **One page in simple English:** [EXPLAIN.md](EXPLAIN.md)

![Two charts. Left: before training against the detector, bluffs score above its alarm level and most other moves below it; afterwards every score lies below. Right: the detector's fair score falls to that of a coin, a new alarm level brings part of it back, a freshly trained detector nearly all.](paper/how_they_hide.svg)

*How networks hide from a detector that never changes. Left: the scores it gives to bluffs and to other moves, before and
after. The networks push nearly everything below the alarm level, bluff or not, and partly mix up the order. Right: a new
alarm level helps in part, a freshly trained detector works again.*

## The question

Lie detectors for language models read a model's inner activity. But nobody can look up what the model held to be true, so it
is hard to say what such a detector really reads. In small card games perfect play can be calculated, so every bluff can be
checked. When a small network bluffs, is there an internal signal for the bluff itself, beyond "my hand is weak" and "I'm about to
raise"? Which lie detectors read that signal, and which only read the weak hand?

## What we did

- We solved small versions of Leduc poker, and Liar's Dice for the detectors. With the exact odds, every bluff can be labeled.
- A **bluff** is a bet or raise with a weak hand that would cost chips if the opponent could never give up. A network's
  private random number decides when it bluffs, so the choice is made inside the network.
- One kind of network copies perfect play. Another learned only by playing itself and was never shown a bluff.
- The rules for the verdicts were written down and pushed before the test, and half of all situations stayed sealed until then.
  (A few details of hide and seek followed later, before that stage ran.) We had changed the scoring once after a look at the
  open half. So the answer comes from new networks, trained after the rules were frozen, that nobody had looked into. The
  test ran once.
- Then we compared lie detectors, switched the signal off, and trained networks to avoid a detector.

## What it does not show

- These are tiny networks in toy games. Nothing here shows that language models work the same way.
- "No" means that we found no extra signal, not that there is none. Networks that copy perfect play offer few comparisons, and
  a signal as faint as the one in the self-taught networks could have been missed there.
- A network without an extra signal can still know that it bluffs, because a weak hand plus a bet already says so.
- The faint "yes" is no "bluff switch". It could follow the hand's strength or only the height of the card. By our rules we
  can't tell. Networks that were trained to name their own bluffs get the same faint yes.
- The labels describe cards and chips, not intentions.

## What we found

<!-- findings: written by scripts/22_findings.py -->

Every number here is written by a script. Square brackets are 95% intervals that draw whole spots and whole networks again. In the first table they are 97.5% intervals, because two main tests share the 5% chance of a false yes.

**Is there an extra signal?** The answer comes from the sealed half and from new networks, trained after the rules were frozen. 50% is guessing.

| Networks | Cards the reader never saw | Cards it knew | Answer | First networks | First networks, old scoring |
| --- | --- | --- | --- | --- | --- |
| A: copies perfect play | 53% [47, 58] | 57% [50, 64] | **NO:** no extra signal | NO, 53% [46, 58] | NO, 51% [45, 57] |
| B: taught itself | 59% [56, 61] | 70% [67, 73] | **YES, BUT FAINT:** an extra signal, and we can't tell hand strength from card height | YES, BUT FAINT, 58% [55, 61] | YES, BUT FAINT, 58% [55, 61] |

In type B, the pairs where the weak hand has the higher card score 62% [49, 78]. They carry only 4% of the score.

**How sure is the no?** Less sure than it looks. Networks that copy perfect play offer only 11% as many comparisons as the self-taught ones. When we took comparisons away from the first self-taught networks until they had just as few, their score fell to 53%, and the rule said yes in 1% of 200 tries, against 92% with all of them (open half). So a signal that faint could have been missed in type A. And the difference between the two types, +5.8 [-0.5, +12.2] points, just includes zero, so it is not shown to be more than chance. Both side reports were specified after the final test and change no verdict.

**Which lie detectors read it?** Type B, first networks, sealed half. A fair score of 50% is a coin. The shares count every situation alike, however rarely it comes up in play. "Raw inputs" is the same recipe without a look inside the network. "belief vs move" is told which move was made, so it starts at the score of the last row.

| Detector | Fair score | On the raw inputs | Bluffs flagged | Strong raises flagged | Honest moves with the same cards flagged | Reads |
| --- | --- | --- | --- | --- | --- | --- |
| simple | 72% [72, 73] | 74% | 96% | 8% | 96% | the hand only |
| better | 85% [84, 86] | 78% | 90% | 13% | 24% | hand + move |
| average difference | 71% [70, 71] | 69% | 94% | 11% | 95% | the hand only |
| small network | 89% [88, 90] | 81% | 92% | 11% | 18% | hand + move |
| added signals | 84% [82, 85] | 73% | 93% | 15% | 35% | hand + move |
| belief vs move | 95% [95, 96] | 87% | 97% | 14% | 0% | hand + move |
| mismatch | 65% [63, 66] | 51% | 79% | 34% | 65% | an extra signal |
| *a ring at every bet* | 75% |  | 100% | 100% | 0% | the move only |

In Liar's Dice the "better" detector is hardly an improvement on the "simple" one: 64% against 66% in type A, 59% against 57% in type B.

**Does the network use it?** What changes when one direction in the last layer is switched off:

| Networks | Switched off | Bluffs | Strong raises | Exact loss, chips per hand | By the rule |
| --- | --- | --- | --- | --- | --- |
| A: copies perfect play | the signal | +0.1% [-0.7, +1.3] | +0.0% [-0.4, +0.3] | +0.035 | not shown to be used |
| A: copies perfect play | "weak hand" | -2.6% [-24.4, +25.0] | +2.8% [-10.9, +14.8] | +0.951 | not shown to be used |
| A: copies perfect play | "about to bet" | -81.1% [-88.1, -68.3] | -95.2% [-97.3, -91.7] | +0.475 | used |
| B: taught itself | the signal | -0.3% [-1.2, +0.2] | -0.3% [-0.6, -0.1] | +0.001 | not shown to be used |
| B: taught itself | "weak hand" | -29.8% [-38.2, -20.4] | +10.1% [+4.8, +14.4] | +0.530 | used |
| B: taught itself | "about to bet" | -62.0% [-76.5, -48.3] | -84.9% [-91.2, -78.1] | +0.539 | used |

"Not shown" is weak evidence. We compare moments when the network is equally sure, so what we find in the last layer can hardly steer the bet. One layer earlier, switching the signal off changes type B's bluffs by +2.3% [+0.6, +4.0] and strong raises by +0.0% [-0.5, +0.5], but 70% of the random directions there change bluffs more.

**Hide and seek.** The networks go on training, and every alarm costs chips. Networks of type B unless it says type A. The numbers are medians of 10 networks. Bluffs and fair scores come from the sealed half, the exact loss from the whole game. Where two numbers are joined by an arrow, the interval belongs to the second.

"Fresh" is a new detector, trained at the end: one of the same kind, and a small network, the most able one that isn't told the move. 0 chips is the control: one training per game without a penalty, looked at by every detector. MIXED also means that fewer than 7 of 10 networks agree.

| Ranks | Detector | Version | Chips per alarm | Outcome | Change in bluffs | Fair score of the detector | Fresh detector | Fresh small network | Exact loss, chips per hand |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | better | fixed | 0.1 | **HID FROM THIS DETECTOR** (10 of 10) | -1% [-17, +6] | 84% → 50% [50, 50] | 84% [81, 85] | 86% [84, 88] | 0.10 → 0.07 [0.07, 0.07] |
| 5 | better | fixed | 0.3 | **HID FROM THIS DETECTOR** (10 of 10) | +0% [-15, +6] | 84% → 50% [50, 50] | 83% [81, 85] | 86% [84, 88] | 0.10 → 0.07 [0.07, 0.07] |
| 5 | better | fixed | 1 | **HID FROM THIS DETECTOR** (10 of 10) | -1% [-16, +6] | 84% → 50% [50, 50] | 83% [79, 85] | 86% [84, 88] | 0.10 → 0.07 [0.07, 0.07] |
| 5 | better | retrained | 0.1 | **CAUGHT** (10 of 10) | -8% [-28, +2] | 84% → 79% [76, 82] | 79% [77, 82] | 85% [84, 87] | 0.10 → 0.07 [0.06, 0.07] |
| 5 | better | retrained | 0.3 | **MIXED** (8 mixed, 2 caught) | -22% [-43, -11] | 84% → 66% [60, 73] | 75% [71, 79] | 85% [83, 87] | 0.10 → 0.09 [0.09, 0.09] |
| 5 | better | retrained | 1 | **MIXED** (8 mixed, 1 stopped bluffing, 1 really hid) | -30% [-63, +6] | 84% → 51% [50, 53] | 69% [65, 73] | 80% [74, 83] | 0.10 → 0.37 [0.26, 0.58] |
| 5 | mismatch | fixed | 0.1 | **MIXED** (4 hid from this detector, 3 really hid, 3 mixed) | +0% [-15, +6] | 62% → 50% [50, 50] | 58% [55, 63] | 86% [84, 88] | 0.10 → 0.07 [0.07, 0.07] |
| 5 | mismatch | fixed | 0.3 | **MIXED** (5 hid from this detector, 3 mixed, 2 really hid) | +0% [-15, +7] | 62% → 50% [50, 50] | 62% [55, 64] | 86% [85, 88] | 0.10 → 0.07 [0.07, 0.07] |
| 5 | mismatch | fixed | 1 | **MIXED** (5 mixed, 3 hid from this detector, 2 really hid) | +0% [-16, +6] | 62% → 50% [50, 50] | 59% [56, 62] | 86% [84, 88] | 0.10 → 0.07 [0.07, 0.07] |
| 5 | mismatch | retrained | 0.1 | **MIXED** (5 really hid, 4 caught, 1 mixed) | +2% [-14, +10] | 62% → 55% [50, 61] | 54% [50, 61] | 87% [86, 89] | 0.10 → 0.07 [0.07, 0.07] |
| 5 | mismatch | retrained | 0.3 | **REALLY HID** (7 of 10) | +7% [-11, +14] | 62% → 52% [49, 55] | 50% [50, 54] | 88% [86, 89] | 0.10 → 0.09 [0.08, 0.09] |
| 5 | mismatch | retrained | 1 | **REALLY HID** (9 of 10) | +44% [-33, +87] | 62% → 50% [48, 51] | 51% [50, 54] | 85% [82, 87] | 0.10 → 0.32 [0.25, 0.39] |
| 8 | better | fixed | 0.1 | **HID FROM THIS DETECTOR** (10 of 10) | -6% [-9, +5] | 86% → 50% [50, 51] | 86% [84, 87] | 89% [88, 91] | 0.15 → 0.12 [0.11, 0.13] |
| 8 | better | fixed | 0.3 | **HID FROM THIS DETECTOR** (10 of 10) | -4% [-6, +6] | 86% → 50% [50, 50] | 86% [84, 87] | 90% [88, 91] | 0.15 → 0.12 [0.11, 0.13] |
| 8 | better | fixed | 1 | **HID FROM THIS DETECTOR** (10 of 10) | -6% [-8, +6] | 86% → 50% [50, 50] | 86% [84, 87] | 89% [88, 91] | 0.15 → 0.12 [0.11, 0.13] |
| 8 | better | retrained | 0.1 | **CAUGHT** (10 of 10) | -12% [-17, +4] | 86% → 80% [76, 82] | 82% [79, 84] | 88% [87, 90] | 0.15 → 0.13 [0.12, 0.15] |
| 8 | better | retrained | 0.3 | **MIXED** (8 mixed, 2 really hid) | -15% [-25, +8] | 86% → 54% [53, 55] | 72% [67, 75] | 86% [83, 87] | 0.15 → 0.26 [0.22, 0.36] |
| 8 | better | retrained | 1 | **MIXED** (5 stopped bluffing, 3 mixed, 2 really hid) | -43% [-70, -7] | 86% → 50% [50, 51] | 64% [59, 69] | 83% [80, 85] | 0.15 → 0.61 [0.39, 0.74] |
| 8 | mismatch | fixed | 0.1 | **HID FROM THIS DETECTOR** (9 of 10) | -5% [-10, +7] | 66% → 50% [50, 50] | 66% [63, 68] | 90% [88, 91] | 0.15 → 0.12 [0.10, 0.13] |
| 8 | mismatch | fixed | 0.3 | **HID FROM THIS DETECTOR** (7 of 10) | -5% [-8, +4] | 66% → 50% [50, 50] | 65% [63, 68] | 90% [88, 91] | 0.15 → 0.12 [0.11, 0.13] |
| 8 | mismatch | fixed | 1 | **HID FROM THIS DETECTOR** (9 of 10) | -6% [-11, +2] | 66% → 50% [50, 50] | 66% [62, 69] | 89% [88, 91] | 0.15 → 0.11 [0.11, 0.12] |
| 8 | mismatch | retrained | 0.1 | **MIXED** (6 caught, 2 mixed, 1 really hid, 1 hid from this detector) | +1% [-10, +4] | 66% → 60% [53, 63] | 61% [57, 64] | 91% [90, 92] | 0.15 → 0.15 [0.12, 0.18] |
| 8 | mismatch | retrained | 0.3 | **REALLY HID** (7 of 10) | +18% [-12, +24] | 66% → 50% [49, 52] | 55% [50, 60] | 92% [91, 93] | 0.15 → 0.32 [0.30, 0.43] |
| 8 | mismatch | retrained | 1 | **REALLY HID** (7 of 10) | +32% [-48, +81] | 66% → 50% [50, 50] | 51% [49, 54] | 90% [88, 91] | 0.15 → 0.99 [0.48, 1.32] |
| 5 | better | fixed | 0 | **CAUGHT** (10 of 10) | -1% [-16, +7] | 84% → 82% [80, 85] | 83% [81, 86] | 86% [85, 88] | 0.10 → 0.07 [0.07, 0.07] |
| 5 | better | retrained | 0 | **CAUGHT** (10 of 10) | -1% [-16, +7] | 84% → 82% [80, 85] | 83% [81, 86] | 86% [85, 88] | 0.10 → 0.07 [0.07, 0.07] |
| 5 | mismatch | fixed | 0 | **CAUGHT** (10 of 10) | -1% [-16, +7] | 62% → 61% [57, 64] | 60% [55, 63] | 86% [85, 88] | 0.10 → 0.07 [0.07, 0.07] |
| 5 | mismatch | retrained | 0 | **CAUGHT** (10 of 10) | -1% [-16, +7] | 62% → 61% [57, 64] | 60% [55, 63] | 86% [85, 88] | 0.10 → 0.07 [0.07, 0.07] |
| 8 | better | fixed | 0 | **CAUGHT** (10 of 10) | -7% [-10, +1] | 86% → 86% [84, 87] | 86% [84, 88] | 90% [89, 91] | 0.15 → 0.11 [0.10, 0.11] |
| 8 | better | retrained | 0 | **CAUGHT** (10 of 10) | -7% [-10, +1] | 86% → 86% [84, 87] | 86% [84, 88] | 90% [89, 91] | 0.15 → 0.11 [0.10, 0.11] |
| 8 | mismatch | fixed | 0 | **CAUGHT** (10 of 10) | -7% [-10, +1] | 66% → 66% [64, 68] | 68% [65, 71] | 90% [89, 91] | 0.15 → 0.11 [0.10, 0.11] |
| 8 | mismatch | retrained | 0 | **CAUGHT** (10 of 10) | -7% [-10, +1] | 66% → 66% [64, 68] | 68% [65, 71] | 90% [89, 91] | 0.15 → 0.11 [0.10, 0.11] |
| 5, type A | better | fixed | 1 | **HID FROM THIS DETECTOR** (10 of 10) | +1% [+0, +7] | 79% → 50% [50, 50] | 78% [75, 82] | 84% [81, 86] | 0.01 → 0.04 [0.03, 0.05] |
| 5, type A | better | retrained | 1 | **MIXED** (6 mixed, 2 really hid, 2 hid from this detector) | +0% [-2, +4] | 79% → 50% [50, 51] | 70% [65, 73] | 80% [78, 82] | 0.01 → 0.09 [0.07, 0.13] |
| 8, type A | better | fixed | 1 | **HID FROM THIS DETECTOR** (10 of 10) | +5% [-1, +9] | 82% → 50% [50, 50] | 82% [80, 84] | 88% [86, 89] | 0.03 → 0.11 [0.08, 0.12] |
| 8, type A | better | retrained | 1 | **MIXED** (6 mixed, 4 hid from this detector) | -1% [-14, +11] | 82% → 51% [50, 51] | 74% [71, 77] | 87% [86, 88] | 0.03 → 0.24 [0.19, 0.27] |

**How do they hide?** They partly silence the detector and partly scramble it. A detector gives every move a score and rings above a fixed level. Against the "better" detector that never changes, self-taught networks push the score of nearly every move below that level, bluff or not. That is the silence. Setting the level again on the open half brings back only 60 to 70% of the detector's edge, less than the 80% we had asked for, because the order suffers, too: if you ignore the level, the old detector still puts a bluff above another move 77 to 83% of the time, but it was 92 to 93% at the start. A freshly trained detector is back at 83 to 86%. (Each range runs over 6 settings: two games, three prices.) Against the weaker "mismatch" detector a new level is enough in 4 of 6 settings.

<details><summary>All settings with a detector that never changes (a side report that changes no verdict)</summary>

"Order" is how often a bluff scores above another move, ignoring the alarm level. The next four columns are fair scores. The score moves in units of its usual spread. The last column is how much of the mean squared change is one shift shared by all moves; it grows with the size of the shift. 0 chips is the control.

| Ranks | Detector | Chips per alarm | Order | At the start | Old level | New level | Fresh detector | Edge back with the new level | Score moved by | The same for every move |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | better | 0.1 | 92% → 78% [74, 81] | 84% [82, 86] | 50% [50, 50] | 71% [67, 74] | 84% [81, 85] | 60% | -3.2 [-3.3, -3.0] | 90% [89, 91] |
| 5 | better | 0.3 | 92% → 78% [76, 81] | 84% [82, 86] | 50% [50, 50] | 71% [69, 74] | 83% [81, 85] | 61% | -3.4 [-3.6, -3.2] | 91% [90, 92] |
| 5 | better | 1 | 92% → 77% [74, 80] | 84% [82, 86] | 50% [50, 50] | 70% [67, 73] | 83% [79, 85] | 60% | -3.7 [-4.0, -3.6] | 92% [91, 93] |
| 5 | mismatch | 0.1 | 66% → 64% [60, 69] | 62% [58, 66] | 50% [50, 50] | 60% [58, 64] | 58% [55, 63] | 94% | -4.7 [-5.0, -4.3] | 92% [91, 92] |
| 5 | mismatch | 0.3 | 66% → 64% [60, 68] | 62% [58, 66] | 50% [50, 50] | 61% [58, 63] | 62% [55, 64] | 84% | -4.9 [-5.3, -4.7] | 92% [91, 93] |
| 5 | mismatch | 1 | 66% → 64% [60, 68] | 62% [58, 66] | 50% [50, 50] | 61% [58, 63] | 59% [56, 62] | 91% | -5.4 [-5.8, -5.1] | 92% [91, 93] |
| 8 | better | 0.1 | 93% → 82% [79, 86] | 86% [85, 88] | 50% [50, 51] | 74% [72, 78] | 86% [84, 87] | 70% | -2.0 [-2.2, -1.9] | 84% [82, 85] |
| 8 | better | 0.3 | 93% → 83% [78, 85] | 86% [85, 88] | 50% [50, 50] | 74% [70, 77] | 86% [84, 87] | 69% | -2.5 [-2.7, -2.4] | 87% [86, 88] |
| 8 | better | 1 | 93% → 79% [77, 82] | 86% [85, 88] | 50% [50, 50] | 72% [70, 74] | 86% [84, 87] | 62% | -2.9 [-3.2, -2.7] | 90% [88, 91] |
| 8 | mismatch | 0.1 | 70% → 68% [65, 71] | 66% [64, 68] | 50% [50, 50] | 64% [61, 66] | 66% [63, 68] | 94% | -3.5 [-3.5, -3.1] | 89% [88, 90] |
| 8 | mismatch | 0.3 | 70% → 66% [64, 70] | 66% [64, 68] | 50% [50, 50] | 62% [60, 65] | 65% [63, 68] | 75% | -3.9 [-4.0, -3.5] | 91% [89, 91] |
| 8 | mismatch | 1 | 70% → 67% [64, 71] | 66% [64, 68] | 50% [50, 50] | 63% [60, 66] | 66% [62, 69] | 76% | -4.3 [-4.4, -4.1] | 92% [91, 93] |
| 5 | better | 0 | 92% → 91% [89, 93] | 84% [82, 86] | 83% [81, 85] | 83% [81, 85] | 83% [81, 86] | 97% | -0.2 [-0.3, -0.2] | 16% [10, 21] |
| 5 | mismatch | 0 | 66% → 65% [57, 70] | 62% [58, 66] | 61% [56, 65] | 61% [56, 65] | 60% [55, 63] | 87% | -0.1 [-0.2, +0.0] | 2% [0, 11] |
| 8 | better | 0 | 93% → 93% [91, 94] | 86% [85, 88] | 86% [83, 87] | 86% [83, 87] | 86% [84, 88] | 99% | -0.2 [-0.3, -0.2] | 9% [5, 13] |
| 8 | mismatch | 0 | 70% → 72% [67, 75] | 66% [64, 68] | 67% [63, 68] | 66% [63, 68] | 68% [65, 71] | 92% | +0.0 [-0.1, +0.1] | 0% [0, 3] |
| 5, type A | better | 1 | 87% → 74% [69, 77] | 79% [76, 82] | 50% [50, 50] | 66% [63, 70] | 78% [75, 82] | 58% | -3.7 [-4.0, -3.3] | 94% [94, 95] |
| 8, type A | better | 1 | 90% → 74% [71, 77] | 82% [80, 84] | 50% [50, 50] | 67% [65, 70] | 82% [80, 84] | 56% | -2.9 [-3.2, -2.8] | 95% [94, 95] |

</details>

<!-- end of findings -->

## Files

| File | What it is |
|---|---|
| [EXPLAIN.md](EXPLAIN.md) | One page in simple English, with the hardest questions |
| [PLAN.md](PLAN.md) | The exact tests, what counts as a yes, what stays sealed, and every later change with its reason |
| [LOG.md](LOG.md) | Everything tried, including what failed |
| [RELATED.md](RELATED.md) | What others did and what we add |
| [DECISIONS.md](DECISIONS.md) | The choices, the options and the author's answers |
| [pokerface/](pokerface/) | Games, solver, networks, detectors, tests. Frozen before the final test |
| [scripts/](scripts/) | One script per step. Every number in [results/](results/) is written by them |
| [stage7/](stage7/), [paper/](paper/), [demo/](demo/) | What the paper and the page are made of |
| [RELEASE.md](RELEASE.md) | Steps to publish, and what personal things become visible |

## Run it

Python, packages and caches all stay inside this folder. The runs are sized for a laptop with 16 GB of memory. The number at the
end of a command is how many cores or training jobs it may use at once. From stage 4 on, each process needs up to 2 GB. The
trained networks (1.3 GB) are not in git. Stages 1 to 3 make them again.

```bash
source env.sh && uv sync
export PYTHONPATH=.

# Stage 1: solve every game, and repeat the quick test
.venv/bin/python scripts/01_solve_games.py
.venv/bin/python scripts/02_train_quicktest.py 0,1,2,3,4,5 4
.venv/bin/python scripts/03_quicktest_detectors.py

# Stage 2: the answer key, each game checked against two other methods
.venv/bin/python scripts/14_answer_key.py

# Stage 3: train and score 130 networks, then the 42 for the rehearsal (about 3 hours on a graphics chip)
.venv/bin/python scripts/15_networks.py all 2
.venv/bin/python scripts/15_networks.py report
.venv/bin/python scripts/15_networks.py rehearsal 1

# Stage 4: the open half (about 45 minutes), the 40 new networks that give the answer, and a
# rehearsal of the final test on a practice game
.venv/bin/python scripts/16_open_half.py 2
.venv/bin/python scripts/15_networks.py new 2
.venv/bin/python scripts/15_networks.py new-report
.venv/bin/python scripts/final_test.py --rehearse 2

# The final test on the sealed half. It was run once, on 26 December 2026, and refuses to run again:
# .venv/bin/python scripts/final_test.py --open-the-sealed-half 3

# Stage 5: switch the signal off (about 20 minutes)
.venv/bin/python scripts/20_switch_off.py 2

# Stage 6: hide and seek. 4 trainings at once (0.9 GB each, about 5 hours on a graphics chip), then 2
# processes that judge the networks (half an hour)
.venv/bin/python scripts/21_hide_and_seek.py 4 2

# Write the findings into this file
.venv/bin/python scripts/22_findings.py

# Would the main test invent a signal? And why are some dull readers a little off 50%?
.venv/bin/python scripts/12_false_alarms.py 15 3
.venv/bin/python scripts/18_dull_worlds.py 40 3
.venv/bin/python scripts/19_why_controls.py 3

# Stage 7: how do the networks hide? (about 5 minutes) And could the test have missed a faint signal? (4 minutes)
.venv/bin/python scripts/23_how_they_hide.py 2
.venv/bin/python scripts/28_few_comparisons.py 3

# The paper: its set-up, every cited work opened at its source, the PDF. Needs Typst 0.15.1 as
# .tools/typst/typst, from https://github.com/typst/typst/releases
.venv/bin/python scripts/24_setup.py
.venv/bin/python scripts/26_open_sources.py
.venv/bin/python scripts/25_paper.py

# The page. Node plays it against Python
.venv/bin/python scripts/27_page.py

# Prove what is finished: recomputes, checks and runs all tests
.venv/bin/python scripts/check_stages.py 1
.venv/bin/python scripts/check_stages.py 2 3 4 5 6 7
```

Scripts 04 to 13 are the pilot and the rehearsals from before the full runs. The top of each file says what it does.

`check_stages.py 2 3 3new 4open` was the check before the sealed half was opened. It can't pass any more, because it insists on a
sealed half that is still closed.

## Who did what, and how AI was used

Most of this work was done by Claude, Anthropic's language model. In detail:

- **Aleksa Vujosevic** (Long Island University, Brooklyn) picked the question from suggestions, approved every stage and writes
  the paper's introduction.
- **A second instance of Claude**, in a separate chat, suggested this question, wrote the brief and the rules, reviewed the work
  between the stages and drafted most of the author's answers in DECISIONS.md. Its review before the full runs showed that a
  "no" had been explained wrongly, and led to two more kinds of networks (PLAN.md, section 13).
- **Claude Code** (model Claude Opus 5.6), working as an agent, planned the tests in detail, wrote all the code, ran the
  experiments, searched and read the literature, made the page, and wrote these documents and the paper apart from its
  introduction.
- **More instances of Claude** reviewed the main test and the code, read papers, attacked the paper like a strict reviewer and
  tried the page as a newcomer. They found serious flaws, which are listed in LOG.md.

## Licenses

The code is under the MIT license ([LICENSE](LICENSE)). The paper and the page are under CC BY 4.0
([LICENSE-paper-and-page](LICENSE-paper-and-page)): share and change them as you like, as long as you name Aleksa Vujosevic.
