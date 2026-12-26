# Related work

**Has someone already answered our question? No, as far as I could find.** Nobody I found asks whether a network that plays a
*solved* game with hidden cards carries a signal for its bluffs that goes beyond "my hand is weak" and "I'm about to raise".

**But each half of our story has neighbours.**

- *Detectors can read the wrong thing.* At least five papers since June 2026 show this for language models.
- *A solved game as answer key.* One paper from December 2026 does this for Chinese checkers, where nothing is hidden.
- *Hiding from a detector.* Many papers since 2024. One of them already shows our main way of hiding in language models.

Last searched: 26 December 2026. "Full" means the whole text was read, by me or by a helper whose key claims I checked against the text.
`paper/opened.json` lists every work, the day it was opened, and what we say about it.

## The papers you listed

| Paper | What they did | What we add |
|---|---|---|
| **Liars' Bench**, [2511.16035](https://arxiv.org/abs/2511.16035) (passages) | 72,863 lies and honest answers from four open language models. A standard activation probe was close to chance on average (balanced accuracy 0.54). | They must infer what a model believes. We know the cards, the perfect move and the value of every bluff. |
| **What do collusion probes read?**, [2611.10620](https://arxiv.org/abs/2611.10620) (full) | Probes for secret collusion mostly noticed that an agent had been *told* to collude. Without the instruction, telling colluders from refusers fell from 1.00 to 0.61. Erasing the probe's direction made collusion rarer (0.26 instead of 0.41). | Their "same prompt, different choice" is our "same cards, different private number". Their erasing changed behavior, ours didn't. |
| **The truth was never gone**, [2609.10739](https://arxiv.org/abs/2609.10739) (full) | If two labels always agree in the training data, a probe can't tell which one it learned. A probe trained only where the model should be honest scored 0.006 on deceptive cases; trained on both it scored 1.000. | The same trap exists for bluffs: "bluff" and "weak hand" agree unless honest weak hands are included. |
| **The point of no return** (Bluff), [2605.17113](https://arxiv.org/abs/2605.17113) (full) | Finds the sentence where a language model commits to deceiving, in the card game Bluff and four other settings, and predicts it from activations. Patching a few attention heads makes that sentence less likely. | They ask *when* a model commits. We ask *what* the signal is, in a game where hand strength and the value of a bluff are known. |
| **The Obfuscation Atlas**, [2602.15515](https://arxiv.org/abs/2602.15515) (full) | Trained coding models with a frozen lie detector in the reward. Four outcomes: honest, openly deceptive, hiding in the text, hiding in the activations. Only gradients through the probe pushed them into the last one. | We reuse the idea of outcomes. Our gradients do pass through the probe. In poker, giving up bluffing has an exact price in chips. |
| **Emergent world beliefs** (poker), [2512.23722](https://arxiv.org/abs/2512.23722) (full) | A GPT-2-sized model trained on two million simulated hold'em hands. Its activations reveal the hand type (about 98% with a small network) and roughly how strong the hand is (correlation 0.59). | They never look for bluffs, and their players follow made-up rules, not perfect play. |
| **Bluffing by DQN and CFR in Leduc**, [2509.04125](https://arxiv.org/abs/2509.04125) (full) | Two kinds of poker bot both bluff in a 52-card Leduc, with similar success. Bluffs were counted with a cut-off and with an approximate rule. | They study behavior only, and say their training was too short for perfect play. We solve the game and look inside. |
| **poker-cfr**, [GitHub](https://github.com/rkparikh77/poker-cfr) (README) | Solves Leduc with six methods, checks against OpenSpiel, and has a browser game that marks the hands where the bot bluffed. | A bluffing bot in the browser is not new. A lie meter that reads the network's activations, live, is the new part of our demo. |

## Detectors that read something else

| Paper | Why it matters to us |
|---|---|
| **Token or Truth?**, [2612.09097](https://arxiv.org/abs/2612.09097) (full) | **Closest on method.** Crosses "did it win" with "does it say yes". Probes trained on losses follow the word "yes" and fail on wins. Training on both repairs it. That is what happens to our simple detector. |
| **What do linear deception probes actually detect?**, [2612.36358](https://arxiv.org/abs/2612.36358) (full) | A standard deception probe moves about 14 times more with the instruction than with a false answer. |
| **Internal-state probes read the situation, not the action**, [2606.30449](https://arxiv.org/abs/2606.30449) (passages) | Probes read the topic of the prompt almost perfectly and the coming action hardly better than guessing the majority. |
| **"Did you lie?"**, [2606.12618](https://arxiv.org/abs/2606.12618) (abstract) | Says that testing lie detectors needs models whose beliefs are verified, and that existing ones often fail this. Our networks have no such problem, but they are tiny. |
| **Deceptive outputs vs mechanisms**, [2609.04166](https://arxiv.org/abs/2609.04166) (full) | Deceptive-looking output does not prove a deceptive mechanism. The dice may pick a lie, not the model. Our networks see the random number as an input and choose the move themselves. |

## Games as a test bed

| Paper | Why it matters to us |
|---|---|
| **TiaoQi**, [2612.35534](https://arxiv.org/abs/2612.35534), 20 December 2026 (full) | Checks features and linear probes against the exact solution of a small Chinese checkers. So an exact answer key is no longer ours alone. Nothing is hidden there, so there is no bluffing. |
| **Poker range probes**, [2607.19369](https://arxiv.org/abs/2607.19369) (full) | **Closest on poker.** Probes a small poker transformer for the *opponent's* cards while controlling for the move. Most of the signal came from the visible betting. It also tried removing the probe's subspace, with a negative result. |

## Hiding from detectors

| Paper | Why it matters to us |
|---|---|
| **Alignment via training against probes**, [2609.38645](https://arxiv.org/abs/2609.38645) (full) | **Closest on how networks hide.** Shows in figures that a frozen probe is evaded because the scores of both classes shift across its boundary. Probes that are updated during training improve the behavior instead. |
| **Probe-based fine-tuning**, [2510.21531](https://arxiv.org/abs/2510.21531) (full) | Suggested the same shift a year earlier, without a number. |
| **RL-Obfuscation**, [2506.14261](https://arxiv.org/abs/2506.14261) (full) | Language models learn to evade frozen probes that average over tokens, from a reward alone, without gradients through the probe. Probes with attention hold. The Obfuscation Atlas above saw no such hiding from a reward alone, so that point is open. |
| **Neural Chameleons**, [2512.11949](https://arxiv.org/abs/2512.11949) (full) | Models learn to silence whichever probe a trigger names, even ones trained later. Here one shift for everything is no way out, because other alarms must stay on. |
| **Evading monitors from feedback alone**, [2609.36490](https://arxiv.org/abs/2609.36490) (full) | A monitor trained again on normal activations is still evaded. One trained on labelled evasions works. Ours works because the solved game gives us the labels. |
| **How robust are activation probes?**, [2612.33942](https://arxiv.org/abs/2612.33942), **obfuscated activations**, [2412.09565](https://arxiv.org/abs/2412.09565) (both full), and a [toy model](https://www.lesswrong.com/posts/a5hkSyi9JDjkMdNBa/toy-model-of-activation-obfuscation) (full) | Evasion can also succeed against probes that learn again. |
| **Frozen thresholds under updates**, [2611.19216](https://arxiv.org/abs/2611.19216), **stale monitors**, [2606.15980](https://arxiv.org/abs/2606.15980), **moved monitors**, [2612.11554](https://arxiv.org/abs/2612.11554) (all full) | Ordinary updates also break a frozen threshold while the ranking mostly holds. So a silent detector does not prove hiding, and a control without a penalty is needed. We have one. |
| **Cosine similarity is not evidence**, [2609.30275](https://arxiv.org/abs/2609.30275) (full) | In simulated scores, a new threshold repairs a shift but not a weakened signal. |

## What we add

1. **The question.** A signal beyond the weak hand and the bet, tested so that adding up the two can't pass.
2. **An exact answer key in a game with hidden cards.** Hand strength, perfect odds, and what each bluff is worth.
3. **The network makes the choice itself.** Same cards, same betting; only a private number differs, and we control it.
4. **Networks never shown a bluff** (type B), next to networks that copy perfect play (type A).
5. **A price in chips** for removing the signal, for stopping bluffing, and for hiding.
6. **Both parts of the hiding**: how much a new alarm level brings back (60 to 70% of the edge), and how much of the order is lost.
   The shift that silences a frozen probe was known.

## Methods we borrow

CFR+ ([1407.5042](https://arxiv.org/abs/1407.5042)); magnetic mirror descent for self-play
([2206.05825](https://arxiv.org/abs/2206.05825)); entropy balancing, which weighs comparisons until dull facts are equal on
average ([Hainmueller 2012](https://doi.org/10.1093/pan/mpr025)); removing a direction round after round
([2004.07667](https://arxiv.org/abs/2004.07667), [2006.00995](https://arxiv.org/abs/2006.00995)), with the warning that a small
effect does not prove the information is unused ([2606.00926](https://arxiv.org/abs/2606.00926)). Testing the probe on cards it
never learned from is how neuroscience tests for abstract codes ([Bernardi et al.
2020](https://doi.org/10.1016/j.cell.2020.09.031)).

## How I searched

Firecrawl's paper index (arXiv, PubMed), web search and GitHub, on 25 and again on 26 December 2026. First: bluffing representations in
poker networks; probes for bluffing in game-playing agents; deception under identical prompts; interpretability of Leduc, Kuhn and
Liar's Dice networks; bluffing language models; bluff neurons and removal tests; papers citing the closest ones. Then also: evading
probes; probes after training against them; frozen thresholds and recalibration; removal tests; solved games as ground truth. 25 texts
were read in full, 24 of them by four helpers. They caught two mistakes in the first version of this file: the poker range paper does have a
removal test, and the Bluff paper made a sentence less likely, not deception rarer.
