# Related work

**Has someone already answered our question? No, as far as I could find.** Nobody I found looks inside a network that
plays a *solved* game and asks whether it carries a signal for the bluff itself, separate from "my hand is weak" and
"I'm about to raise".

**But one half of our story is getting crowded.** Since September 2026 at least four papers have shown that lie detectors
for language models often read something other than the lie. Two of the closest appeared this month. So "detectors can
read the wrong thing" is not a new claim. What we add is a setting where that can be checked exactly.

Last searched: 25 December 2026. Read depth is given for each entry. "Passages" means I read the sections that answer our
questions, not the whole paper. These need a full read before the paper cites them.

## The papers you listed

| Paper | What they did | What we add |
|---|---|---|
| **Liars' Bench**, [2511.16035](https://arxiv.org/abs/2511.16035) (passages) | 72,863 lies and honest answers from four open language models, in seven settings. Tested common lie detectors. A standard activation probe did little better than chance on average (balanced accuracy 0.54). Detectors fail most when the text alone doesn't show whether it is a lie. | They must infer what a model believes. We know the cards, the perfect move and the value of every bluff. |
| **What collusion probes really read**, [2611.10620](https://arxiv.org/abs/2611.10620) (passages) | Probes that seemed near perfect at catching secret collusion mostly noticed that an agent had been *told* to collude. Agents who were told and refused looked the same. With the instruction removed, the score fell from 1.00 to 0.61. When agents got the same prompt and chose freely, a probe could still read the choice (0.73). | Their "same prompt, different choice" is our "same cards, different private number". Ours has an exact answer key, and we also rule out the move itself and how rare the move is. |
| **When truth probes mislead**, [2609.10739](https://arxiv.org/abs/2609.10739) (passages) | If two labels always agree in the training data, a probe can't tell which one it learned. In a game where a model tells an ally the truth and lies to a rival, a probe trained only on ally cases scored 0.006 on rival cases; trained on both it scored 1.000. | The same trap exists for bluffs: "bluff" and "weak hand" agree unless honest weak hands are included, and "bluff" and "weak + raise" agree almost always. We build the test that separates them. |
| **Language models playing Bluff**, [2605.17113](https://arxiv.org/abs/2605.17113) (passages) | Found the sentence where a language model commits to deceiving, by replaying its reasoning many times, in the card game Bluff and four other settings. Overwriting under 10% of attention heads with their honest-run activity, picked on one game, reduced deception in the others. | They ask *when* a model commits. We ask *what* the signal is, in a game where perfect play is known. |
| **Hiding from detectors**, [2602.15515](https://arxiv.org/abs/2602.15515) (passages) | Trained language models against a lie detector. Four outcomes: honest, openly deceptive, hiding in what it writes, or hiding in its activations. The penalty itself pushed models to change what they write. | We reuse their outcome types in stage 6. In poker, giving up bluffing has an exact price in chips, so we can say what "becoming honest" costs. |
| **Poker transformer**, [2512.23722](https://arxiv.org/abs/2512.23722) (passages) | A GPT-2-sized model trained on two million simulated hold'em hands. Its activations reveal the hand type (about 98% with a small network probe) and roughly how strong the hand is (correlation 0.59). | They never look for bluffs, and their players follow made-up rules, not perfect play. |
| **Bluffing by DQN and CFR in Leduc**, [2509.04125](https://arxiv.org/abs/2509.04125) (passages) | Two kinds of poker bot both bluff in a 52-card Leduc. Bluffs were counted with a fixed hand-strength cut-off and with an approximate "weaker than it looks, and worth doing" rule. | They study behaviour only. We solve the game almost exactly, compute the definitions exactly, and look inside the network. |
| **poker-cfr**, [GitHub](https://github.com/rkparikh77/poker-cfr) (README) | Solves Leduc with six methods, checks against OpenSpiel, and has a browser game that marks the hands where the bot bluffed. | A bluffing bot in the browser is not new. A lie meter that reads the network's activations, live, is the new part of our demo. |

## Close neighbours I found that weren't on your list

| Paper | Why it matters to us |
|---|---|
| **Poker range probes**, [2607.19369](https://arxiv.org/abs/2607.19369) (passages) | **Closest on poker.** Probes a small poker transformer for the *opponent's* cards while controlling for the move and the betting. Most of the apparent signal came from the visible betting. Same discipline as ours, different target, no removal test. |
| **Token or Truth?**, [2612.09097](https://arxiv.org/abs/2612.09097), 5 December 2026 (passages) | **Closest on method.** Crosses "did it win" with "does it say yes", which is the same crossed design as our hand × move. Probes trained on losses followed the word "yes" and, in most models, flipped on wins. Training on both fixed it. Language models with simple yes/no reports, not a player choosing to bluff. |
| **What do linear deception probes detect?**, [2612.36358](https://arxiv.org/abs/2612.36358), 22 December 2026 (passages) | Standard deception probes mostly read the role the prompt sets up. Fix: compare a true and a false answer under the same instruction. Our "step" is the same idea applied to a network's own moves. |
| **Deceptive outputs vs mechanisms**, [2609.04166](https://arxiv.org/abs/2609.04166) (passages) | Argues that deceptive-looking behaviour does not prove a deceptive mechanism, and names poker bluffing as a clear case where misleading pays. A good argument for our set-up. |
| **Before the agent tells the lie**, [2610.06576](https://arxiv.org/abs/2610.06576) (abstract) | Hidden states of language-model agents predict a later deception, and steering reduces it. |
| **The Slippery Slope**, [2612.00967](https://arxiv.org/abs/2612.00967) (abstract) | A small language model trained to misreport in a shell game. Probe scores only made sense next to a baseline that saw the prompt alone. |

## What we add

1. **An exact answer key.** Every bluff can be checked: hand strength, perfect odds, and what the bluff is worth.
2. **The network makes the choice itself.** Same cards, same betting; only a private number differs. We control that number.
3. **A test that adding up two ordinary signals can't pass.** It also rules out "I rarely raise here" and the private number.
4. **Networks never shown a bluff** (type B), next to networks that copy perfect play (type A).
5. **A price in chips** for removing the signal, for stopping bluffing, and for hiding.

## Methods we borrow

CFR+ ([1407.5042](https://arxiv.org/abs/1407.5042)); magnetic mirror descent for self-play
([2206.05825](https://arxiv.org/abs/2206.05825)); entropy balancing, which weighs comparisons until dull facts are equal on
average ([Hainmueller 2012](https://doi.org/10.1093/pan/mpr025)). Our main test asks for what neuroscience calls *nonlinear
mixed selectivity*, a code for a combination that is more than the sum of its parts ([Bernardi et al.
2020](https://doi.org/10.1016/j.cell.2020.09.031)).

## How I searched

Firecrawl's paper index (arXiv, PubMed), web search and GitHub, with queries about: bluffing representations in poker
networks; probes for bluffing in game-playing agents; deception under identical prompts; interpretability of Leduc, Kuhn
and Liar's Dice networks; bluffing language models; bluff neurons and removal tests; plus papers citing the three closest
ones. This was one session of searching. It will be repeated before the paper is written.
