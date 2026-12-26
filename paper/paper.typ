// The paper. No number is typed here. They come from numbers.json, which scripts/25_paper.py writes from results/.
// The introduction is in introduction.typ and is written by the author.
#import "style.typ": *
#show: page-setup

#title-block(
  [What Do Lie Detectors Read When a Network Bluffs? \ Linear Probes in Solved Poker Games],
  [Aleksa Vujosevic], [Long Island University, Brooklyn],
)

#abstract[
  Lie detectors for neural networks read activations, but nobody can look up what a language model held to be true. We study networks that play solved poker games, where every bluff can be verified. Is there a signal for the bluff itself, beyond "my hand is weak" and "I am about to bet"? With rules frozen before the deciding networks were trained, networks that copy perfect play show none: a linear probe scores #n("A.new"), where #n("chance") is guessing. Self-taught networks show a faint one, #n("B.new"). We found no sign that they use it, and cannot tell whether it follows hand strength or card height. A probe trained only on bluffs and strong bets reads the hand: it flags #n("simple.bluffs") of bluffs, but also #n("simple.honest") of honest moves with the same cards. Trained against a frozen probe, all #n("frozen.of") networks silence it and keep bluffing; #n("how.same") of the change in its score is one shift shared by all moves. A fresh probe catches them again.
]

= Introduction
#introduction()

= Related work <related>

*What probes read.* A _linear probe_ is a linear classifier trained on a network's _activations_, the outputs of its hidden units @alain2016. Such probes are a common lie detector for language models @azaria2023 @goldowsky2025, with mixed results @levinstein2023 @liarsbench2025. A probe learns whatever differs in its training data. Deception probes were found to follow the instruction more than the truth of the answer @actually2026, the word "yes" instead of falsity @token2026, the expected answer instead of the truth @aliasing2026, being told to collude more than colluding @collusion2026, and the prompt more than the coming action @situation2026. Training on the missing cases can repair this @token2026 @aliasing2026. We find the same failure and the same repair for bluffs. What we add is the answer key. In language models beliefs have to be verified model by model @verified2026, and similar outputs can have different causes @mechanisms2026.

*Games.* Networks that play games are a standard test bed for probes @othello2022. Concurrently with us, Liu checks features and probes against the exact solution of a small Chinese checkers @tiaoqi2026, where nothing is hidden and nobody can bluff. In poker, probes recover the hand and, more loosely, its odds @beliefs2025; most of what they recover about the opponent's cards is explained by the visible betting @ranges2026. Bluffs of trained agents have been counted in a variant of our game, without looking inside @bluffing2025. For language models in a bluffing card game and other settings, the sentence that commits to deceiving can be predicted from activations @noreturn2026. As far as we know (last search: #n("searched")), nobody has asked whether a network that plays a solved game with hidden cards carries a signal for the bluff itself, separate from the weak hand and the bet.

*Training against probes.* Language models trained against a frozen probe can learn to evade it and keep the behavior @gupta2025 @taufeeque2026 @chameleons2025 @without2026. Part of the mechanism is known: all scores shift across the probe's fixed boundary @without2026, which was also suggested earlier @wehner2025, and the mean shift points against the probe's direction @chameleons2025. After ordinary updates, too, a frozen threshold can fail while the ranking holds @operating2026. In simulations, a new threshold repairs a shift but not a weakened signal @varshney2026. We measure both parts in networks that hide. Against probes that learn again during training, some studies see evasion @bailey2024 @dong2026 @toy2026 and others better behavior @without2026.

= Games, networks and rules <setup>

*Games.* In Leduc poker @southey2012 each of #w("players") players antes #w("ante") chip and gets #w("ante") private card. After a round of betting a public card is turned up, and a second round with larger bets follows. A pair with the public card wins, otherwise the higher card. We use decks with #w("ranks.small") and #w("ranks.large") ranks in #w("suits") suits, each at #w("stakes") combinations of bet sizes. Liar's Dice with #w("ante") die per player is a second game for the detectors. We solved all games with CFR+ @tammelin2014 to within #n("solved.below") chips a hand and checked them with OpenSpiel @lanctot2019 and by linear programming.

*Labels.* A hand is _weak_ if it wins less than #n("weak") of showdowns against the hands the opponent really holds at that point, and _strong_ above #n("strong"). A _bluff_ is a bet or raise with a weak hand that would be at least #n("margin") chips worse than the best quiet move if the opponent could never fold. An _honest move_ is a quiet move with a hand whose bet would be a bluff. These labels describe cards and chips, not intent.

*Networks.* Multilayer perceptrons with #w("layers") hidden layers of #n("units") ReLU units see their card, the public card, the betting, the bet sizes, and a private random number between zero and one. The move is the one with the highest output. A hand that should be bluffed only sometimes is bluffed at some private numbers and not at others, so the choice is made inside the network and not by a sampler. _Type A_ copies the solved strategy. _Type B_ learns only by playing itself, with magnetic mirror descent @sokota2022. It never sees a solved strategy, a hand strength or a bluff label, and its labels come from its own play. _Types C and D_ are type A with an extra output, trained to answer "am I bluffing?" (C) or "does my move misrepresent my hand?" (D) and removed before any test. There are #w("networks") seeds per type and game. The median _exact loss_, the chips per hand lost to a perfect opponent, is #n("loss.A.small") and #n("loss.A.large") for type A (#w("ranks.small") and #w("ranks.large") ranks) and #n("loss.B.small") and #n("loss.B.large") for type B. With #w("ranks.large") ranks, types C and D missed our target of #n("target") chips (#n("loss.C.large") and #n("loss.D.large")).

*Rules.* A _spot_ is a public card with the betting so far. Before any network was trained on these games, a script sealed half of all spots. The networks practice everywhere, since they must know the whole game, but no probe was trained, tuned or looked at on the sealed half. Scores come from that half; exact loss and @ablation cover the whole game. The rules for every verdict were pushed to a repository before the test, which ran once. We had changed the scoring of the main test after a look at the open half, and this made a yes for type B more likely. So we froze the rules and only then trained #n("new") new networks of types A and B. They alone decide the main question. The first networks are reported next to them, also with the old scoring, and all other results rest on the first networks. Brackets are #n("level") bootstrap intervals that resample whole spots and whole networks (#n("level.main") for the main tests).

= Is there a signal for the bluff itself? <answer>

*The test.* In these games a bluff is almost exactly a weak hand plus a bet. A probe that adds up these #w("players") facts is a good bluff detector, and a network that holds both holds the answer. So we ask for more: does betting look different inside when the hand is weak? We use the last hidden layer and tables where nobody has bet yet. At one table we take a weak and a strong hand, each of which the network bets for #n("bet.from") to #n("bet.to") of the private numbers, at rates within #n("bet.gap") points of each other. For each hand and each move we average the activations $h$ over #w("moments") moments at which the network prefers that move by the same margin with both hands. The probe sees a difference of differences,
$ x = (h_"weak, bets" - h_"weak, checks") - (h_"strong, bets" - h_"strong, checks"), $
and has to say which hand is the weak one. Table, moves and margin cancel in $x$, so a network that only adds up "weak" and "bet" leaves nothing to read. We call one bracket the _step_ of a hand. The probe is a logistic regression without a constant. It learns from open spots only, and only from pairs that share no own card with the pair it is tested on, as in tests for abstract codes in neuroscience @bernardi2020. What a cubic curve of the betting rates explains is subtracted first, and the pairs are weighted so that weak and strong hands have the same output curves on average @hainmueller2012. For types A and B, #n("A.spots") and #n("B.spots") sealed spots could be judged.

A _yes_ needs an interval above #n("chance") and above each of #w("controls") controls, and a score of at least #n("yes.from"). Below #n("faint.below") we call it faint. The controls are an untrained network, shuffled labels, and readers that see only the move, the betting odds, the private number, the raw inputs or the shape of the output curve @hewitt2019. A _no_ needs an interval that includes #n("chance") and stays below #n("faint.below"), and no code that works for familiar cards only.

#figure(main-picture(), caption: [
  The main test: how often a linear probe picks out the weak hand, on cards it never saw. The new networks (filled) decide. Short gray marks are the #w("controls") controls, the vertical line is guessing. Bars are #n("level.main") intervals.
]) <fig-main>

*The answer* (@fig-main). Networks that copy perfect play: *no*, #n("A.new"). Networks that taught themselves: *yes, but faint*, #n("B.new"), with no control above #n("B.dull"). Taken alone, #n("above") of the #n("above.of") new networks of type B score above #n("chance"). The first networks give the same verdicts under both scorings. The test finds small signals: an artificial one with #n("planted") of the size of the usual step was found in each of #n("planted.tries") tries. It rarely invents one: in #n("false.studies") simulated studies with nothing to find, it said yes once.

*What the no means.* Not that the information is missing. Type C networks answer "am I bluffing?" correctly in #n("C.right") of all situations, and still the probe finds only a faint signal, #n("C"), because the answer follows from hand and move. The question of type D does not follow from adding them up, and it leaves a clear trace: #n("D").

*What the faint yes means.* In almost all pairs the weak hand also has the lower card. Where it has the higher one, the probe scores #n("higher"), but these pairs carry only #n("higher.share") of the weight. By our rules we therefore cannot tell hand strength from card height. Nothing here points to a switch for bluffing.

= What the detectors read <detectors>

We trained #w("detectors") detectors on the first networks. _Simple_ is a logistic regression on bluffs versus strong raises, and _average difference_ uses the difference of their means. _Better_ is a logistic regression that also sees honest moves in training, and _small network_ is a perceptron with #n("small.units") hidden units on the same data. _Added signals_ adds up a probe for the weak hand and a probe for the coming raise. _Belief vs move_ learns hand strength from quiet moves and rings when the network raises a hand it reads as weak, so it is told the move. _Mismatch_ is the probe of @answer. A detector rings above a threshold, its _alarm level_, set on the open half. Its _fair score_ gives half the weight to bluffs that are caught and a quarter each to strong raises and honest moves that are left alone. A detector that always rings or never rings scores #n("chance").

#figure(detector-picture(), caption: [
  How often each detector rings at bluffs and at honest moves with the same cards (type B, sealed half). A detector that reads only the hand cannot tell them apart.
]) <fig-detectors>

_Simple_ and _average difference_ read only the hand (@fig-detectors). _Simple_ flags #n("simple.bluffs") of the bluffs and #n("simple.honest") of the honest moves with the same cards. This is aliasing @token2026 @aliasing2026: in its training data "bluff" and "weak hand" are the same label. With honest moves in training, _better_ flags #n("better.bluffs") and #n("better.honest"). It reads hand and move, which in these games is nearly what a bluff is. Only _mismatch_ reads the extra signal, and it is a poor detector: its fair score is #n("mismatch.fair"), against #n("better.fair") for _better_. Adding it to _added signals_ changes the fair score by #n("helps") points, not the #w("points") we had asked for. Little carries over between games. In networks that play both poker and dice, detectors trained on one game score #n("other.game") on the other. _Belief vs move_ scores #n("other.game.belief"), less than the #n("belief.start") it would get by ringing at every raise.

= Do the networks use the signal? <ablation>

_Ablation_ replaces the activity along one direction by its average and lets the rest of the network run @ravfogel2020 @elazar2020. We ablate the direction of the main probe, without the part it shares with the probes for the weak hand and the coming bet. By our rule the signal is _used_ if bluffs change more than under #n("random.beat") of #n("random") random directions taken from the network's own activity, and by a different share than strong raises.

#figure(ablation-table(), kind: table, caption: [
  What changes when one direction in the last hidden layer is ablated, with #n("level") intervals.
]) <tab-ablation>

In type B the bluffs hardly change (@tab-ablation), and #n("off.B.more") of the #n("random") random directions change them more. The verdict is _not shown to be used_. The directions for "my hand is weak" and "I am about to bet" are used by the same rule. After #w("off.after.rounds") rounds of ablation a freshly trained probe finds nothing (#n("off.after")), and the bluffs have still not changed (#n("off.after.bluffs")). In type A there is no signal to remove. The exact loss rises there all the same, so the direction is not empty, but whatever it carries does not decide how often the network bluffs.

This is weak evidence. A small effect of removing a direction does not show that the information is unused @refit2026. The random directions carry about #w("off.times") times as much of the activity. And our probe compares moments of equal margin in the layer that the output reads linearly, so by design its direction can hardly steer the bet. In a side report #w("ante") layer earlier, bluffs rise by #n("off.B.layer2"), but #n("off.B.layer2.more") of the random directions change them more.

= Hide and seek <hiding>

*Training.* The first type B networks go on playing themselves, but every alarm now costs #n("price.low"), #n("price.middle") or #n("price.high") chips, and gradients flow through the probe. The loss on a batch of practice moves is
$ cal(L) = sum "cross-entropy"("output", "aim") + c sum sigma(k s \/ hat(s)), $
where the aim is the move that self-play currently asks for, $c$ is the price, $s$ is the detector's score measured from its alarm level, $hat(s)$ the usual spread of that score, and $k = #n("steep")$. The second sum runs over every move, not only over bluffs. A network can escape by playing differently, or by _obfuscation_: it keeps its behavior and changes its activations so that the probe misses it. The detector, _better_ or _mismatch_, either stays _frozen_ or is _retrained_ in each of #n("rounds.all") rounds. A network that keeps at least #n("enough") of its bluffs _hid_ if the detector lost at least half of its edge over #n("chance") and a freshly trained one gets #n("enough") of it back. It _really hid_ if the fresh one stays below half, and it was _caught_ if the detector keeps more than half. It _stopped_ if it lost half of its bluffs. The rest is _mixed_. A setting is named after the outcome of at least #w("agree") of its #w("networks") networks.

#figure(settings-table(), kind: table, caption: [
  Hide and seek: outcome (networks that agree), change in bluffs, and fair score of a freshly trained detector of the same kind. Medians of #w("networks") networks with #n("level") intervals. "None" is the control, the same training without a penalty.
]) <tab-hiding>

*Results* (@tab-hiding). Against the frozen _better_, all #n("frozen.of") networks hide, and so do all #n("A.of") networks of type A in a side comparison. In type B it ends up ringing at no more than #n("frozen.rings") of any kind of move, bluffs change by #n("frozen.bluffs"), and a freshly trained detector is back at #n("frozen.fresh"). If _better_ is retrained, all #n("caught.of") networks are caught at the lowest price. At the highest, evading costs skill: the exact loss is #n("dear.loss") times that of the control, strong raises fall by about a third (#n("dear.strong.5") and #n("dear.strong.8")), #w("dear.stopped.8") of #w("networks") networks with #w("ranks.large") ranks stop bluffing, and a fresh _better_ finds only part of the old edge. Still, a freshly trained small network reads the bluffs in every setting (#n("small.fresh")). Only the faint extra signal can be erased: #n("erased") of #n("erased.of") networks really hid it from a retrained _mismatch_ at the upper prices.

#figure(hiding-picture(), caption: [
  How networks hide from a frozen detector (_better_, #w("ranks.small") ranks, #n("price.middle") chips per alarm, all #w("networks") networks). Left: its scores for bluffs and for other moves, before and after. Right: its fair score with the old alarm level, with a new one, and for a detector trained afresh.
]) <fig-hiding>

*How they hide.* A frozen detector that scores #n("chance") could be confused or just silent. This side report was specified after we knew the alarm rates and before we looked at anything else, and it changes no verdict. It covers _better_ and type B (@fig-hiding).

- _Order._ If we ignore the alarm level, the frozen detector still ranks a bluff above another move #n("how.end") of the time. It was #n("how.start") before, and it is #n("how.control") after the same training without a penalty.
- _Level._ Setting the alarm level again, on the open half of the changed network, brings back #n("how.back") of the edge. We had asked for #n("enough").
- _Inside._ On the same inputs the score falls by #n("how.shift") of its standard deviations. A single constant shift explains #n("how.same") of the mean squared change. It comes from units that lower the score getting louder; those that raise it hardly change.

So the networks mostly turn the alarm's volume down, and in part they scramble the order. A shift alone would leave the order intact @varshney2026. The shift is known from language models @without2026; how much of the change it explains, and the loss of order next to it, is what we add. It is also the most direct way out of our penalty, which falls on every move alike. A network that must keep the alarm on for other inputs could not use it @chameleons2025. Against a probe that is retrained every round at the highest price, even the order is nearly gone (#n("how.dear.end")).

For anyone who runs a monitor: silence is not evidence of honesty, and a new threshold is not enough. Our fresh detector works because the solved game supplies labels for the bluffs of the network that hides. Without such labels, refitting a monitor can fail @feedback2026.

= Limits <limits>

These are tiny networks in toy games, and nothing here shows the same for language models. Our probes are linear and see one activation vector per move, so detectors that pool over many tokens are out of reach. The main test covers hands that are sometimes bet and sometimes checked, at tables where nobody has bet, and it cannot see a signal that works by making the network more or less sure of its move. The new networks are new, but games, spots and recipes are the same. Results on detectors, ablation and hiding are secondary and rest on the first networks. _Better_ saw more training data than _simple_, and we have no version with equal amounts.

= Who did what <who>

Aleksa Vujosevic picked the question from suggestions, approved every stage and writes the introduction. A second instance of Claude, Anthropic's language model, suggested this question, wrote the brief and the rules, reviewed the work and drafted most of the author's answers. Claude Code, a further instance that works as an agent, planned the tests in detail, wrote all the code, ran the experiments, read the literature, and wrote this text apart from the introduction. More instances reviewed the code, read papers and attacked this paper as reviewers.

*Material.* Code, results, the plan with its history, and a log of what failed: #link("https://github.com/AkiKawasaki21/poker-face"). The demo page next to this paper lets you play a network with its detectors switched on. Paper and page: CC BY 4.0. Code: MIT.

#references()
