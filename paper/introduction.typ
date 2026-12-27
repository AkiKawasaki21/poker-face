// The introduction. Claude drafted it, and the author approved it.

Researchers are trying to build lie detectors for language models. A common recipe is to train a small classifier on the activity inside the model and to hope that it rings when the model says something it does not believe @azaria2023 @goldowsky2025. That could become a useful safety tool, but it is hard to check. Nobody can look up what a language model held to be true @levinstein2023 @verified2026. So when a detector rings, it may have found a lie, or only something that often comes with one.

Poker makes this easier. A small poker game can be solved completely, and then we know for every bet how strong the hand was, what the bet was worth, and whether it was a bluff. We train small networks to play such games. Some copy perfect play, and others learn only by playing against themselves. Then we look inside them, as a lie detector would.

We ask two questions. When a network bluffs, does it carry anything inside beyond "my hand is weak" and "I am about to bet"? And what do the usual detectors really read? The first question is harder than it sounds. In these games a bluff is almost exactly a weak hand plus a bet, so a network that holds both facts already holds the answer. We look for something on top of that.

In networks that taught themselves we find a faint extra signal, but we could not show that they use it (@answer and @ablation). In networks that copy perfect play we find none, and our test could have missed one that faint. The simplest detectors read only the weak hand. They ring at nearly every bluff, and just as often when the network plays the same cards honestly (@detectors). Then we made every alarm cost chips. Against a detector that never changes, the networks learned to keep it quiet and went on bluffing (@hiding). A freshly trained detector caught them again.

These are tiny networks in toy games. A bluff here is a matter of cards and chips and says nothing about intent. We also do not claim that language models work the same way.
