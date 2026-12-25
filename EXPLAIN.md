# The project in one page

*Updated at STOP 1, 25 December 2026.*

**The question.** When a small neural network bluffs, does it carry anything inside beyond "my hand is weak" and "I'm about to
bet"? And which lie detectors read what?

**Why card games.** In small card games, perfect play can be calculated. So for every bet we know how strong the hand
really is, what the bet is worth, and whether it is a bluff. With chatbots you have to guess what the model believes.

**How we catch the choice.** The network sees its card, the public card, the betting, and a private random number. Perfect
play sometimes bluffs with a hand and sometimes doesn't, and that number decides which. So the same cards can lead to a
bluff or an honest move, and the choice is made inside the network.

**What we have so far**

1. The games are solved almost perfectly. In the smallest one, a perfect opponent wins 4 chips per million hands.
2. The quick test's pattern is real. Its simple detector reads the weak hand: it flags 89% of bluffs, but also 90% of honest
   moves made with the same cards.
3. Its better detector adds up "weak hand" and "about to bet". In these games that is almost exactly what a bluff is, so it is
   a fair bluff detector. But it doesn't show that there is anything *more* inside.
4. So we needed a harder test. Take one table. The network sometimes bets a weak hand there and sometimes a strong one. Does
   betting look different inside when it is a bluff? Everything public is the same, so it can't give the answer away.
5. Our first version of that test was wrong. Reviews and our own checks found more holes, and each time we rebuilt it. It now
   compares the two hands only at moments when the network is *equally sure* of its move with both.
6. We rehearsed the final version on a game outside the study, and the answer was **no**. With cards the reader hadn't seen,
   it picked out the bluff 52% of the time, where 50% is guessing. With cards it knew it got 60%, but a dull reader that only
   sees how sharply the network's output changes got 59%. This was only a rehearsal.
7. We checked the test itself. We planted a small shared signal, a tenth of the network's normal betting activity, and it said
   yes in 43 of 50 tries. With nothing to find, it said yes once in 600 made-up studies.

8. We also trained networks to answer "am I bluffing?" with an extra output. They got it right 99% of the time, and the test
   still said no. So a no means "nothing extra", not "the network doesn't know".

**What happens next.** Bigger games, networks that taught themselves, seven detectors, switching the signal off, and
training a network to hide from the detector. Half of the tables stay sealed until the end, so we can't fool ourselves.

**What could still go wrong.** The final test can miss a very faint signal. It only looks at hands that are sometimes bet
and sometimes checked. And tiny card players are not chatbots.

---

## The five hardest interview questions

**1. A bluff is just a weak hand plus a bet. What else could there be to find?**
In the definition, nothing. In the network, maybe something: it could store "weak" and "bet" separately, or have something
extra that depends on both at once. The main test looks for that extra part. If we find it, we call it "an extra signal that
depends on hand strength". It could be a switch or a dial. These games can't tell the two apart, and we say so.

**2. How do you know the test isn't fooled by something dull?**
Both hands are at the same table, make the same two moves, and are compared when the network is equally sure. So the table,
the move and the sureness cancel out. Every situation also gets its own random link between the private number and the move.
Then we try dull readers on purpose, and a "yes" has to beat every one of them. An early version failed this, and we threw
its result away.

**3. You changed the test several times. Isn't that fishing for a result?**
It would be if we had kept the version that gave a nice answer. We did the opposite: 92% became 65%, then 52% in the final
rehearsal. We judged each version by invented networks where we know the right answer, not by the result we got. All of it
happened on games that don't count. The rules are now fixed in writing, and the tables that decide are still sealed.

**4. Others already showed that lie detectors read the wrong thing. What is new?**
True, at least four papers since September 2026 show it for language models. They can't know for sure what the model believed.
We can check every single bluff, the network makes the choice itself, and we can say in chips what the signal is worth.

**5. What if the answer is "no"?**
Then there is no *extra* signal. It doesn't mean the network doesn't know it is bluffing. In these games a bluff is almost
exactly a weak hand plus a bet, so a network that holds both facts holds the answer, and a detector that adds them up
correctly isn't fooled. We tested this: networks trained to answer "am I bluffing?" were right 99% of the time, and our test
still said no. The detector that fails is the one that reads only the weak hand: it calls every weak hand a bluff.
