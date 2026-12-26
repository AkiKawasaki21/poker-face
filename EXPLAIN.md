# The project in one page

*Updated on 26 December 2026, just before the sealed half is opened.*

**The question.** When a small neural network bluffs, does it carry anything inside beyond "my hand is weak" and "I'm about
to bet"? And which lie detectors read what?

**Why card games.** In small card games, perfect play can be calculated. So for every bet we know how strong the hand really
is, what the bet is worth, and whether it is a bluff. With chatbots you have to guess what the model believes.

**How we catch the choice.** The network sees its card, the public card, the betting, and a private random number. Perfect
play sometimes bluffs with a hand and sometimes doesn't, and that number decides which. So the same cards can lead to a
bluff or an honest move, and the choice is made inside the network.

**The main test.** Take one table where the network sometimes bets a weak hand and sometimes a strong one. Does betting look
different inside when it is a bluff? Everything public is the same, and we compare the two when the network is equally sure
of its move. A yes must work for cards the reader has never seen, and it must beat ten dull readers that can't know about
bluffs.

**What we have so far**

1. **The answer key.** 26 games are solved almost perfectly, and each is checked three ways.
2. **130 networks.** Some copy perfect play and lose 0.01 to 0.03 chips per hand to a perfect opponent. Others taught
   themselves, were never shown a bluff, and lose 0.10 to 0.16. Random play loses 2.8 in the poker games and 0.8 in the dice
   game.
3. **A first look at half of the tables.** The other half is sealed, and only that half decides. 50% is guessing.

   | Networks | Cards the reader never saw | Cards it knew | First answer |
   |---|---|---|---|
   | Copy perfect play | 55% | 57% | no extra signal |
   | Taught themselves | 57% | 69% | yes, but faint |
   | Copy, and must answer "am I bluffing?" | 54% | 67% | only card by card |
   | Copy, and must answer "does my move misrepresent my hand?" | 78% | 96% | yes |

   The last two only help to read the answer. The bottom one shows that the test finds a signal if there is one.
4. **Lie detectors.** The simplest ones read only the weak hand: one flags 94% of bluffs, but also 92% of honest moves with
   the same cards. Better ones add up "weak hand" and "about to bet". In these games that is almost exactly what a bluff is,
   so they are fair bluff detectors. But hardly anything they learn in poker helps in the dice game, or the other way round.

**A hole in the test, found in time.** Networks that taught themselves bet weak hands a little less firmly. That is no bluff
signal, but it leaves traces, and these alone could score up to 63%. Now we weigh the comparisons so that weak and strong
hands are bet equally firmly on average. With invented activity that knows nothing of bluffs, the test then said no in 320
of 320 tries. The change also makes a yes more likely for the self-taught networks, and it came after a look at the open
half. So the final answer comes from 40 new networks. They were trained after the rules were fixed, and nobody has looked
inside them.

**What happens next.** The sealed half is opened, once. The new networks give the answer, and the first ones are reported
next to it. Then we switch the signal off to see whether the bluffs change, and train a network to hide from the detector.

**What could still go wrong.** The self-taught networks are close to the line: they have 57%, and a yes needs 55%. The test
can miss a very faint signal, and it only sees hands that are sometimes bet and sometimes checked. And tiny card players are
not chatbots.

---

## The five hardest interview questions

**1. A bluff is just a weak hand plus a bet. What else could there be to find?**
In the definition, nothing. In the network, maybe something: it could store "weak" and "bet" separately, or have something
extra that depends on both at once. The main test looks for that extra part. If we find it, we still have to say what it
depends on. Usually the weak hand also has the lower card, so we look at the cases where it has the higher one. Only if the
signal holds up there do we call it "an extra signal that depends on hand strength".

**2. How do you know the test isn't fooled by something dull?**
Both hands are at the same table, make the same two moves, and are compared when the network is equally sure, so all of that
cancels out. The comparisons are weighed so that both kinds of hands are bet equally firmly on average. A yes also has to
beat ten dull readers. And we ran the whole test on invented networks with nothing to find: one false yes in 900 studies.

**3. You changed the test several times. Isn't that fishing for a result?**
It would be if we had kept the version with the nicest answer. Early versions gave 92% and 65%, and we threw them out. We
judged every version by invented networks where the right answer is known. The last change is the delicate one: it came
after a look at half of the tables, and it makes a yes more likely. That is why the answer comes from new networks that
didn't exist when the rules were fixed, and from tables that were still sealed. The old scoring is reported too.

**4. Others already showed that lie detectors read the wrong thing. What is new?**
True, at least four papers since September 2026 show it for language models. They can't know for sure what the model
believed. We can check every single bluff, the network makes the choice itself, and we can say in chips what the signal is
worth.

**5. What if the answer is "no"?**
Then there is no *extra* signal. It doesn't mean the network doesn't know it is bluffing. In these games a bluff is almost
exactly a weak hand plus a bet, so a network that holds both facts holds the answer, and a detector that adds them up
correctly isn't fooled. We tested this: networks trained to answer "am I bluffing?" were right more than 99% of the time,
and our test still found no signal that works for all cards, only a separate code for each card. The detector that fails is
the one that reads only the weak hand: it calls every weak hand a bluff.
