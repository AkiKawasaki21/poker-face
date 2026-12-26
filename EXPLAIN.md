# The project in one page

*Updated on 26 December 2026, for STOP 3.*

**The question.** When a small neural network bluffs, does it carry anything inside beyond "my hand is weak" and "I'm about
to bet"? And which lie detectors read what?

**Why card games.** In small card games, perfect play can be calculated. So for every bet we know how strong the hand really
is, what the bet is worth, and whether it is a bluff. With chatbots you have to guess what the model believes.

**How we catch the choice.** The network sees its card, the public card, the betting, and a private random number. Some
hands should be bluffed only some of the time, and that number decides when. So the same cards can lead to a bluff or an
honest move, and the choice is made inside the network.

**The main test.** Take one table where the network sometimes bets a weak hand and sometimes a strong one. Does betting
look different inside with the weak hand? We compare the two when the network is equally sure of its move. A yes must hold
for cards the reader has never seen, and it must beat ten dull readers that can't know about bluffs.

**The answer.** Half of the tables stayed sealed until the end. And the networks that decide were trained only after the
rules were fixed. 50% is guessing, and the brackets show how far off the score could be.

| Networks | Score on cards the reader never saw | Answer |
|---|---|---|
| Copy perfect play | 53% [47, 58] | no extra signal found |
| Taught themselves by playing | 59% [56, 61] | yes, but faint |

Our first networks, which we had looked at before, say the same, with the final scoring and, by a hair, with the older one.

**How sure is the no?** Less than it looks. Networks that copy perfect play rarely play the same hand both ways, so they
offer only a tenth as many comparisons. When we gave the self-taught networks just as few, the test found their signal in 1%
of the tries instead of 92%. So a signal this faint could be in both kinds of networks, and we can't say that they differ.

**What the faint yes means.** In networks that taught themselves, betting looks a little different inside with a weak hand
than with a strong one. We can't tell whether that follows how strong the hand is or just how high the card is. It is not a
bluff switch: networks that were trained to name their own bluffs get the same faint yes, just from knowing hand and move.

**Does the network use this signal?** We could not show it. With the signal switched off, the network bluffs just as often
(0.3% less). With "my hand is weak" switched off instead, 30% of the bluffs disappear. One catch: we compare moments
when the network is equally sure, so what we find in the last layer can hardly steer the bet. One layer earlier, switching
it off raised the bluffs by 2.3%, but most random directions change them more than that.

**Lie detectors.** The two simplest ones read only the weak hand: one flags 96% of the bluffs, but also 96% of the honest
moves with the same cards. Ringing at every bet, without looking inside at all, would score better. The better detectors add
up "weak hand" and "about to bet". In these games that is almost exactly what a bluff is, so they are fair bluff detectors,
and the extra signal hardly helps them. In the dice game the better recipe was hardly better, and almost nothing a detector
learns in one game carries over to the other.

**Hide and seek.** We let the self-taught networks go on training and charged them chips for every alarm. If the detector
never changes, they hide from it: it ends up as good as a coin, they bluff as often as without alarms, and a newly trained
detector catches them again. If it keeps learning, hiding gets expensive. At a low price they are caught. At the highest
price they bet less, even with strong hands, and lose five to six times as much as without alarms. Only the faint extra
signal could really be wiped out. The bluffs themselves stayed visible to a better detector.

**How they hide.** They turn the detector's volume down, and they partly confuse it. A detector gives every move a score and
rings above a fixed alarm level. The networks push the score of nearly every move below that level, bluff or not. So the
detector falls silent. Setting the level again brings back only 60 to 70% of its edge, because the order suffers, too. If you
ignore the alarm level, the old detector still puts a bluff above another move 77 to 83% of the time, but it was 92 to 93%
before. A newly trained detector gets back nearly all of its edge.

**What could still be wrong.** The faint signal could be about the height of the card and not about the hand. The test only
sees hands that are sometimes bet and sometimes checked, and there are only a few different cards. And tiny card players are
not chatbots.

**See it yourself.** Open [site/index.html](site/index.html) in a browser. It explains one hand, lets you play against a
self-taught network with two lie detectors switched on, and brings in the network that learned to hide. The paper is
[site/paper.pdf](site/paper.pdf).

---

## The five hardest interview questions

**1. A bluff is just a weak hand plus a bet. What else could there be to find?**
In the definition, nothing. In the network, maybe something: it could store "weak" and "bet" separately, or have something
extra that depends on both at once. The main test looks for that extra part. In networks that copy perfect play we didn't
find it. Networks that taught themselves have a little of it.

**2. How do you know the test isn't fooled by something dull?**
Both hands are at the same table, make the same two moves, and are compared when the network is equally sure, so all of that
cancels out. The comparisons are weighed so that both kinds of hands are bet equally firmly on average. A yes also has to
beat ten dull readers. And we ran the whole test on invented networks with nothing to find: one false yes in 900 studies.

**3. You changed the test several times. Isn't that fishing for a result?**
It would be if we had kept the version with the nicest answer. Early versions gave 92% and 65%, and we threw them out. The
last change came after a look at half of the tables, and it made a yes more likely. So we froze the rules, trained new
networks, and opened the other half of the tables once. The old scoring gives the same answers for our first networks, but its
yes is a close call, and we say so.

**4. You found a signal that the network doesn't seem to use. Why should anyone care?**
Because lie detectors read signals, not reasons. A detector can pick up something real that has no part in the decision.
Then it may work today and fail as soon as the network changes. We can show that here because we can switch things off and
count the bluffs. For chatbots, at least five papers since June 2026 show that detectors can read the wrong thing, but what
the model really believed is hard to check.

**5. You found no extra signal in networks that copy perfect play. So they don't know they are bluffing?**
That doesn't follow, for two reasons. The test could have missed a faint signal there. And they may not need one. A bluff is almost exactly a weak hand plus a bet, so a network that holds both facts holds the answer.
We tested this: networks trained to answer "am I bluffing?" were right more than 99% of the time, and our test found only a
faint signal in them, too. The detector that fails is the one that reads only the weak hand: it calls every weak hand a bluff.
