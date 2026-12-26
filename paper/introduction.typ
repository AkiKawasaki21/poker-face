// Aleksa writes the introduction. These points only say what it has to do. There is room for about 400 words.
// Replace them with your text, then run: PYTHONPATH=. .venv/bin/python scripts/25_paper.py
// Keep the works in brackets that you still mention. The list of references is rebuilt from what is cited.
- *Why it matters.* Lie detectors that read a model's activations could show what its words hide @azaria2023 @goldowsky2025. That
  only helps if they read the lie, and not something that usually comes with it.
- *Why it is hard to check.* With a language model, nobody can look up what it held to be true @levinstein2023 @verified2026.
- *The idea.* A small poker game can be solved. So for every bet we know how strong the hand is, what the bet is worth,
  and whether it is a bluff.
- *The question.* When a network bluffs, does it carry anything inside beyond "my hand is weak" and "I am about to bet"? And
  what do lie detectors read?
- *Why it is not trivial.* In these games a bluff is almost exactly a weak hand plus a bet. A network that holds both already
  holds the answer, so we ask whether there is more.
- *What we find.* One sentence for each of @answer, @detectors, @ablation and @hiding.
- *What we do not claim.* Nothing about intent, nothing about language models, and not that networks that copy perfect play
  carry no signal at all. The networks are tiny and the games are toys.
- *Your own words.* Why you picked this question.
