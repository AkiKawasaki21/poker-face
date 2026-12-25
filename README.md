# poker-face

When a small neural network bluffs, is there an internal signal for the bluff itself, beyond "my hand is weak" and "I'm
about to raise"? And which lie detectors read that signal, and which only read the weak hand?

We use small card games where perfect play can be calculated, so every bluff can be checked.

**Status: stage 1 of 7 is done. There is no finding yet.** Start with [EXPLAIN.md](EXPLAIN.md).

| File | What it is |
|---|---|
| [EXPLAIN.md](EXPLAIN.md) | One page in simple English |
| [PLAN.md](PLAN.md) | The exact tests, what counts as a yes, what stays sealed |
| [RELATED.md](RELATED.md) | What others did and what we add |
| [DECISIONS.md](DECISIONS.md) | Choices and options |
| [LOG.md](LOG.md) | Everything tried, including what failed |
| `results/` | Every number, written by the scripts in `scripts/` |

## Run it

Python, packages and caches all stay inside this folder. The runs are sized for a laptop.

```bash
source env.sh && uv sync
export PYTHONPATH=.
.venv/bin/python scripts/01_solve_games.py               # solve every game; OpenSpiel scores the smallest
.venv/bin/python scripts/02_train_quicktest.py 0,1,2,3,4,5 4
.venv/bin/python scripts/03_quicktest_detectors.py       # the quick test's detectors
.venv/bin/python -m pytest -q
.venv/bin/python scripts/check_stages.py 1               # proves what is finished
```

## How AI was used

Claude (Anthropic's Claude Code, model Claude Opus 5.6) wrote the code, ran the experiments, searched the literature and
drafted these documents, working from a brief written by the author. Separate Claude agents reviewed the main test and found
serious flaws in its early versions (see LOG.md). The author had a separate Claude chat review the whole repo before the full
runs. It showed that a "no" had been explained wrongly, and led to two more network types (PLAN.md, section 13). The author
chose the question and the rules, makes the decisions in DECISIONS.md, and writes the paper's introduction.
