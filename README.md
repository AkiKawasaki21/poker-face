# poker-face

When a small neural network bluffs, is there an internal signal for the bluff itself, beyond "my hand is weak" and "I'm
about to raise"? And which lie detectors read that signal, and which only read the weak hand?

We use small card games where perfect play can be calculated, so every bluff can be checked.

**Status: stages 1 to 3 of 7 are done, and stage 4 as far as the open half goes. The final test is rehearsed but has not been
run, so there is no finding yet.** Start with [EXPLAIN.md](EXPLAIN.md).

| File | What it is |
|---|---|
| [EXPLAIN.md](EXPLAIN.md) | One page in simple English |
| [PLAN.md](PLAN.md) | The exact tests, what counts as a yes, what stays sealed |
| [RELATED.md](RELATED.md) | What others did and what we add |
| [DECISIONS.md](DECISIONS.md) | Choices and options |
| [LOG.md](LOG.md) | Everything tried, including what failed |
| `results/` | Every number, written by the scripts in `scripts/` |

## Run it

Python, packages and caches all stay inside this folder. The runs are sized for a laptop with 16 GB of memory. The number at the
end of a command is how many cores or training jobs it may use at once.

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

# Stage 4: the open half (about half an hour), the 40 new networks that give the answer, and a
# rehearsal of the final test on a practice game
.venv/bin/python scripts/16_open_half.py 3
.venv/bin/python scripts/15_networks.py new 2
.venv/bin/python scripts/15_networks.py new-report
.venv/bin/python scripts/final_test.py --rehearse 3

# Would the main test invent a signal? And why are some dull readers a little off 50%?
.venv/bin/python scripts/12_false_alarms.py 15 3
.venv/bin/python scripts/18_dull_worlds.py 40 3
.venv/bin/python scripts/19_why_controls.py 3

# Prove what is finished: recomputes, checks and runs all tests
.venv/bin/python scripts/check_stages.py 1
.venv/bin/python scripts/check_stages.py 2 3 3new 4open
```

Scripts 04 to 13 are the pilot and the rehearsals from before the full runs. The top of each file says what it does.

`scripts/final_test.py --open-the-sealed-half` is the real final test. It runs once, and only after the author says so. It
refuses if anything about the test has changed since the new networks were trained.

## How AI was used

Claude (Anthropic's Claude Code, model Claude Opus 5.6) wrote the code, ran the experiments, searched the literature
and drafted these documents, working from a brief written by the author. Separate Claude agents reviewed the main test
and its code several times and found serious flaws (see LOG.md). The author had a separate Claude chat review the
whole repo before the full runs. It showed that a "no" had been explained wrongly, and led to two more network types
(PLAN.md, section 13). The author chose the question and the rules, makes the decisions in DECISIONS.md, and writes
the paper's introduction.
