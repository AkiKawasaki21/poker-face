# poker-face

When a small neural network bluffs, is there an internal signal for the bluff itself, beyond "my hand is weak" and "I'm
about to raise"? And which lie detectors read that signal, and which only read the weak hand?

We use small card games where perfect play can be calculated, so every bluff can be checked.

**Status: stages 1 to 5 of 7 are done, and stage 6 is running. The final test has been run, once.** Start with
[EXPLAIN.md](EXPLAIN.md).

| File | What it is |
|---|---|
| [EXPLAIN.md](EXPLAIN.md) | One page in simple English |
| [PLAN.md](PLAN.md) | The exact tests, what counts as a yes, what stays sealed |
| [RELATED.md](RELATED.md) | What others did and what we add |
| [DECISIONS.md](DECISIONS.md) | Choices and options |
| [LOG.md](LOG.md) | Everything tried, including what failed |
| `results/` | Every number, written by the scripts in `scripts/` |

## What we found so far

<!-- findings: written by scripts/22_findings.py -->

**Is there an extra signal?** The answer comes from the sealed half and from new networks, trained after the rules were frozen. 50% is guessing.

| Networks | Cards the reader never saw | Cards it knew | Answer | First networks | First networks, old scoring |
| --- | --- | --- | --- | --- | --- |
| A: copies perfect play | 53% [47, 58] | 57% [50, 64] | **NO:** no extra signal | NO, 53% [46, 58] | NO, 51% [45, 57] |
| B: taught itself | 59% [56, 61] | 70% [67, 73] | **YES, BUT FAINT:** an extra signal, and we can't tell hand strength from card height | YES, BUT FAINT, 58% [55, 61] | YES, BUT FAINT, 58% [55, 61] |

In type B, the pairs where the weak hand has the higher card score 62% [49, 78]. They carry only 4% of the score.

**Which lie detectors read it?** Type B, first networks, sealed half. A fair score of 50% is a coin. "belief vs move" is told which move was made, so it starts at 75%.

| Detector | Fair score | Bluffs flagged | Strong raises flagged | Honest moves with the same cards flagged | Reads |
| --- | --- | --- | --- | --- | --- |
| simple | 72% [72, 73] | 96% | 8% | 96% | the hand only |
| better | 85% [84, 86] | 90% | 13% | 24% | hand + move |
| average difference | 71% [70, 71] | 94% | 11% | 95% | the hand only |
| small network | 89% [88, 90] | 92% | 11% | 18% | hand + move |
| added signals | 84% [82, 85] | 93% | 15% | 35% | hand + move |
| belief vs move | 95% [95, 96] | 97% | 14% | 0% | hand + move |
| mismatch | 65% [63, 66] | 79% | 34% | 65% | an extra signal |

**Does the network use it?** What changes when one direction in the last layer is switched off:

| Networks | Switched off | Bluffs | Strong raises | Exact loss, chips per hand | By the rule |
| --- | --- | --- | --- | --- | --- |
| A: copies perfect play | the signal | +0.1% [-0.7, +1.3] | +0.0% [-0.4, +0.3] | +0.035 | not shown to be used |
| A: copies perfect play | "weak hand" | -2.6% [-24.4, +25.0] | +2.8% [-10.9, +14.8] | +0.951 | not shown to be used |
| A: copies perfect play | "about to bet" | -81.1% [-88.1, -68.3] | -95.2% [-97.3, -91.7] | +0.475 | used |
| B: taught itself | the signal | -0.3% [-1.2, +0.2] | -0.3% [-0.6, -0.1] | +0.001 | not shown to be used |
| B: taught itself | "weak hand" | -29.8% [-38.2, -20.4] | +10.1% [+4.8, +14.4] | +0.530 | used |
| B: taught itself | "about to bet" | -62.0% [-76.5, -48.3] | -84.9% [-91.2, -78.1] | +0.539 | used |

<!-- end of findings -->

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

# The final test on the sealed half. It was run once, on 26 December 2026, and refuses to run again:
# .venv/bin/python scripts/final_test.py --open-the-sealed-half 3

# Stage 5: switch the signal off (about 15 minutes)
.venv/bin/python scripts/20_switch_off.py 3

# Stage 6: hide and seek (several hours on a graphics chip, 0.9 GB for each training)
.venv/bin/python scripts/21_hide_and_seek.py 3 3

# Write the findings into this file
.venv/bin/python scripts/22_findings.py

# Would the main test invent a signal? And why are some dull readers a little off 50%?
.venv/bin/python scripts/12_false_alarms.py 15 3
.venv/bin/python scripts/18_dull_worlds.py 40 3
.venv/bin/python scripts/19_why_controls.py 3

# Prove what is finished: recomputes, checks and runs all tests
.venv/bin/python scripts/check_stages.py 1
.venv/bin/python scripts/check_stages.py 2 3 4 5 6
```

Scripts 04 to 13 are the pilot and the rehearsals from before the full runs. The top of each file says what it does.

`check_stages.py 2 3 3new 4open` was the check before the sealed half was opened. It can't pass any more, because it insists on a
sealed half that is still closed.

## How AI was used

Claude (Anthropic's Claude Code, model Claude Opus 5.6) wrote the code, ran the experiments, searched the literature
and drafted these documents, working from a brief written by the author. Separate Claude agents reviewed the main test
and its code several times and found serious flaws (see LOG.md). The author had a separate Claude chat review the
whole repo before the full runs. It showed that a "no" had been explained wrongly, and led to two more network types
(PLAN.md, section 13). The author chose the question and the rules, makes the decisions in DECISIONS.md, and writes
the paper's introduction.
