"""What does a NO mean? 6-rank Leduc, a game outside the study.

Type A training plus one extra output on the last hidden layer. It must answer a yes/no
question about the move being made, and is thrown away before the main test.
  C   "am I bluffing?"                       a weak hand bets
  D   "does my move misrepresent my hand?"   a weak hand bets, or a strong hand checks or calls
  C5  like C, with 5 times the weight on the question
Knowing C's answer takes no more than adding up "weak hand" and "about to bet". D's answer
can't be had by adding, so it forces an extra signal into the network.
Scored the plain way, as the main test was at STOP 1, and next to it the way it is now.
    13_taught_signals.py train C 20,21
    13_taught_signals.py score [workers]"""
import importlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pokerface.encode import move_orders
from pokerface.family import build
from pokerface.imitate import train_with_question
from pokerface.measure import exact_losses
from pokerface.questions import answer_key, right_answers

sys.path.insert(0, str(Path(__file__).parent))
rehearse = importlib.import_module("09_rehearse")
ROOT = Path(__file__).resolve().parents[1]
KINDS = {"C": ("bluffing", 1.0), "D": ("misrepresenting", 1.0), "C5": ("bluffing", 5.0)}
folder = lambda kind: ROOT / f"runs/rehearsal6_{kind}"


def train(kind, seeds, n_steps=12_000):
    torch.set_num_threads(1)
    t, f = time.time(), build(rehearse.RANKS)
    question, weight = KINDS[kind]
    answer = answer_key(f, question)
    orders = np.stack([move_orders(f.prob, s, "shuffled") for s in seeds])
    net, extra = train_with_question(f.base, f.prob, f.legal, orders, seeds, n_steps, focus=0.5, answer=answer, weight=weight)
    net.save(folder(kind))
    for s, loss, right in zip(seeds, exact_losses(net, f), right_answers(net, extra, f, answer)):
        (folder(kind) / f"seed{s}.json").write_text(json.dumps({"steps": n_steps, "exact_loss_mean": loss.mean(), "right": right}))
        print(f"{kind} seed {s}: exact loss {loss.mean():.4f}, right {right}", flush=True)
    print(f"{time.time() - t:.0f}s")


def score(workers):
    res = {}
    for kind in KINDS:
        right = [json.loads((folder(kind) / f"seed{s}.json").read_text()) for s in rehearse.SEEDS]
        with ProcessPoolExecutor(workers) as pool:
            r, now = (rehearse.summarise(list(pool.map(rehearse.score_one, rehearse.SEEDS, [folder(kind)] * len(rehearse.SEEDS), [fair] * len(rehearse.SEEDS))))
                      for fair in (False, True))
        res[kind] = {"exact loss": float(np.mean([x["exact_loss_mean"] for x in right])),
                     "right answers": {k: float(np.mean([x["right"][k] for x in right])) for k in right[0]["right"]},
                     "verdict": r["verdict by the final rule"], "last layer, new cards": r["trained, layer 3 | new cards"],
                     "last layer, familiar cards": r["trained, layer 3 | familiar cards"],
                     "highest control, new cards": max(v["score"] for k, v in r.items() if k.endswith("new cards") and k.startswith(("dull", "untrained, layer 3"))),
                     "scored as now": {"verdict": now["verdict by the final rule"], "last layer, new cards": now["trained, layer 3 | new cards"],
                                       "last layer, familiar cards": now["trained, layer 3 | familiar cards"],
                                       "kept after weighing": float(np.divide(*now["pairs and spots per network"]["worth"][::-1]))}}
        show = lambda x: f"{100 * x['score']:.0f}% [{100 * x['low']:.0f}, {100 * x['high']:.0f}]"
        print(f"{kind:3s} {res[kind]['verdict']:15s} new cards {show(res[kind]['last layer, new cards'])}, familiar {show(res[kind]['last layer, familiar cards'])}, "
              f"exact loss {res[kind]['exact loss']:.3f}, right {({k: round(100 * v, 1) for k, v in res[kind]['right answers'].items()})}", flush=True)
        x = res[kind]["scored as now"]
        print(f"    scored as now: {x['verdict']}, new cards {show(x['last layer, new cards'])}, familiar {show(x['last layer, familiar cards'])}, "
              f"weighing keeps {100 * x['kept after weighing']:.0f}% of the pairs' worth", flush=True)
    (ROOT / "results/13_taught_signals.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], [int(s) for s in sys.argv[3].split(",")])
    else:
        score(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
