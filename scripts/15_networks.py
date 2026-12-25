"""Stage 3: train and score every network of the study.
    15_networks.py train KIND NAME 0,1,2    one job, e.g. train B leduc8 0,1,2
    15_networks.py all [workers]            every network of the study that isn't there yet
    15_networks.py rehearsal [workers]      the same for the rehearsal games
    15_networks.py report                   results/stage3.json
Networks go to runs/stage3/KIND/NAME (not in git). They train on the Mac's graphics chip if there
is one (PF_DEVICE=cpu overrules that), all seeds of a game together. The training data depends
only on the seed, but the two kinds of chip round differently, so they give different networks."""
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from pokerface import questions
from pokerface.family import build
from pokerface.practice import training_device
from pokerface.selfplay import Recipe
from pokerface.stage3 import PLAYS, QUESTION, SEEDS, TARGET, folder, loss_in, losses, ranks_of, situations, steps_for, train
from pokerface.study import REHEARSAL

ROOT = Path(__file__).resolve().parents[1]


def one(kind, name, seeds, steps=None):
    torch.set_num_threads(1)
    t, s, where = time.time(), situations(name), folder(kind, name)
    steps = steps or steps_for(name)
    net, extra = train(kind, name, seeds, steps)
    seconds = (time.time() - t) / len(seeds)
    right = [None] * len(seeds)
    if extra is not None:
        f = build(ranks_of(name))
        right = questions.right_answers(net, extra, f, questions.answer_key(f, QUESTION[kind]))
    net.save(where)
    for seed, loss, r in zip(seeds, losses(net, s), right):
        about = {"recipe": asdict(Recipe()) if kind == "B" else {"steps": steps}, "seconds": seconds, "trained on": training_device(),
                 "exact loss": {g: loss_in(name, loss, g) for g in name.split("+")}, "exact loss per stake": loss.tolist()}
        (where / f"seed{seed}.json").write_text(json.dumps(about | ({"right answers": r} if r else {})))
        print(kind, name, f"seed {seed}: exact loss", {g: round(v, 4) for g, v in about["exact loss"].items()}, r or "", f"{seconds:.0f}s", flush=True)


def missing(networks, seeds):
    todo = [(kind, name, [s for s in seeds if not (folder(kind, name) / f"seed{s}.json").exists()]) for kind, name in networks]
    return [j for j in todo if j[2]]


def everything(jobs, workers):
    def go(job):
        kind, name, seeds = job
        p = subprocess.run([sys.executable, __file__, "train", kind, name, ",".join(map(str, seeds))], capture_output=True, text=True)
        print(p.stdout.strip() if p.returncode == 0 else f"FAILED {job}: {p.stderr.strip().splitlines()[-1]}", flush=True)
        return p.returncode
    with ThreadPoolExecutor(workers) as pool:
        bad = sum(map(bool, pool.map(go, jobs)))
    print(f"{bad} jobs failed" if bad else "all networks trained")
    return bad


def report():
    out, more = {}, {}
    for kind, names in PLAYS.items():
        for name in names:
            about = [json.loads((folder(kind, name) / f"seed{s}.json").read_text()) for s in SEEDS]
            for g in name.split("+"):
                loss = [a["exact loss"][g] for a in about]
                out.setdefault(kind, {})[g] = loss
                more[f"{kind}, {g}"] = {"median exact loss": float(np.median(loss)), "worst": max(loss), "target": TARGET[kind],
                                        "seconds per network": float(np.mean([a["seconds"] for a in about]))}
                if "right answers" in about[0]:
                    more[f"{kind}, {g}"]["right answers"] = {k: float(np.mean([a["right answers"][k] for a in about])) for k in about[0]["right answers"]}
                r = more[f"{kind}, {g}"]
                print(f"{kind:5s}{g:11s} median exact loss {r['median exact loss']:.4f}  worst {r['worst']:.4f}  target {r['target']}  {r['seconds per network']:.0f}s each", r.get("right answers", ""))
    for g in PLAYS["A"]:
        s = situations(g)
        more[f"random play, {g}"] = {"exact loss": float(s.arena.exact_losses(s.legal / s.legal.sum(1, keepdims=True)).mean())}
        print(f"random play loses {more[f'random play, {g}']['exact loss']:.3f} in {g}")
    (ROOT / "results/stage3.json").write_text(json.dumps(out | {"summary": more}, indent=1))


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "train":
        one(sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4].split(",")], int(sys.argv[5]) if len(sys.argv) > 5 else None)
    elif what in ("all", "rehearsal"):
        jobs = missing([(k, n) for k, names in PLAYS.items() for n in names], SEEDS) if what == "all" else missing(REHEARSAL.jobs, REHEARSAL.seeds)
        sys.exit(everything(jobs, int(sys.argv[2]) if len(sys.argv) > 2 else 1) > 0)
    else:
        report()
