"""Stage 3: train and score every network of the study.
    15_networks.py train KIND NAME 0,1,2    one job, e.g. train B leduc8 0,1,2
    15_networks.py all [workers]            every network of the study that isn't there yet
    15_networks.py rehearsal [workers]      the same for the rehearsal games
    15_networks.py report                   results/stage3.json
    15_networks.py new [workers]            the 40 new networks that give the answer, types A and B again.
                                            Refuses unless the rules are committed and pushed
    15_networks.py new-report               results/new_networks.json: their exact loss, and nothing else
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
from pokerface.frozen import birth, changed, git, unpushed
from pokerface.practice import training_device
from pokerface.selfplay import Recipe
from pokerface.stage3 import PLAYS, QUESTION, SEEDS, TARGET, folder, loss_in, losses, ranks_of, situations, steps_for, train
from pokerface.study import REAL, REHEARSAL

ROOT = Path(__file__).resolve().parents[1]


def one(kind, name, seeds, steps=None):
    torch.set_num_threads(1)
    if set(seeds) & set(REAL.new_seeds) and unpushed():
        sys.exit(unpushed())
    commit = git("rev-parse", "HEAD")  # the rules this network was trained under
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
        about = {"recipe": asdict(Recipe()) if kind == "B" else {"steps": steps}, "seconds": seconds, "trained on": training_device(), "commit": commit, "started": t,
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


def new_report():
    """The exact loss of the new networks. Nothing else about them is looked at before the final test."""
    out = {}
    for kind, name in REAL.new_jobs:
        about = [json.loads((folder(kind, name) / f"seed{s}.json").read_text()) for s in REAL.new_seeds]
        loss, births = [a["exact loss"][name] for a in about], [birth(folder(kind, name), s) for s in REAL.new_seeds]
        since = sorted({b["commit"] for b in births})
        out[f"{kind}, {name}"] = {"seeds": list(REAL.new_seeds), "exact loss": loss, "median exact loss": float(np.median(loss)), "target": TARGET[kind],
                                  "trained under commits": since, "started": min(b["started"] for b in births)}
        print(f"new {kind}, {name}: median exact loss {np.median(loss):.4f}  worst {max(loss):.4f}  target {TARGET[kind]}  rules changed since: {[changed(c) for c in since]}")
    (ROOT / "results/new_networks.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "train":
        one(sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4].split(",")], int(sys.argv[5]) if len(sys.argv) > 5 else None)
    elif what in ("all", "rehearsal", "new"):
        jobs = {"all": lambda: missing([(k, n) for k, names in PLAYS.items() for n in names], SEEDS),
                "rehearsal": lambda: missing(REHEARSAL.jobs, REHEARSAL.seeds) + missing(REHEARSAL.new_jobs, REHEARSAL.new_seeds),
                "new": lambda: missing(REAL.new_jobs, REAL.new_seeds)}[what]()
        if what == "new" and unpushed():
            sys.exit(unpushed())
        sys.exit(everything(jobs, int(sys.argv[2]) if len(sys.argv) > 2 else 1) > 0)
    elif what == "new-report":
        new_report()
    else:
        report()
