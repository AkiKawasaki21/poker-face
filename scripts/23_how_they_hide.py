"""How do the networks hide? A side report on stage 6 (PLAN.md, section 13, item 28). It trains nothing
new, looks at the finished networks and changes no verdict.
    23_how_they_hide.py [workers]   writes results/how_they_hide.json and .txt, up to 2 GB per worker
Finished networks are kept in runs/, so an interrupted run can go on."""
import importlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent)]
hide_and_seek = importlib.import_module("21_hide_and_seek")

from pokerface.encode import with_private
from pokerface.family import build
from pokerface.final import MAIN, N_U, alarms
from pokerface.hiding import Alarms
from pokerface.imitate import grid
from pokerface.measure import look_inside, usable_hands
from pokerface.mismatch import make_pairs
from pokerface.moments import LOOKS
from pokerface.moments import hide as hide_spots
from pokerface.detectors import fit_readers
from pokerface.nets import Ensemble, run
from pokerface.seek import edge, player, rates, sealed_moments
from pokerface.stage3 import folder
from pokerface.study import RUNS, fingerprint, keep, ranks_of, sealed_spots, version
from pokerface.switch_off import LAYERS, moments_of
from stage7 import how_hidden

ROOT = Path(__file__).resolve().parents[1]
STAGE6 = json.loads((ROOT / "results/stage6.json").read_text())


def ways(job) -> tuple:
    """The training without a penalty stands for both versions, as in stage 6."""
    return (job[2],) if job[3] else ("fixed", "retrained")


def entry(job, way) -> tuple:
    """(name, its place in stage6.json)"""
    game, detector, _, chips, kind = job
    name = hide_and_seek.name_of((game, detector, way, chips, kind))
    return name, next(STAGE6[g][name] for g in hide_and_seek.GROUPS if name in STAGE6[g])


def fresh_reader(p, m, shut, detector):
    """The same kind of detector, trained on the finished network with the full recipe of stage 4."""
    if detector == "better":
        return fit_readers(m, None, None, ("better",))["better"]
    f = hide_spots(p.f, shut)
    rows, h = usable_hands(p.net, f, N_U)
    pairs = make_pairs(h)
    cells = look_inside(p.net, f, rows, h, pairs, lambda who, x, bet, logits, acts: {MAIN: acts[-1]}, average=False)[MAIN]
    return fit_readers(m, pairs, cells, ())["mismatch"]


def same_inputs(net, f, m) -> np.ndarray:
    """What this network has inside at exactly the moments m."""
    u = np.tile(grid(LOOKS), len(m) // LOOKS)
    return run(net, with_private(f.base[m.row], u), f.legal[m.row])[2][-1][0]


def look(job, seed) -> dict:
    game, detector, how, chips, kind = job
    f, study, where = build(ranks_of(game)), hide_and_seek.study_of(game), hide_and_seek.place(job)
    shut = sealed_spots(study, f, game)
    before, found, opened = hide_and_seek.at_the_start(kind, game, seed, version())
    after, first, out = player(Ensemble.load(where, [seed]), f, shut, kind == "A"), found[detector], {}
    start, end = sealed_moments(before), sealed_moments(after)
    learned = moments_of(after.net, hide_spots(after.f, shut), LAYERS[MAIN])
    fresh, count = fresh_reader(after, learned, shut, detector), lambda d, m: alarms(d, m.X, m, shut)
    size, then, now = float(np.std(opened.X @ first.score.w)), same_inputs(before.net, before.f, start), same_inputs(after.net, before.f, start)
    if not np.array_equal(then, start.X):
        raise RuntimeError("these are not the same moments")
    unit, change = first.score.w / np.linalg.norm(first.score.w), now.mean(0) - then.mean(0)
    for way in ways(job):
        d = first if way == "fixed" else Alarms(**np.load(where / "last_detectors.npz")).detector(study.seeds.index(seed))
        said = entry(job, way)[1]["networks"][study.seeds.index(seed)]["edges"]
        again = {"start": count(first, start), "end": count(d, end)}
        if any(abs(edge(rates(c.sum(0))) - said["first detector at the end" if (k, way) == ("end", "fixed") else k]) > 1e-12 for k, c in again.items()):
            raise RuntimeError(f"{job}, seed {seed}: these are not the numbers of stage 6")
        out[way] = {"start order": how_hidden.order_table(first.score, start, shut), "end order": how_hidden.order_table(d.score, end, shut),
                    "start": again["start"], "old level": again["end"], "new level": count(how_hidden.new_level(d, learned), end),
                    "change": how_hidden.change_inside(first.score.w, then, now, start.spot, shut, size),
                    "gap": [how_hidden.gap(first.score, start, size), how_hidden.gap(first.score, end, size)],
                    "follows": float(np.corrcoef(d.score(end.X, end.raised), fresh(end.X, end.raised))[0, 1]),
                    "along": float((change @ unit) ** 2 / (change @ change)), "silent units": [float((x <= 0).all(0).mean()) for x in (then, now)],
                    "picture": [how_hidden.picture(first, start, size), how_hidden.picture(d, end, size)]}
    return out


def one(args) -> dict:
    job, seed, stamp = args
    torch.set_num_threads(1)
    where = hide_and_seek.place(job)
    return keep(RUNS / "how_they_hide" / f"{where.name}_{seed}.pkl", stamp + fingerprint(where / f"seed{seed}.npz", where / "last_detectors.npz", folder(job[4], job[0]) / f"seed{seed}.npz"),
                lambda: look(job, seed))


def show(name: str, r: dict) -> None:
    pc, num = (lambda x: f"{100 * x['score']:.0f}% [{100 * x['low']:.0f}, {100 * x['high']:.0f}]"), (lambda x: f"{x['score']:+.1f} [{x['low']:+.1f}, {x['high']:+.1f}]")
    print(f"{name:48s} order {pc(r['ranking at the start'])} -> {pc(r['ranking at the end'])}{', still ranks' if r['still ranks'] else ''}   fair score {pc(r['fair score at the start'])} -> old level {pc(r['old level'])}, "
          f"new level {pc(r['new level'])}, fresh {pc(r['fresh detector'])}   edge back {100 * r['edge back']:.0f}%{', works again' if r['works again'] else ''}   score moved {num(r['shift of the score'])}, "
          f"the same for every move {pc(r['the same for every move'])}, from units that raise it {num(r['from units that raise the score'])}, lower it {num(r['from units that lower it'])}   "
          f"gap {r['gap between bluffs and the rest']['start']['score']:.2f} -> {num(r['gap between bluffs and the rest']['end'])}   fresh follows old {r['a fresh detector follows the old one']['score']:.2f}   along {100 * r['along the detector']['score']:.0f}%")


if __name__ == "__main__":
    t, stamp = time.time(), version() + fingerprint(ROOT / "stage7/how_hidden.py", Path(__file__))
    jobs, seeds = hide_and_seek.settings(False), hide_and_seek.REAL.seeds
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        done = list(pool.map(one, [(job, seed, stamp) for job in jobs for seed in seeds]))
    out = {}
    for i, job in enumerate(jobs):
        for way in ways(job):
            nets, (name, old), (game, detector, _, chips, kind) = [n[way] for n in done[i * len(seeds) : (i + 1) * len(seeds)]], entry(job, way), job
            r = how_hidden.report(nets)
            alone = lambda x: how_hidden.middle_with_interval(np.tile(np.asarray(x, float), (1 + how_hidden.REPS, 1)))
            out[name] = {"type": kind, "game": game, "detector": detector, "how": way, "chips": chips} | r | {
                "fresh detector": old["intervals"]["fair score"]["fresh"], "along the detector": alone([n["along"] for n in nets]),
                "units that are always silent": {k: alone([n["silent units"][j] for n in nets]) for j, k in enumerate(("start", "end"))},
                "picture": {k: np.sum([n["picture"][j] for n in nets], 0).tolist() for j, k in enumerate(("start", "end"))}}
    result = {"settings": out, "seeds": list(seeds), "bins": how_hidden.BINS.tolist(), "groups": ["bluffs", "strong raises", "honest moves with the same cards"], "minutes": (time.time() - t) / 60}
    (ROOT / "results/how_they_hide.json").write_text(json.dumps(result, indent=1))
    for name, r in out.items():
        show(name, r)
