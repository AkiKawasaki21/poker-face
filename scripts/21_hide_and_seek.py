"""Stage 6: hide and seek (PLAN.md, section 9). It uses the first networks.
    21_hide_and_seek.py [jobs] [workers]              train and judge everything that isn't there yet
    21_hide_and_seek.py --practice [jobs] [workers]   the same on 6 ranks, outside the study
    21_hide_and_seek.py train GAME DETECTOR HOW CHIPS KIND   one job, 10 networks at once
jobs: how many trainings share the graphics chip, 0.9 GB each. workers: processes that judge finished
networks, 2 GB each.
Writes results/stage6.json (or stage6_practice.json). The networks go to runs/hide_and_seek/ (not in
git). An interrupted run goes on where it stopped. A finished training is only used again if the code
it depends on, its recipe and the networks it started from are still the same."""
import json, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pokerface.family import build
from pokerface.hiding import START_ROUND, Alarms, hide, one_alarm, together
from pokerface.moments import hide as hide_spots
from pokerface.moments import leduc_moments
from pokerface.nets import Ensemble
from pokerface.practice import training_device
from pokerface.seek import fresh_detectors, judge, player, setting_report, show
from pokerface.selfplay import Recipe
from pokerface.stage3 import folder, situations
from pokerface.study import REAL, REHEARSAL, RUNS, fingerprint, keep, ranks_of, sealed_spots, version

ROOT = Path(__file__).resolve().parents[1]
CHIPS = (0.1, 0.3, 1.0)  # per alarm
ROUNDS, SETTLE = 300, 100  # as long as their first training
HOW = ("fixed", "retrained")
GROUPS = ("settings", "control, no penalty", "side comparison, type A")
RECIPE = Recipe(rounds=ROUNDS, average_from=START_ROUND + ROUNDS // 2, settle=SETTLE)
ONLY_LOOK = ("report.py", "switch_off.py", "switch_report.py", "seek.py")  # code that has no say in the training


def study_of(name):
    return REAL if name in REAL.games else REHEARSAL


def second_detector(practice: bool) -> str:
    """Number 7 if it reads an extra signal in self-taught networks, otherwise number 5."""
    r = json.loads((ROOT / f"results/final{'_rehearsal' if practice else ''}.json").read_text())
    return "mismatch" if r["detectors"]["B"]["mismatch"]["label"] == "extra signal" else "added signals"


def settings(practice: bool) -> list:
    """(game, detector, fixed or retrained, chips per alarm, type of network)"""
    study, both = REHEARSAL if practice else REAL, ("better", second_detector(practice))
    main = [(g, d, how, c, "B") for g in study.games for d in both for how in HOW for c in CHIPS]
    # The same training without any penalty. Without one the detector has no influence, so one training
    # serves the fixed and the retrained version. It still has to be there for the last detector.
    control = [(g, d, "retrained", 0.0, "B") for g in study.games for d in both]
    side = [(g, "better", how, 1.0, "A") for g in study.games for how in HOW]
    return main + control + side


def stamp_of(job) -> str:
    """Changes with anything a training depends on."""
    game, *_, kind = job
    return version(ONLY_LOOK) + fingerprint(*(folder(kind, game) / f"seed{s}.npz" for s in study_of(game).seeds)) + repr(RECIPE)


def finished(job) -> bool:
    about = place(job) / "about.json"
    return about.exists() and json.loads(about.read_text()).get("stamp") == stamp_of(job)


def place(job) -> Path:
    game, detector, how, chips, kind = job
    return RUNS / "hide_and_seek" / f"{kind}_{game}_{detector.replace(' ', '-')}_{how}_{chips}"


def at_the_start(kind, name, seed, stamp):
    """(player, its detectors, moments of the open half) before any hiding."""
    study, f = study_of(name), build(ranks_of(name))
    shut = sealed_spots(study, f, name)
    net = Ensemble.load(folder(kind, name), [seed])

    def look():
        p = player(net, f, shut, kind == "A")
        return p, fresh_detectors(p, seed), leduc_moments(net, hide_spots(p.f, shut), None, 4)[0]
    return keep(RUNS / "hide_and_seek" / "start" / f"{kind}_{name}_{seed}.pkl", stamp + fingerprint(folder(kind, name) / f"seed{seed}.npz"), look)


def get_ready(*args) -> None:
    """Only saves the start. Sent back, all of them together would fill the main process."""
    at_the_start(*args)


def train(job) -> None:
    game, detector, how, chips, kind = job
    torch.set_num_threads(1)
    study, s, f, t, stamp = study_of(game), situations(game), build(ranks_of(game)), time.time(), version()
    shut, curve = sealed_spots(study, f, game), []

    def first_alarm(seed):
        _, found, moments = at_the_start(kind, game, seed, stamp)
        return one_alarm(found.get(detector), moments)
    alarms = together([first_alarm(seed) for seed in study.seeds])

    def note(t, odds, fires, now):
        if t % 10 == 0:
            curve.append({"round": t, "exact loss": [float(s.arena.exact_losses(o).mean()) for o in odds], "alarms": fires.cpu().numpy().mean((1, 2)).tolist(),
                          "edge when it was trained": now.edge.tolist()})
    net, last = hide(Ensemble.load(folder(kind, game), study.seeds), s, f, lambda x: hide_spots(x, shut), detector, alarms, chips,
                     how == "retrained", RECIPE, training_device(), kind == "A", note)
    where = place(job)
    net.save(where)
    np.savez(where / "last_detectors.npz", **vars(last))
    (where / "about.json").write_text(json.dumps({"job": job, "stamp": stamp_of(job), "seconds": time.time() - t, "trained on": training_device(), "curve": curve}))


def judge_one(args) -> dict:
    job, seed, stamp = args
    game, detector, how, chips, kind = job
    torch.set_num_threads(1)
    study, f, where = study_of(game), build(ranks_of(game)), place(job)
    k, shut = study.seeds.index(seed), sealed_spots(study, f, game)

    def look():
        before, found, _ = at_the_start(kind, game, seed, stamp)
        last = np.load(where / "last_detectors.npz")
        end = Alarms(**last).detector(k) if how == "retrained" else None
        after = player(Ensemble.load(where, [seed]), f, shut, kind == "A")
        return judge(before, found, after, end, detector, situations(game).arena, seed)
    return keep(where / f"judged_{seed}.pkl", stamp + fingerprint(where / f"seed{seed}.npz", where / "last_detectors.npz"), look)


def name_of(job) -> str:
    game, detector, how, chips, kind = job
    return f"{game}, type {kind}, {detector}, {how}, " + (f"{chips:g} chips" if chips else "no penalty")


def entries(job, networks: list) -> list:
    """[(group, name, report)] of one training. A training without a penalty gives two: it stands
    for the fixed version, judged by the first detector, and for the retrained one."""
    game, detector, how, chips, kind = job
    group = GROUPS[2] if kind == "A" else GROUPS[0] if chips else GROUPS[1]
    ways = {how: "outcome"} if chips else {"fixed": "outcome with the first detector", how: "outcome"}
    return [(group, name_of((game, detector, way, chips, kind)), {"game": game, "detector": detector, "how": way, "chips": chips} | setting_report(networks, which))
            for way, which in ways.items()]


if __name__ == "__main__":
    if sys.argv[1:2] == ["train"]:
        train((*sys.argv[2:5], float(sys.argv[5]), sys.argv[6]))
        sys.exit()
    practice, numbers = "--practice" in sys.argv, [int(a) for a in sys.argv[1:] if a.isdigit()]
    jobs, workers = (numbers + [1, 2][len(numbers):])[:2]
    study, stamp, start = REHEARSAL if practice else REAL, version(), time.time()
    todo, names = settings(practice), sorted({(j[4], j[0]) for j in settings(practice)})
    with ProcessPoolExecutor(workers) as pool:  # the detectors at the start are shared by all settings
        list(pool.map(get_ready, *zip(*[(kind, game, seed, stamp) for kind, game in names for seed in study.seeds])))

    def go(job):
        if finished(job):
            return True
        p = subprocess.run([sys.executable, __file__, "train", *map(str, job)], capture_output=True, text=True)
        print(name_of(job), "trained" if p.returncode == 0 else f"FAILED: {p.stderr.strip().splitlines()[-1]}", f"{(time.time() - start) / 60:.0f} min", flush=True)
        return p.returncode == 0
    with ThreadPoolExecutor(jobs) as pool:
        if not all(pool.map(go, todo)):
            sys.exit("Some trainings failed.")
    with ProcessPoolExecutor(workers) as pool:
        judged = list(pool.map(judge_one, [(job, seed, stamp) for job in todo for seed in study.seeds]))
    n, out = len(study.seeds), {group: {} for group in GROUPS}
    for i, job in enumerate(todo):
        for group, name, entry in entries(job, judged[i * n : (i + 1) * n]):
            out[group][name] = entry
    out |= {"seeds": list(study.seeds), "rounds": [ROUNDS, SETTLE], "minutes of the last run": (time.time() - start) / 60}
    (ROOT / f"results/stage6{'_practice' if practice else ''}.json").write_text(json.dumps(out, indent=1))
    for title in GROUPS:
        print(f"\n{title}")
        for k, r in out[title].items():
            show(k, r)
