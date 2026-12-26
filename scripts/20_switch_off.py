"""Stage 5: switch the signal off and see whether the bluffs change (PLAN.md, section 8, and
section 13, items 18 to 20). It uses the first networks, types A and B.
    20_switch_off.py [workers]              writes results/stage5.json
    20_switch_off.py --practice [workers]   the same on 6 ranks, outside the study: results/stage5_practice.json
Finished networks are kept in runs/, so an interrupted run can go on."""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from pokerface.family import build
from pokerface.moments import hide
from pokerface.stage3 import folder, situations
from pokerface.study import REAL, REHEARSAL, RUNS, fingerprint, keep, load, ranks_of, sealed_spots, version
from pokerface.switch_off import quiet_perfect_play, switch_off
from pokerface.switch_report import kind_report, show

ROOT = Path(__file__).resolve().parents[1]
KINDS = ("A", "B")


def one(job) -> dict | None:
    study, kind, name, seed, stamp = job
    torch.set_num_threads(1)
    where = RUNS / "measured" / f"{'real' if study.real else 'rehearsal'}_switched_off" / f"{kind}_{name}_{seed}.pkl"

    def measure():
        net, _, f = load(kind, name, seed)
        shut = sealed_spots(study, build(ranks_of(name)), name)
        return switch_off(net, f, situations(name).arena, shut, hide(f, shut), seed)
    return keep(where, stamp + fingerprint(folder(kind, name) / f"seed{seed}.npz"), measure)


if __name__ == "__main__":
    practice, numbers = "--practice" in sys.argv, [int(a) for a in sys.argv[1:] if a.isdigit()]
    study, start, stamp = REHEARSAL if practice else REAL, time.time(), version()
    jobs = [(study, kind, name, seed, stamp) for seed in study.seeds for kind in KINDS for name in study.games]
    with ProcessPoolExecutor(numbers[0] if numbers else 3) as pool:
        done = list(pool.map(one, jobs))
    found = {kind: [[x for x, j in zip(done, jobs) if j[1:3] == (kind, name)] for name in study.games] for kind in KINDS}
    out = {kind: kind_report(games) for kind, games in found.items()}
    for name in study.games:
        fine, quiet = quiet_perfect_play(build(ranks_of(name)), situations(name).arena)
        out[f"perfect play in {name}"] = {"exact loss": fine, "exact loss if every bluff becomes its best quiet move": quiet}
    out |= {"games": list(study.games), "seeds": list(study.seeds), "minutes": (time.time() - start) / 60}
    (ROOT / f"results/stage5{'_practice' if practice else ''}.json").write_text(json.dumps(out, indent=1))
    for kind in KINDS:
        show(kind, out[kind], "last layer")
        for name, r in out[kind]["side report"].items():
            show(kind, r, f"{name} (side report, never decides)")
    for name in study.games:
        print(f"\nPerfect play in {name} loses {out[f'perfect play in {name}']['exact loss']:.4f}, and {out[f'perfect play in {name}']['exact loss if every bluff becomes its best quiet move']:.3f} if every bluff becomes its best quiet move")
