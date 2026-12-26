"""THE FINAL TEST: the main question and the detectors, judged on the sealed half.

    final_test.py --rehearse [workers]                 6-rank Leduc and 5-sided dice, outside the study
    final_test.py --open-the-sealed-half [workers]     the real thing, once, after the author's OK

One run measures two sets of networks. The new ones, trained after the rules were frozen, give the
answer. The first ones are reported next to it, and the result starts by saying whether they agree.

The real run refuses if it has already been done, if anything is uncommitted or unpushed, if the
open half or the rehearsal hasn't been done, or if a new network is missing or was trained before
the rules were frozen. Its result is committed whatever it says. If the drive drops out, start it
again: finished networks are kept, and nothing is shown before all of them are done."""
import json, sys, time
from pathlib import Path

from pokerface.frozen import birth, changed, git, unpushed
from pokerface.report import show, summarise
from pokerface.stage3 import folder
from pokerface.study import REAL, REHEARSAL, run

ROOT = Path(__file__).resolve().parents[1]
RESULT = {True: ROOT / "results/final.json", False: ROOT / "results/final_rehearsal.json"}


def refuse_unless_ready():
    if RESULT[True].exists():
        sys.exit("The final test has already been run. It runs once.")
    if not (RESULT[False].exists() and (ROOT / "results/stage4_open.json").exists()):
        sys.exit("First the open half (scripts/16_open_half.py) and the rehearsal (--rehearse).")
    rehearsed = json.loads(RESULT[False].read_text())
    if "answer" not in rehearsed or changed(rehearsed["commit"]):
        sys.exit("The rehearsal was done with another version of this test. Rehearse this one first.")
    if unpushed():
        sys.exit(unpushed())
    for kind, name in REAL.new_jobs:
        for seed in REAL.new_seeds:
            if not (folder(kind, name) / f"seed{seed}.npz").exists():
                sys.exit(f"New network {seed} of type {kind} on {name} is missing (scripts/15_networks.py new).")
            commit = birth(folder(kind, name), seed)["commit"]
            if not commit or changed(commit):
                sys.exit(f"Frozen rules have changed since new network {seed} of type {kind} on {name} was trained: {changed(commit) if commit else 'no commit on record'}")


if __name__ == "__main__":
    what, workers = sys.argv[1] if len(sys.argv) > 1 else "", int(sys.argv[2]) if len(sys.argv) > 2 else 3
    if what not in ("--rehearse", "--open-the-sealed-half"):
        sys.exit(__doc__)
    real = what == "--open-the-sealed-half"
    if real:
        refuse_unless_ready()
    started, study = time.time(), REAL if real else REHEARSAL
    result = summarise(study, "final", run(study, "final", workers))
    result |= {"started": started, "commit": git("rev-parse", "HEAD"), "minutes": (time.time() - started) / 60}
    RESULT[real].write_text(json.dumps(result, indent=1))
    show(result)
    print(f"\n{'FINAL TEST' if real else 'Rehearsal'} finished in {result['minutes']:.0f} minutes")
