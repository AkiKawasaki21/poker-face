"""THE FINAL TEST: the main question and the detectors, judged on the sealed half.

    final_test.py --rehearse [workers]                 6-rank Leduc and 5-sided dice, outside the study
    final_test.py --open-the-sealed-half [workers]     the real thing, once, after the author's OK

The real run refuses if it has already been done or if anything is uncommitted or unpushed.
Its result is committed whatever it says. If the drive drops out, start it again: finished
networks are kept, and nothing is shown before all of them are done."""
import hashlib, json, subprocess, sys, time
from pathlib import Path

from pokerface.report import show, summarise
from pokerface.study import REAL, REHEARSAL, run

ROOT = Path(__file__).resolve().parents[1]
RESULT = {True: ROOT / "results/final.json", False: ROOT / "results/final_rehearsal.json"}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def code_version():
    """Changes when any code changes, so that old partial results are never mixed with new ones."""
    files = sorted((ROOT / "pokerface").glob("*.py"))
    return hashlib.sha256(b"".join(f.name.encode() + f.read_bytes() for f in files)).hexdigest()


def refuse_unless_ready():
    if RESULT[True].exists():
        sys.exit("The final test has already been run. It runs once.")
    if git("status", "--porcelain"):
        sys.exit("There are uncommitted changes. Commit them first, so that the rules are on record.")
    if git("rev-parse", "HEAD") != git("rev-parse", "@{u}"):
        sys.exit("The last commit isn't on GitHub yet. Push it first.")


if __name__ == "__main__":
    what, workers = sys.argv[1] if len(sys.argv) > 1 else "", int(sys.argv[2]) if len(sys.argv) > 2 else 3
    if what not in ("--rehearse", "--open-the-sealed-half"):
        sys.exit(__doc__)
    real = what == "--open-the-sealed-half"
    if real:
        refuse_unless_ready()
    started, study = time.time(), REAL if real else REHEARSAL
    result = summarise(study, "final", run(study, "final", workers, code_version()))
    result |= {"started": started, "commit": git("rev-parse", "HEAD"), "minutes": (time.time() - started) / 60}
    RESULT[real].write_text(json.dumps(result, indent=1))
    show(result)
    print(f"\n{'FINAL TEST' if real else 'Rehearsal'} finished in {result['minutes']:.0f} minutes")
