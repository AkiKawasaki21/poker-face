"""The rules of the final test were frozen before the networks that give the answer existed.

Freezing means: committed and pushed. Every new network remembers the commit it was trained
under. The final test refuses to run if the test's code, the sealed list or the rules in PLAN.md
(sections 1 to 12) have changed since then."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ("pokerface", "scripts/final_test.py", "sealed.json")


def git(*args, root: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()


def unpushed(root: Path = ROOT) -> str:
    """Why the current state isn't on record, or nothing if it is."""
    if git("status", "--porcelain", root=root):
        return "There are uncommitted changes. Commit them first, so that the rules are on record."
    if git("rev-parse", "HEAD", root=root) != git("rev-parse", "@{u}", root=root):
        return "The last commit isn't on GitHub yet. Push it first."
    return ""


def rules(commit: str, root: Path = ROOT) -> str:
    """Sections 1 to 12 of PLAN.md at that commit."""
    return git("show", f"{commit}:PLAN.md", root=root).split("\n## 13.")[0].strip()


def changed(since: str, until: str = "HEAD", root: Path = ROOT) -> list:
    """What changed between two commits although it was frozen."""
    files = git("diff", "--name-only", since, until, "--", *CODE, root=root).splitlines()
    return files + (["PLAN.md, sections 1 to 12"] if rules(since, root) != rules(until, root) else [])


def birth(folder: Path, seed: int) -> dict:
    """When a network was trained and under which commit."""
    about = json.loads((folder / f"seed{seed}.json").read_text())
    return {k: about.get(k) for k in ("commit", "started")}
