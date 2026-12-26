"""What in this repository points to a person: in its files, in the PDF, and in the whole history, which
becomes public together with the files. RELEASE.md has to name every kind that is found (stage7/checks.py)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWN = ("RELEASE.md", "stage7/personal.py", "stage7/checks.py", "tests/test_personal.py")  # they talk about these things, so they don't count
# kind: (what it looks like, the words by which RELEASE.md has to name it). The last three should not be there at all:
# RELEASE.md says so, and their words only fit a table line that admits a find.
LOOK = {
    "name": (r"Vujosevic", "Aleksa Vujosevic"),
    "university": (r"Long Island University", "Long Island University"),
    "GitHub account": (r"AkiKawasaki21", "AkiKawasaki21"),
    "number of the GitHub account": (r"\b\d{6,9}\+\w+@users\.noreply\.github\.com", "81391218"),
    "days, hours and time zone of the work": (r"(?m)^Date: .* [+-]\d{4}$", "time zone"),
    "the computer": (r"(?i)\blaptop\b|macbook|\bMac's\b|\bbattery\b", "laptop"),
    "answers at the stops": (r"\*\*Your answer", "DECISIONS.md"),
    "mail provider": (r"(?i)\bgmail\b", "Gmail"),
    "folders on the computer": (r"/Users/\w+|/Volumes/\w+|/home/\w+|C:\\\\Users", "Found: folders"),
    "phone number or street": (r"\(\d{3}\) \d{3}-\d{4}|\+1[ -]\d{3}[ -]\d{3}[ -]\d{4}|\b\d{2,5} [A-Z][a-z]+ (?:Street|Avenue|Ave|Road|Blvd)\b", "Found: phone or street"),
    "password or key": (r"\bsk-[\w-]{20,}|\bgh[pousr]_\w{30,}|\bAKIA[0-9A-Z]{16}\b|\bAIza[\w-]{35}|\bxox[baprs]-[\w-]{10,}|\beyJ[\w-]{20,}\.[\w-]{20,}\.|-----BEGIN [A-Z ]*PRIVATE KEY"
                        r"|(?i:api[_-]?key|passw(?:or)?d|secret|access[_-]?token)[\"']?\s*[:=]\s*[\"'][^\"'\s]{8,}[\"']", "Found: password or key"),
}
KINDS = {kind: words for kind, (_, words) in LOOK.items()}
ADDRESS = r"\b[\w][\w.+-]*@[\w-]+(?:\.[\w-]+)*\.[a-zA-Z]{2,}\b"
NOBODY = r"@(?:[\w-]+\.)*example\.(?:com|org|net)$"  # reserved for examples, can't belong to anyone


def git(root: Path, *args) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True).stdout.decode("utf-8", "replace")


def everything(root: Path = ROOT) -> str:
    """All files as they are now, then every commit with its people, date, message and changes, in every branch."""
    skip = [f":!{name}" for name in OWN]
    names = [n for n in git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0") if n and n not in OWN]
    now = [(root / n).read_bytes().decode("latin-1" if n.endswith(".pdf") else "utf-8", "replace") for n in names if (root / n).is_file()]
    then = git(root, "log", "--all", "-p", "--no-color", "--date=iso", "--format=%an <%ae>%n%cn <%ce>%nDate: %ad%n%B", "--", ".", *skip)
    return "\n".join([*names, *now, then])


def found(root: Path = ROOT) -> set:
    text = everything(root)
    return {kind for kind, (looks, _) in LOOK.items() if re.search(looks, text)}


def addresses(root: Path = ROOT) -> set:
    """Every e-mail address in the files and the history. The people of every commit count, too."""
    people = git(root, "log", "--all", "--format=%ae%n%ce")
    return {a for a in re.findall(ADDRESS, everything(root) + "\n" + people) if not re.search(NOBODY, a)}
