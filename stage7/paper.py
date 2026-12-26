"""Build the paper: numbers from results/, the list of works from their sources, the PDF with Typst."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

from pypdf import PdfReader

from . import numbers as from_results
from .sources import opened

ROOT = Path(__file__).resolve().parents[1]
FOLDER, TYPST = ROOT / "paper", ROOT / ".tools/typst/typst"
SOURCE, INTRODUCTION, NUMBERS, WORKS = FOLDER / "paper.typ", FOLDER / "introduction.typ", FOLDER / "numbers.json", FOLDER / "references.yml"
PDF, PICTURE = ROOT / "site/paper.pdf", FOLDER / "how_they_hide.svg"
# What is not running text: comments, numbers that a script fills in, citations, labels, imports and layout lines.
NOT_TEXT = r'^\s*//.*?$|CC BY 4\.0|#[nw]\("[^"]*"\)|@[\w:-]+|<[\w:-]+>|^#(?:import|include|show|set|let)\b.*?$|#v\([^)]*\)|#h\([^)]*\)|#link\("[^"]*"\)|columns: \([^)]*\)'


def typst(*args) -> None:
    r = subprocess.run([str(TYPST), *map(str, args), "--root", str(FOLDER), "--ignore-system-fonts"], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr.strip())


def typst_version() -> str:
    return subprocess.run([str(TYPST), "--version"], capture_output=True, text=True).stdout.strip()


def build(out: Path, introduction: int | None = None) -> Path:
    """The paper as a PDF. introduction: instead of the bullet points, this many words of filler."""
    typst("compile", SOURCE, out, "--creation-timestamp", "0", *(("--input", f"introduction={introduction}") if introduction else ()))
    return out


def pages(pdf: Path) -> int:
    return len(PdfReader(pdf).pages)


def pdf_text(pdf: Path) -> str:
    return "\n".join(p.extract_text() for p in PdfReader(pdf).pages)


def same_as_source() -> bool:
    with tempfile.TemporaryDirectory() as d:
        return pdf_text(build(Path(d) / "again.pdf")) == pdf_text(PDF) and _picture(Path(d) / "again.svg").read_text() == PICTURE.read_text()


def _picture(out: Path) -> Path:
    """The picture for README.md, the same one as in the paper."""
    typst("compile", FOLDER / "picture.typ", out, "--format", "svg", "--creation-timestamp", "0")
    return out


def numbers() -> dict:
    return json.loads(NUMBERS.read_text())["text"]


def _dump() -> str:
    return json.dumps(from_results.everything(), indent=1, ensure_ascii=False)


def numbers_up_to_date() -> bool:
    return NUMBERS.read_text() == _dump()


def cited() -> set:
    return set(re.findall(r"@([a-z]+\d{4})", re.sub(r"^\s*//.*?$", "", SOURCE.read_text() + INTRODUCTION.read_text(), flags=re.M)))


def _entry(key: str, w: dict) -> str:
    """One work in the format Typst reads, with nothing but what was found at the source."""
    quote = lambda t: json.dumps(t, ensure_ascii=False)
    lines = [f"{key}:", "  type: Article", f"  title: {{ value: {quote(w['title'].replace('~', ' '))}, verbatim: true }}", f"  author: [{', '.join(quote(a) for a in w['authors'])}]", f"  date: {w['year']}"]
    if "arxiv.org" in w["url"]:
        lines += ["  parent:", "    type: Periodical", f"    title: {quote('arXiv:' + w['url'].rsplit('/', 1)[1])}"]
    elif "journal" in w:
        lines += [f"  serial-number:", f"    doi: {quote(w['url'].split('doi.org/')[1])}", "  parent:", "    type: Periodical", f"    title: {quote(w['journal'])}"]
    else:
        lines += [f"  url: {quote(w['url'])}", "  parent:", "    type: Blog", f"    title: {quote(re.sub(r'^www[.]', '', w['url'].split('/')[2]))}"]
    return "\n".join(lines)


def references() -> dict:
    """{key: {title, year}} as they stand in the list of works."""
    out, text = {}, WORKS.read_text()
    for block in re.split(r"\n(?=[a-z]+\d{4}:)", text):
        key = re.match(r"([a-z]+\d{4}):", block)
        if key:
            out[key[1]] = {"title": json.loads(re.search(r"title: \{ value: (\".*?\"), verbatim", block)[1]), "year": int(re.search(r"date: (\d+)", block)[1])}
    return out


def write_all() -> None:
    """Numbers, list of works, PDF and picture."""
    NUMBERS.write_text(_dump())
    have = opened()
    WORKS.write_text("# Written by scripts/25_paper.py from paper/opened.json\n" + "\n".join(_entry(k, have[k]) for k in sorted(cited())) + "\n")
    PDF.parent.mkdir(exist_ok=True)
    build(PDF)
    _picture(PICTURE)
