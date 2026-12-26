"""Open every cited work at its source. Title, authors and year come from there, never from memory.

paper/works.json says where each work lives and, in our own words, what it says and what we use it
for. The saved pages stay in .cache/sources/ (not in git, they belong to their authors)."""

from __future__ import annotations

import hashlib
import html
import json
import re
import subprocess
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER, KEPT = ROOT / "paper", ROOT / ".cache/sources"
AGENT = "Mozilla/5.0 (reads sources for a paper)"
PAUSE = 3.0  # seconds between two requests, as arXiv asks
SHORTEST = 5000  # letters. A full text below this is an error page


def fetch(url: str) -> bytes:
    """The page behind an address. Raises if the server doesn't deliver it."""
    time.sleep(PAUSE)
    r = subprocess.run(["curl", "-sL", "--fail", "-m", "60", "-A", AGENT, url], capture_output=True)
    if r.returncode or not r.stdout:
        raise OSError(f"{url}: curl error {r.returncode}")
    return r.stdout


def text_of(page: bytes) -> str:
    """The words of a web page, with formulas in their written form."""
    t = page.decode("utf-8", "replace")
    t = re.sub(r"<(script|style|svg|nav|header|footer)\b.*?</\1>", " ", t, flags=re.S | re.I)
    t = re.sub(r"<math\b[^>]*\balttext=\"([^\"]*)\".*?</math>", r" \1 ", t, flags=re.S)
    t = re.sub(r"</(p|div|h\d|li|tr|section|figcaption)>|<br\s*/?>", "\n", t, flags=re.I)
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    return re.sub(r"\n\s*\n+", "\n", re.sub(r"[ \t\r\f\v\xa0]+", " ", t)).strip()


def pdf_words(page: bytes, at: Path) -> str:
    from pypdf import PdfReader
    at.write_bytes(page)
    return "\n".join(p.extract_text() for p in PdfReader(at).pages)


def meta(page: bytes, name: str) -> list:
    t = page.decode("utf-8", "replace")
    found = re.findall(rf"""<meta[^>]+(?:name|property)=["']{re.escape(name)}["'][^>]*content="([^"]*)\"""", t) or re.findall(rf"""<meta[^>]+content="([^"]*)"[^>]*(?:name|property)=["']{re.escape(name)}["']""", t)
    return [html.unescape(x).strip() for x in found]


def tidy(name: str) -> str:
    """"Gupta, Rohan" stays as it is, "Rohan Gupta" is turned around."""
    name = " ".join(name.split())
    return name if "," in name or " " not in name else f"{name.rsplit(' ', 1)[1]}, {name.rsplit(' ', 1)[0]}"


def arxiv(ident: str, at: Path) -> tuple:
    page = fetch(f"https://arxiv.org/abs/{ident}")
    about = {"title": " ".join(meta(page, "citation_title")[0].split()), "authors": [tidy(a) for a in meta(page, "citation_author")], "year": int(meta(page, "citation_date")[0][:4])}
    try:
        words = text_of(fetch(f"https://arxiv.org/html/{ident}"))
    except OSError:
        words = ""
    if len(words) < SHORTEST:
        words = pdf_words(fetch(f"https://arxiv.org/pdf/{ident}"), at.with_suffix(".pdf"))
    return about, page, words


def pubmed(ident: str) -> str:
    """The abstract at PubMed, for works whose publisher doesn't register one."""
    api = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    found = re.search(rb"<Id>(\d+)</Id>", fetch(f"{api}/esearch.fcgi?db=pubmed&term={ident}%5Bdoi%5D"))
    return fetch(f"{api}/efetch.fcgi?db=pubmed&id={found[1].decode()}&rettype=abstract&retmode=text").decode() if found else ""


def doi(ident: str, at: Path) -> tuple:
    """The publisher's own record, as registered at Crossref."""
    page = fetch(f"https://api.crossref.org/works/{ident}")
    m = json.loads(page)["message"]
    about = {"title": html.unescape(m["title"][0]), "authors": [f"{a['family']}, {a.get('given', '')}".strip(", ") for a in m["author"]], "year": m["issued"]["date-parts"][0][0], "journal": html.unescape((m.get("container-title") or [""])[0])}
    return about, page, " ".join(re.sub(r"<[^>]+>", " ", m.get("abstract", "")).split()) or pubmed(ident)


def web(url: str, at: Path) -> tuple:
    page = fetch(url)
    title = (meta(page, "citation_title") or meta(page, "og:title") or [""])[0]
    who = meta(page, "citation_author") or meta(page, "author")
    when = re.search(r"(20\d\d)-\d\d-\d\d", (meta(page, "article:published_time") or meta(page, "citation_publication_date") or [""])[0]) or re.search(r'"(?:postedAt|datePublished)"\s*:\s*"(20\d\d)', page.decode("utf-8", "replace"))
    return {"title": title, "authors": [tidy(a) for a in who], "year": int(when[1]) if when else None}, page, text_of(page)


def open_work(key: str, w: dict) -> dict:
    """What the source itself says about this work. Its text is kept for checking claims."""
    KEPT.mkdir(parents=True, exist_ok=True)
    at = KEPT / f"{key}.txt"
    kind = "arxiv" if "arxiv" in w else "doi" if "doi" in w else "web"
    about, page, words = {"arxiv": arxiv, "doi": doi, "web": web}[kind](w[kind], at)
    url = {"arxiv": f"https://arxiv.org/abs/{w.get('arxiv')}", "doi": f"https://doi.org/{w.get('doi')}", "web": w.get("web")}[kind]
    at.write_text(words)
    return {"url": url, "opened": date.today().isoformat(), **about, "letters read": len(words), "sha256 of the text": hashlib.sha256(words.encode()).hexdigest()}


def opened() -> dict:
    p = PAPER / "opened.json"
    return json.loads(p.read_text()) if p.exists() else {}


def works() -> dict:
    return json.loads((PAPER / "works.json").read_text())
