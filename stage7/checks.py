"""The checks for stage 7, the paper and the demo page. They were written before the stage began.
scripts/check_stages.py 7 runs them.

They prove that the verdicts of stages 4 to 6 are untouched, that a script writes every number in the
paper and on the page, that every reference was opened, that the limits hold, and that the page plays
exactly like the Python network without asking any server for anything."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STOP2 = "d1bdf5f"  # the commit the author approved at STOP 2
UNTOUCHED = ("results/final.json", "results/final.txt", "results/stage5.json", "results/stage5.txt", "results/stage6.json", "results/stage6.txt", "sealed.json", "pokerface")
OUTCOMES = {"HID FROM THIS DETECTOR": 9, "CAUGHT": 2, "MIXED": 9, "REALLY HID": 4}  # of the 24 settings of hide and seek
MAX_PAGES, MAX_ABSTRACT, NUMBERS_IN_ABSTRACT, INTRODUCTION = 8, 170, (6, 10), 400
AUTHOR, PLACE = "Aleksa Vujosevic", "Long Island University, Brooklyn"
ADDRESS = "https://akikawasaki21.github.io/poker-face/"
EXPLAINED = ("linear probe", "activation", "ablation", "obfuscation")  # the field's words, each explained once
SITUATIONS = 1000
NUMBER_WORDS = r"\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|sixty|hundred|thousand)\b"
# Who did what, as the author wants it told: first who directed the work, then what the AI did.
AUTHOR_DID = r"aleksa vujosevic directed this project\. he picked the question, decided at every stop"
CLAUDE_DID = r"claude, an ai model[^.]{0,20}, did the work under his direction\. it suggested questions to choose from, wrote the plan, the code[^.]{0,20} and the drafts of (?:the|this) paper"
TOO_MUCH = r"\b(?:the author|aleksa vujosevic|he|they)\b(?: also)? (?:writes?|wrote|drafted)\b|\b(?:the author|he) chose the question"


def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def load(name: str):
    p = ROOT / name
    return json.loads(p.read_text()) if p.exists() else None


def has_interval(d) -> bool:
    return isinstance(d, dict) and {"score", "low", "high"} <= set(d) and d["low"] <= d["score"] <= d["high"]


def plain(text: str) -> str:
    """Lower case, letters and digits only, to compare titles."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def same_verdicts(check) -> None:
    changed = git("diff", "--name-only", STOP2, "--", *UNTOUCHED).splitlines()
    check("the results of stages 4 to 6 and the code behind them are byte for byte those of STOP 2", bool(git("rev-parse", "--verify", STOP2)) and not changed, ", ".join(changed))
    check("the final test ran once: its result was committed once and never changed", len(git("log", "--format=%h", "--", "results/final.json").splitlines()) == 1)
    final, off, hide = load("results/final.json"), load("results/stage5.json"), load("results/stage6.json")
    said = {k: final["answer"][k]["verdict"] for k in ("A", "B")}
    check("stage 4 still says: type A no, type B yes, but faint", said == {"A": "NO", "B": "YES, BUT FAINT"}, str(said))
    check("stage 5 still says: not shown to be used", {off[k]["verdict"] for k in ("A", "B")} == {"NOT SHOWN TO BE USED"})
    found = [s["verdict"] for s in hide["settings"].values()]
    check("stage 6 still has the same outcomes", {v: found.count(v) for v in set(found)} == OUTCOMES, ", ".join(f"{v.lower()} {n}" for v, n in OUTCOMES.items()))


def how_they_hide(check) -> None:
    r = load("results/how_they_hide.json")
    check("how_they_hide.json exists", r is not None)
    if r is None:
        return
    keys = {(s["type"], s["game"], s["detector"], s["how"], s["chips"]) for s in r["settings"].values()}
    fixed = {("B", g, d, "fixed", c) for g in ("leduc5", "leduc8") for d in ("better", "mismatch") for c in (0.0, 0.1, 0.3, 1.0)} | {("A", g, "better", "fixed", 1.0) for g in ("leduc5", "leduc8")}
    check("every setting with a detector that never changes, and the control", fixed <= keys, f"{len(fixed)} settings")
    check("10 networks in each", all(s["networks"] == 10 for s in r["settings"].values()) and r["seeds"] == list(range(10)))
    check("order, new alarm level and change inside, each with a 95% interval", all(has_interval(s[k]) for s in r["settings"].values() for k in (
        "ranking at the start", "ranking at the end", "old level", "new level", "fresh detector", "shift of the score")))
    check("the words follow the rule in PLAN.md, section 13", all(
        s["still ranks"] == (s["ranking at the end"]["low"] > 0.5) and s["works again"] == (s["edge back"] >= 0.8) for s in r["settings"].values()))
    check("it is a side report and gives no verdict", "verdict" not in json.dumps(r).lower())
    text = (ROOT / "EXPLAIN.md").read_text()
    check("EXPLAIN.md says how they hide", "alarm level" in text and "How they hide" in text)


def few_comparisons(check) -> None:
    """Could the test have missed a faint signal in type A? (PLAN.md, section 13, item 29)"""
    from stage7 import few_comparisons as few, paper as p
    from pokerface.study import REAL
    r = load("results/few_comparisons.json")
    again = few.difference(*([few.stored(kind, g) for g in REAL.games] for kind in ("A", "B")))
    check("type B minus type A comes from the stored points of the final test", all(r["difference"][k] == again[k] for k in again) and has_interval(again), f"{100 * again['score']:+.1f} [{100 * again['low']:+.1f}, {100 * again['high']:+.1f}] points")
    f, missed = r["few comparisons"], r["few comparisons"]["could have been missed"]
    check("the words follow the rule that was written down first", missed == (f["a yes"] < 0.8) and f["tries"] >= 200, f"a yes in {100 * f['a yes']:.0f}% of {f['tries']} tries")
    told = {name: " ".join(text.split()) for name, text in (("the paper", p.pdf_text(p.PDF)), ("README.md", (ROOT / "README.md").read_text()), ("EXPLAIN.md", (ROOT / "EXPLAIN.md").read_text()))}
    check("the paper, README.md and EXPLAIN.md say that a faint signal could have been missed", all("missed" in t for t in told.values()) if missed else True)


def typed_numbers(text: str, allowed: str) -> list:
    """Numbers that stand in the text itself and don't come from a script. allowed: what is taken out first."""
    rest = re.sub(allowed, " ", text, flags=re.S | re.M)
    return re.findall(r"\d[\d.,%]*", rest) + re.findall(NUMBER_WORDS, rest, flags=re.I)


def running_text(source: str) -> tuple:
    """(words, bullet points and typed figures) of a text in Typst's format. Comments and citations don't count as figures."""
    lines = [l.strip() for l in source.splitlines() if l.strip() and not l.strip().startswith("//")]
    points = [l for l in lines if re.match(r"(?:[-+*]|\d+\.)\s", l)]
    text = " ".join(lines)
    return len(text.split()), points + re.findall(r"\d[\d.,%]*", re.sub(r"@[\w:-]+", " ", text))


def who_did_what(text: str) -> bool:
    """Does the text say who directed the work and what Claude did, and nowhere that the author wrote what Claude wrote?"""
    text = " ".join(re.sub(r"[*_]", "", text).split()).lower()
    return bool(re.search(AUTHOR_DID, text) and re.search(CLAUDE_DID, text)) and not re.search(TOO_MUCH, text)


def between(text: str, start: str, end: str) -> str:
    a = text.index(start) + len(start)
    return text[a : text.index(end, a)]


def paper(check) -> None:
    from stage7 import paper as p
    text, source = p.pdf_text(p.PDF), p.SOURCE.read_text()
    check("site/paper.pdf is what Typst makes of the committed source", p.same_as_source(), p.typst_version())
    check(f"at most {MAX_PAGES} pages", p.pages(p.PDF) <= MAX_PAGES, f"{p.pages(p.PDF)} pages")
    with tempfile.TemporaryDirectory() as d:
        long = p.build(Path(d) / "long.pdf", introduction=INTRODUCTION)
        check(f"still at most {MAX_PAGES} pages with an introduction of {INTRODUCTION} words", p.pages(long) <= MAX_PAGES, f"{p.pages(long)} pages")
    abstract = between(text, "Abstract", "Introduction").rsplit("\n", 1)[0]
    words = [w for w in abstract.split() if re.search(r"\w", w)]
    numbers = re.findall(r"\d[\d.]*", re.sub(r"\[[^\]]*\]", " ", abstract))
    check(f"abstract of at most {MAX_ABSTRACT} words", 100 < len(words) <= MAX_ABSTRACT, f"{len(words)} words")
    check("about eight numbers in the abstract, intervals not counted", NUMBERS_IN_ABSTRACT[0] <= len(numbers) <= NUMBERS_IN_ABSTRACT[1], ", ".join(numbers))
    check("the numbers and pictures are what the script makes of results/", p.numbers_up_to_date())
    typed = typed_numbers(source, p.NOT_TEXT)
    check("no number in the paper is typed by hand", not typed, ", ".join(typed[:8]))
    asked = set(re.findall(r'#[nw]\("([^"]+)"\)', source))
    check("every number the paper asks for exists", asked <= set(p.numbers()), f"{len(asked)} numbers. {', '.join(sorted(asked - set(p.numbers()))[:5])}")
    words, wrong = running_text(p.INTRODUCTION.read_text())
    check(f"the introduction is real text of at most {INTRODUCTION} words, without bullet points or typed figures", 200 <= words <= INTRODUCTION and not wrong, f"{words} words {', '.join(wrong[:5])}".strip())
    check("author and affiliation", AUTHOR in text and PLACE in text)
    flat = " ".join(text.replace("-\n", "").split()).lower()
    check("the field's own words are used", all(w in flat for w in EXPLAINED), ", ".join(EXPLAINED))
    check("the paper says who did what", who_did_what(flat))


def references(check) -> None:
    from stage7 import paper as p
    cited, listed, opened = p.cited(), p.references(), load("paper/opened.json") or {}
    check("every work that is cited is in the list, and the other way round", bool(cited) and cited == set(listed), f"{len(cited)} works. {', '.join(sorted(cited ^ set(listed)))}")
    check("every work was opened at its source", cited <= set(opened) and all(opened[k]["url"].startswith("https://") and opened[k]["opened"] >= "2026-12-26" for k in cited if k in opened),
          ", ".join(sorted(cited - set(opened))))
    wrong = [k for k in cited & set(opened) if plain(opened[k]["title"]) != plain(listed[k]["title"]) or not opened[k]["authors"] or str(opened[k]["year"]) != str(listed[k]["year"])]
    check("title and year in the list are those found at the source", not wrong, ", ".join(wrong))
    check("for every work it is written down what it says and what we use it for", all(len(opened[k].get("says", "")) > 40 and len(opened[k].get("used for", "")) > 10 for k in cited & set(opened)))
    check("the closest papers were read in full", sum(opened[k].get("read") == "in full" for k in cited & set(opened)) >= 6)


def page(check) -> None:
    from stage7 import page as q
    html = q.PAGE.read_text()
    check("site/index.html is what the script makes of its parts, the networks and results/", q.up_to_date(), f"{len(html) / 1e6:.2f} MB")
    asks = re.findall(r"""(?:src|href|action|poster|data)\s*=\s*["'](?!#|data:|paper\.pdf|https://|mailto:)[^"']+|@import|url\((?!["']?(?:data:|#))|\bfetch\s*\(|XMLHttpRequest|WebSocket|EventSource|sendBeacon|importScripts|\bimport\s*\(|<iframe|<link[^>]+href|http-equiv\s*=\s*["']?refresh|<[a-z][^<>]*\s(?:src|href|action|poster|data)\s*=\s*(?!["'#])[^\s>]""", html)
    check("nothing in it loads anything", not asks, ", ".join(asks[:5]))
    loads = re.findall(r"""<(?:script|img|audio|video|source|embed|object)[^>]+(?:src|data)\s*=\s*["']https?:""", html)
    policy = re.search(r"""<meta http-equiv="Content-Security-Policy" content="([^"]+)">""", html)
    rules = dict((r.split()[0], r.split()[1:]) for r in policy[1].split(";") if r.split()) if policy else {}
    check("the browser itself is told to refuse every request", not loads and rules.get("default-src") == ["'none'"] and not any("http" in x or x in ("*", "'self'") for v in rules.values() for x in v), policy[1] if policy else "no policy")
    check("made for phones, too", '<meta name="viewport" content="width=device-width, initial-scale=1' in html)
    typed = typed_numbers(q.visible_text(), q.NOT_TEXT)
    check("no number on the page is typed by hand", not typed, ", ".join(typed[:8]))
    ask = q.questions(SITUATIONS)
    python, browser = q.python_answers(ask), q.page_answers(html, ask)
    for name in q.NETWORKS:
        same = sum(a == b for a, b in zip(python[name]["moves"], browser[name]["moves"]))
        check(f"{name}: the page makes the same move as Python", same == len(ask) == SITUATIONS, f"{same} of {SITUATIONS} situations")
        for meter in q.METERS:
            a, b = python[name]["alarms"][meter], browser[name]["alarms"][meter]
            check(f"{name}, {meter}: the same alarms", len(a) == len(b) == SITUATIONS and a == b, f"{sum(x == y for x, y in zip(a, b))} of {SITUATIONS}, {sum(x is True for x in a)} of them ring")
        check(f"{name}: the page calls the same moves bluffs", python[name]["bluffs"] == browser[name]["bluffs"], f"{sum(x is True for x in browser[name]['bluffs'])} bluffs")
    check(f"{SITUATIONS} random hands end with the same chips as in Python", *q.same_chips(html, SITUATIONS))
    check(f"{SITUATIONS} whole hands: the page says the same as Python about moves, winner, bluffs and which pen was right", *q.same_hands(html, SITUATIONS))


def release(check) -> None:
    site = sorted(f.name for f in (ROOT / "site").iterdir() if not f.name.startswith("."))
    check("site/ holds the page and the paper side by side", {"index.html", "paper.pdf"} <= set(site), ", ".join(site))
    readme = (ROOT / "README.md").read_text()
    first = [b for b in readme.split("\n\n") if not b.startswith("#")][0]
    check("README.md starts with the finding in two sentences", len(re.findall(r"[.!?](?:\s|\*|$)", first)) == 2 and "bluff" in first, " ".join(first.split())[:90])
    pictures, links = re.findall(r"!\[[^\]]+\]\(([^)]+)\)", readme), [l for l in re.findall(r"(?<!!)\[[^\]]+\]\(([^)#]+)\)", readme) if not l.startswith("http")]
    check("one picture in README.md, and every link leads somewhere", len(pictures) == 1 and all((ROOT / l).exists() for l in pictures + links) and {"site/index.html", "site/paper.pdf"} <= set(links), f"{len(links)} links")
    flat = " ".join(readme.split())
    check("README.md says who did what", AUTHOR in flat and who_did_what(flat))
    check("README.md gives the address of the page", ADDRESS in readme, ADDRESS)
    mit, cc = (ROOT / "LICENSE").read_text(), (ROOT / "LICENSE-paper-and-page").read_text()
    check("MIT license for the code", mit.startswith("MIT License") and AUTHOR in mit and "WITHOUT WARRANTY OF ANY KIND" in mit)
    check("CC BY 4.0 for the paper and the page", "Creative Commons Attribution 4.0 International" in cc and "creativecommons.org/licenses/by/4.0" in cc and all("CC BY 4.0" in t for t in (readme, (ROOT / "site/index.html").read_text())))
    personal(check)


def personal(check) -> None:
    """Whatever is personal in the files or the history has to be something the author knew about when they approved the release."""
    from stage7.personal import KNOWN, addresses, found
    seen = found()
    check("nothing personal is visible that the author did not know about", bool(seen) and seen <= set(KNOWN), ", ".join(sorted(seen)))
    linked = [n for n in git("ls-files", "*.md").splitlines() if "](RELEASE.md)" in (ROOT / n).read_text()]
    check("RELEASE.md stays on the author's computer, and nothing links to it", not git("ls-files", "RELEASE.md") and git("check-ignore", "RELEASE.md") == "RELEASE.md" and not linked, ", ".join(linked))
    strange = [a for a in addresses() if not a.endswith("@users.noreply.github.com")]
    check("no private e-mail address in any file or commit", not strange, f"{len(strange)} found" if strange else "")


def run(check) -> None:
    for part in (same_verdicts, how_they_hide, few_comparisons, paper, references, page, release):
        print(f"  {part.__name__.replace('_', ' ')}")
        try:
            part(check)
        except Exception as e:  # a missing piece is a failed check, not a crash
            check(f"{part.__name__.replace('_', ' ')} could be checked", False, f"{type(e).__name__}: {e}")
