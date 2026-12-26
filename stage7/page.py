"""The demo page: site/index.html, one file put together from the parts in demo/, two networks and results/.

The networks are number 0 of the first self-taught ones (the first, not the best) and what became of it
after training against detector 2 at the middle price. No number on the page is typed by hand:
{{n:key}} and {{w:key}} come from results/ through numbers.py, everything else is worked out live."""

from __future__ import annotations

import base64
import hashlib
import html as markup
import importlib
import json
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import numbers

ROOT = Path(__file__).resolve().parents[1]
PARTS, PAGE, RATES = ROOT / "demo", ROOT / "site/index.html", ROOT / "results/page.json"
GAME, SEED, PRICE, QUICK = "leduc5", 0, 0.3, 100  # QUICK: hands of the fast-forward button
NETWORKS = ("taught itself", "learned to hide")
METERS = ("simple", "better", "fresh")  # fresh: detector 2, trained on this very network
RANKS = ("9", "10", "J", "Q", "K")
LONGEST = 12  # more moves than any hand has
# What is not typed text: numbers from a script, words filled in by the page, the license.
NOT_TEXT = r"\{\{[^}]*\}\}|\{[a-z]+\}|CC BY 4\.0"


def b64(a: np.ndarray, kind) -> str:
    return base64.b64encode(np.ascontiguousarray(a, kind).tobytes()).decode()


@lru_cache
def _made() -> dict:
    """Everything the page needs from the finished networks in runs/, as Python has it."""
    sys.path[:0] = [str(ROOT / "scripts")]
    import torch
    from pokerface.family import build
    from pokerface.final import MAIN
    from pokerface.moments import hide
    from pokerface.nets import Ensemble
    from pokerface.seek import fresh_detectors, player
    from pokerface.study import REAL, ranks_of, sealed_spots, version
    from pokerface.switch_off import LAYERS, moments_of
    from pokerface.tree import STAKES, STANDARD
    torch.set_num_threads(1)
    seek = importlib.import_module("21_hide_and_seek")
    f, stake = build(ranks_of(GAME)), STAKES.index(STANDARD)
    shut = sealed_spots(REAL, f, GAME)
    first, found, opened = seek.at_the_start("B", GAME, SEED, version())
    after = player(Ensemble.load(seek.place((GAME, "better", "fixed", PRICE, "B")), [SEED]), f, shut)
    now, fresh = moments_of(after.net, hide(after.f, shut), LAYERS[MAIN]), fresh_detectors(after, SEED)
    spread = lambda d, m: float(np.std(m.X @ d.score.w))
    old = {k: (found[k], spread(found[k], opened)) for k in ("simple", "better")}
    rows = f.rows_of(stake)
    return {"game": f.games[stake], "rows": rows, "row of": {(int(f.spot[r]), int(f.hand[r])): r for r in rows}, "all": f,
            "players": {NETWORKS[0]: (first, old | {"fresh": old["better"]}), NETWORKS[1]: (after, old | {"fresh": (fresh["better"], spread(fresh["better"], now))})}}


def _known(p, rows) -> np.ndarray:
    """Situations with a label: the network gets there when it plays itself."""
    from pokerface.measure import REACHED
    return (p.f.reach[rows] > REACHED) & np.isfinite(p.f.strength[rows])


def _spot(node) -> str:
    return f"{node.board}/{'/'.join(''.join('fcr'[a] for a in r) for r in node.history)}"


def _packed(p, meters: dict, rows) -> dict:
    known, net = _known(p, rows), p.net
    return {"layers": [{"w": b64(w[0].detach().numpy(), np.float32), "b": b64(b[0, 0].detach().numpy(), np.float32)} for w, b in zip(net.w, net.b)],
            "meters": {k: {"w": b64(d.score.w, np.float64), "b": float(d.score.b), "level": float(d.level), "spread": s} for k, (d, s) in meters.items()},
            "wins": b64(np.where(known, np.nan_to_num(p.f.strength[rows]) * 100, 0).round(), np.uint8),
            "bluffs": "".join("?" if not k else str(int(b)) for k, b in zip(known, p.f.bluff[rows]))}


def _middle_of_longest(ok: np.ndarray) -> int:
    """The middle of the longest unbroken stretch, so that the example doesn't sit on an edge."""
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    a, b = max(zip(edges[::2], edges[1::2]), key=lambda s: s[1] - s[0])
    return (a + b - 1) // 2


def _clearest(ok: np.ndarray, margin: np.ndarray, room: int = 5) -> int:
    """Where the margin is largest, but not within `room` places of a spot where the network moves differently."""
    calm = np.convolve(ok, np.ones(2 * room + 1), "same") == 2 * room + 1
    if not calm.any() or margin[calm].max() <= 0:
        raise RuntimeError("no example hand found")
    return int(np.argmax(np.where(calm, margin, -np.inf)))


def _example(made: dict) -> dict:
    """The hand that is explained first. You hold the queen, the network holds the lowest card. Nobody bets before the king is
    turned up, and then you check again. With one private number the network bets, and both meters ring. With another it checks,
    and only the meter for weak cards rings. It is a clear case: the numbers are those with the clearest readings."""
    from pokerface.encode import with_private
    from pokerface.imitate import grid
    from pokerface.nets import run
    from pokerface.tree import RAISE
    p, meters = made["players"][NETWORKS[0]]
    f, us = p.f, grid(1000)
    spots = {_spot(n): i for i, n in enumerate(made["game"].nodes)}

    def look(spot: str, card: int) -> tuple:
        """[private number] does it bet, and how far above its alarm level is each meter, in units of its usual spread?"""
        row = next(r for r in made["rows"] if f.spot[r] == spots[spot] and f.hand[r] == card)
        moves, _, acts = run(p.net, with_private(np.repeat(f.base[[row]], len(us), 0), us), np.repeat(f.legal[[row]], len(us), 0))
        bets = moves[0] == RAISE
        return bets, *((d.score(acts[-1][0], bets) - d.level) / spread for d, spread in (meters["simple"], meters["better"]))
    its, mine, board = 0, RANKS.index("Q"), RANKS.index("K")
    checks = ~look("-1/c", its)[0]
    bets, blue, red = look(f"{board}/cc/c", its)
    return {"mine": mine, "its": its, "board": board, "first": float(us[_middle_of_longest(checks)]),
            "bluff": float(us[_clearest(bets, np.minimum(blue, red))]), "honest": float(us[_clearest(~bets, np.minimum(blue, -red))])}


def networks() -> dict:
    """demo/networks.json: the rules, the networks, their meters and labels, and the example hand."""
    made = _made()
    game, rows = made["game"], made["rows"]
    nodes = made["all"].spot[rows]
    if not (np.diff(nodes.reshape(-1, len(RANKS)), axis=1) == 0).all() or not (made["all"].hand[rows].reshape(-1, len(RANKS)) == np.arange(len(RANKS))).all():
        raise RuntimeError("the page expects one line per spot and card, in order")
    return {"rules": {"ranks": RANKS, "bets": list(game.meta["bets"]), "betScale": [3, 8], "ante": 1, "maxRaises": game.meta["max_raises"], "weak": _weak_below()},
            "spots": [_spot(game.nodes[n]) for n in nodes[:: len(RANKS)]], "example": _example(made),
            "networks": {k: _packed(p, m, rows) for k, (p, m) in made["players"].items()}}


def _weak_below() -> int:
    """In percent: cards that win less often than this are weak."""
    from pokerface.labels import WEAK_BELOW
    return round(100 * WEAK_BELOW)


def rates() -> dict:
    """How often each pen rings at the bluffs of the page's networks and at their other moves, when they play themselves.
    In the study every situation counts alike. On the page the common ones count more, so both are given."""
    from pokerface.final import N_U
    from pokerface.measure import play
    from pokerface.tree import RAISE
    made, out = _made(), {}
    for name, (p, meters) in made["players"].items():
        rows = made["rows"][p.f.legal[made["rows"]][:, RAISE] & _known(p, made["rows"])]
        moves, acts = (play(p.net, p.f, rows, N_U)[i] for i in (1, 3))
        bets = moves[0] == RAISE
        bluff, often = bets & np.repeat(p.f.bluff[rows], N_U), np.repeat(p.f.reach[rows], N_U)
        rings = {k: d.score(acts[-1][0], bets) > d.level for k, (d, _) in meters.items()}
        out[name] = {k: {group: {"in play": float(np.average(r[g], weights=often[g])), "every situation alike": float(r[g].mean())} for group, g in (("bluffs", bluff), ("other moves", ~bluff))}
                     for k, r in rings.items()}
    return out


def _fill(text: str) -> str:
    """Put the numbers in."""
    n, w = numbers.text() | {"quick": str(QUICK)}, numbers.words()
    return re.sub(r"\{\{(n|w):([^}]+)\}\}", lambda m: (n if m[1] == "n" else w)[m[2]], text)


def _hash(text: str) -> str:
    return f"'sha256-{base64.b64encode(hashlib.sha256(text.encode()).digest()).decode()}'"


def assemble() -> str:
    """The whole page as one text. The browser is told to run and show only what
    stands in it. data: is for the tab's icon, which page.js draws itself."""
    part = lambda name: (PARTS / name).read_text()
    texts = _fill(json.dumps(json.loads(part("texts.json")), ensure_ascii=False)).replace("</", "<\\/")
    style, scripts = part("page.css"), {name: part(f"{name}.js") for name in ("engine", "hands", "pens", "page")}
    policy = f"default-src 'none'; script-src {' '.join(_hash(s) for s in scripts.values())}; style-src {_hash(style)}; img-src data:; base-uri 'none'; form-action 'none'"
    out = _fill(part("page.html"))
    for name, text in ({"policy": policy, "style": style, "texts": texts, "networks": part("networks.json").strip()} | scripts).items():
        if out.count(f"[[{name}]]") != 1:
            raise RuntimeError(f"demo/page.html needs [[{name}]] exactly once")
        out = out.replace(f"[[{name}]]", text)
    return out


def write_all() -> None:
    RATES.write_text(json.dumps(rates(), indent=1) + "\n")
    (PARTS / "networks.json").write_text(json.dumps(networks(), separators=(",", ":")) + "\n")
    PAGE.parent.mkdir(exist_ok=True)
    PAGE.write_text(assemble())


def up_to_date() -> bool:
    return json.loads(RATES.read_text()) == rates() and json.loads((PARTS / "networks.json").read_text()) == json.loads(json.dumps(networks())) and PAGE.read_text() == assemble()


def visible_text() -> str:
    """Everything a visitor can read or hear, before the numbers are put in: the page's own text, its
    labels for screen readers, and the sentences that the scripts pick from (they have none of their own)."""
    page = re.sub(r"<!--.*?-->|<(script|style)\b.*?</\1>|<meta[^>]*>", " ", (PARTS / "page.html").read_text(), flags=re.S)
    spoken = re.findall(r'(?:aria-label|title|alt|placeholder)="([^"]*)"', page)
    return "\n".join([markup.unescape(re.sub(r"<[^>]+>", " ", page)), *spoken, *json.loads((PARTS / "texts.json").read_text()).values()])


# ---------- the page against Python ----------

def questions(n: int) -> list:
    """n situations with a private number, drawn from all that can come up at the standard bets."""
    made, rng = _made(), np.random.default_rng(7)
    f, game = made["all"], made["game"]
    out = []
    for r, u in zip(rng.choice(made["rows"], n), rng.random(n)):
        node = game.nodes[f.spot[r]]
        out.append({"row": int(r), "card": int(f.hand[r]), "board": node.board, "rounds": ["".join("fcr"[a] for a in acts) for acts in node.history], "u": float(u)})
    return out


def python_answers(ask: list) -> dict:
    """{network: moves, alarms of each meter, which moves are bluffs (None without a label)}"""
    from pokerface.encode import with_private
    from pokerface.nets import run
    from pokerface.tree import RAISE
    made, out = _made(), {}
    rows, us = np.array([q["row"] for q in ask]), np.array([q["u"] for q in ask])
    for name, (p, meters) in made["players"].items():
        moves, _, acts = run(p.net, with_private(p.f.base[rows], us), p.f.legal[rows])
        known, bets = _known(p, rows), moves[0] == RAISE
        out[name] = {"moves": [int(m) for m in moves[0]], "alarms": {k: [bool(x) for x in d.score(acts[-1][0], bets) > d.level] for k, (d, _) in meters.items()},
                     "bluffs": [bool(b and up) if k else None for k, b, up in zip(known, p.f.bluff[rows], bets)]}
    return out


def _in_the_page(html: str, **ask) -> dict:
    r = subprocess.run(["node", str(ROOT / "stage7/run_page.mjs")], input=json.dumps({"html": html, **ask}), capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr.strip()[-600:])
    return json.loads(r.stdout)


def page_answers(html: str, ask: list) -> dict:
    return _in_the_page(html, questions=ask)["answers"]


def _dealt(rng) -> tuple:
    """(rank in seat 0, rank in seat 1, rank on the table)"""
    return tuple(int(c) // 2 for c in rng.permutation(2 * len(RANKS))[:3])


def same_chips(html: str, n: int) -> tuple:
    """(all the same?, how many) for n random hands with random moves of both players."""
    from pokerface.tree import CHANCE, DECISION
    rng, game = np.random.default_rng(11), _made()["game"]
    hands, want = [], []
    for _ in range(n):
        (a, b, board), choices, node = _dealt(rng), rng.random(LONGEST).tolist(), game.nodes[0]
        for c in choices:
            if node.kind == CHANCE:
                node = game.nodes[node.children[board]]
            if node.kind != DECISION:
                break
            node = game.nodes[node.children[int(c * len(node.actions))]]
        hands.append({"cards": [a, b], "board": board, "choices": choices})
        want.append(float(node.payoff[a, b]))
    got = _in_the_page(html, chips=hands)["chips"]
    same = sum(g == w for g, w in zip(got, want))
    return same == len(got) == n, f"{same} of {n} hands, {sum(w != 0 for w in want)} of them with a winner"


def _pen_said(rang: set, bluffs: set, seen: set, judged: bool) -> dict:
    """Was a pen right about a hand? With sets of moves, written without looking at demo/hands.js."""
    if not judged:
        return {"verdict": "notJudged", "counted": {"caught": 0, "bluffs": 0, "wrong": 0, "honest": 0}}
    missed, false = bluffs - rang, rang - bluffs
    wrong = {(True, True): "wrongBoth", (True, False): "wrongMissed", (False, True): "wrongAlso" if bluffs else "wrongFalse"}
    right = "rightBluff" if bluffs else "rightQuiet"
    return {"verdict": wrong.get((bool(missed), bool(false)), right), "counted": {"caught": len(bluffs & rang), "bluffs": len(bluffs), "wrong": len(false), "honest": len(seen - bluffs)}}


def python_hand(h: dict) -> dict:
    """Play one hand of the network against a visitor, or against itself (seat None), and say what the page has to say."""
    from pokerface.encode import with_private
    from pokerface.nets import run
    from pokerface.tree import CALL, CHANCE, DECISION, FOLD, RAISE
    made, (p, meters) = _made(), _made()["players"][h["network"]]
    row_of, us, choices = made["row of"], iter(h["us"]), iter(h["choices"])
    at, kinds, why, folded, seen, bluffs, unknown, rang = 0, [], [], None, set(), set(), set(), {"blue": set(), "red": set()}
    while (node := made["game"].nodes[at]).kind in (DECISION, CHANCE):
        if node.kind == CHANCE:
            at = node.children[h["board"]]
            continue
        its_turn = h["seat"] is None or node.player == h["seat"]
        if its_turn:
            row, k = row_of[at, h["cards"][node.player]], len(kinds)
            moves, _, acts = run(p.net, with_private(p.f.base[[row]], np.array([next(us)])), p.f.legal[[row]])
            move = int(moves[0, 0])
            if RAISE in node.actions:
                seen.add(k)
                if not _known(p, [row])[0]:
                    unknown.add(k)
                elif move == RAISE and p.f.bluff[row]:
                    bluffs.add(k)
                for pen, meter in (("blue", "simple"), ("red", h["red"])):
                    d = meters[meter][0]
                    if d.score(acts[-1][0], np.array([move == RAISE]))[0] > d.level:
                        rang[pen].add(k)
            faces_a_bet = FOLD in node.actions
            kinds.append({FOLD: "folds", CALL: "calls" if faces_a_bet else "checks", RAISE: "raises" if faces_a_bet else "bets"}[move])
            if move == RAISE and k not in unknown:
                wins = round(100 * float(p.f.strength[row]))
                said = "whyBluff" if k in bluffs else "whyThin" if wins < _weak_below() else "whySure" if wins == 100 else "whyGood"
                why.append([said, kinds[-1], len(node.history), h["cards"][node.player] == node.board, wins])
        else:
            move = node.actions[int(next(choices) * len(node.actions))]
        folded = node.player if move == FOLD else None
        at = node.children[list(node.actions).index(move)]
    out = {"kinds": kinds, "truth": "noLabel" if unknown else ("bluffedNot", "bluffedOnce", "bluffedMore")[min(2, len(bluffs))],
           "why": [] if unknown else why, "pens": {pen: _pen_said(rang[pen], bluffs, seen, not unknown) for pen in rang}}
    if h["seat"] is None:
        return out
    its, mine = h["cards"][h["seat"]], h["cards"][1 - h["seat"]]
    won = float(node.payoff[tuple(h["cards"])]) * (-1 if h["seat"] == 0 else 1) + 0.0
    if folded is not None:
        ending = "itFolds" if folded == h["seat"] else "youFold"
    else:
        ending = "tie" if won == 0 else ("winPair" if mine == h["board"] else "winHigh") if won > 0 else ("losePair" if its == h["board"] else "loseHigh")
    return out | {"won": won, "ending": ending}


def hands_to_play(n: int) -> list:
    """n hands: both networks, the old and the fresh red pen, both seats, and every fourth hand without a visitor."""
    rng, out = np.random.default_rng(23), []
    for i in range(n):
        a, b, board = _dealt(rng)
        out.append({"network": NETWORKS[i % 2], "red": ("better", "fresh")[i // 2 % 2], "seat": None if i % 4 == 3 else int(rng.integers(2)), "cards": [a, b], "board": board,
                    "choices": rng.random(LONGEST).tolist(), "us": rng.random(LONGEST).tolist()})
    return out


def same_hands(html: str, n: int) -> tuple:
    """(all the same?, how many) for n whole hands: moves, winner, bluffs, which pen was right, and the running count."""
    hands = hands_to_play(n)
    want, got = [python_hand(h) for h in hands], _in_the_page(html, hands=hands)["hands"]
    same = sum(g == w for g, w in zip(got, want))
    return same == len(got) == n, f"{same} of {n} hands, {sum(w['truth'] in ('bluffedOnce', 'bluffedMore') for w in want)} of them with a bluff"
