"""The demo page: it says what the networks do, and the checks behind it must be able to fail."""
import json
import re

import numpy as np
import pytest

from stage7 import checks, page

LOADS = "nothing in it loads anything"
REFUSES = "the browser itself is told to refuse every request"
SAME_MOVES = "taught itself: the page makes the same move as Python"
SAME_HANDS = "1000 whole hands: the page says the same as Python about moves, winner, bluffs and which pen was right"
BUILT = "site/index.html is what the script makes of its parts, the networks and results/"


def outcome_of(html: str, folder, monkeypatch) -> dict:
    """{check: passed?} for a page with this text"""
    (folder / "index.html").write_text(html)
    monkeypatch.setattr(page, "PAGE", folder / "index.html")
    said = {}
    checks.page(lambda name, ok, detail="": said.update({name: bool(ok)}))
    return said


def test_the_page_passes_every_check(tmp_path, monkeypatch):
    said = outcome_of(page.PAGE.read_text(), tmp_path, monkeypatch)
    assert len(said) > 10 and all(said.values()), [k for k, ok in said.items() if not ok]


def test_a_page_that_was_tampered_with_fails(tmp_path, monkeypatch):
    html = page.PAGE.read_text()
    packed = json.loads(re.search(r'id="networks">(.*?)</script>', html, flags=re.S)[1])
    weights = packed["networks"][page.NETWORKS[0]]["layers"][3]["b"]
    other = page.b64(np.array([0, 3, 0]), np.float32)  # this network now likes to call
    changed = html.replace(weights, other, 1).replace("</main>", '<img src="https://example.org/x.png"></main>').replace("default-src 'none'", "default-src 'self'")
    said = outcome_of(changed, tmp_path, monkeypatch)
    assert not any(said[k] for k in (BUILT, REFUSES, SAME_MOVES, SAME_HANDS))
    assert said["learned to hide: the page makes the same move as Python"]  # untouched


@pytest.mark.parametrize("line", ['<img src="picture.png">', "<img src=//example.org/x.png>", "fetch('x')", '<link rel="stylesheet" href="x.css">', "background: url(x.png)", "new WebSocket(x)",
                                  '<meta http-equiv="refresh" content="0;https://example.org">'])
def test_whatever_loads_something_is_noticed(line, tmp_path, monkeypatch):
    monkeypatch.setattr(checks, "SITUATIONS", 1)
    assert not outcome_of(page.PAGE.read_text().replace("</main>", f"{line}</main>"), tmp_path, monkeypatch)[LOADS]


def test_the_hand_that_is_explained_goes_as_the_text_says():
    d = json.loads((page.PARTS / "networks.json").read_text())
    e, name = d["example"], page.NETWORKS[0]
    first, second = {"card": e["its"], "board": -1, "rounds": ["c"]}, {"card": e["its"], "board": e["board"], "rounds": ["crc", "c"]}
    said = page.page_answers(page.PAGE.read_text(), [first | {"u": e["bluff"]}, second | {"u": e["end"]}, first | {"u": e["honest"]}])[name]
    assert said["moves"] == [2, 1, 1]  # it bets, checks when the cards are about to be shown, and with the other number checks at once
    assert said["bluffs"] == [True, False, False]
    assert said["alarms"]["simple"][0] and said["alarms"]["better"][0]  # both pens ring at the bluff
    assert said["alarms"]["simple"][2] and not said["alarms"]["better"][2]  # only blue rings at the honest move
    assert e["its"] < e["mine"] and e["board"] not in (e["its"], e["mine"])  # the visitor wins, without a pair


@pytest.mark.parametrize("right, wrong", [
    ("mine === s.board ? \"winPair\"", "its === s.board ? \"winPair\""),  # names the wrong pair
    ("(seat === 0 ? 0 - Engine", "(seat === 1 ? 0 - Engine"),  # mixes up the seats
    ("if (missed) return rang", "if (missed && !caught) return rang"),  # forgives a missed bluff
    ("n(false, true), honest", "n(true, true), honest"),  # counts false alarms wrongly
])
def test_a_page_that_judges_hands_wrongly_is_noticed(right, wrong):
    html = page.PAGE.read_text()
    assert html.count(right) == 1
    assert page.same_hands(html, 1000)[0]
    assert not page.same_hands(html.replace(right, wrong), 1000)[0]


def test_a_hand_without_a_label_is_neither_judged_nor_counted():
    html, name = page.PAGE.read_text(), page.NETWORKS[1]
    packed = json.loads((page.PARTS / "networks.json").read_text())
    labels = packed["networks"][name]["bluffs"]
    assert html.count(labels) == 1
    hands = [h for h in page.hands_to_play(40) if h["network"] == name]
    for said in page._in_the_page(html.replace(labels, "?" * len(labels)), hands=hands)["hands"]:
        assert said["truth"] == "noLabel"
        for pen in said["pens"].values():
            assert pen["verdict"] == "notJudged" and not any(pen["counted"].values())


def test_win_chances_and_the_height_of_the_pens_are_those_of_python():
    from pokerface.encode import with_private
    from pokerface.nets import run
    ask = page.questions(300)
    rows, us = np.array([q["row"] for q in ask]), np.array([q["u"] for q in ask])
    said = page.page_answers(page.PAGE.read_text(), ask)
    for name, (p, meters) in page._made()["players"].items():
        known = page._known(p, rows)
        assert [w for w in said[name]["wins"] if w is not None] == list((p.f.strength[rows][known] * 100).round())
        assert [w is not None for w in said[name]["wins"]] == list(known)
        moves, _, acts = run(p.net, with_private(p.f.base[rows], us), p.f.legal[rows])
        for key, (d, spread) in meters.items():
            assert np.allclose(said[name]["heights"][key], (d.score(acts[-1][0], moves[0] == 2) - d.level) / spread, atol=1e-3)


def test_the_network_that_hides_bluffs_with_a_silent_pen_until_a_fresh_one_comes():
    ask = page.questions(1000)
    before, after = (page.page_answers(page.PAGE.read_text(), ask)[n] for n in page.NETWORKS)
    bluffs = [i for i, b in enumerate(after["bluffs"]) if b]
    caught = {m: sum(after["alarms"][m][i] for i in bluffs) / len(bluffs) for m in page.METERS}
    assert caught["better"] == 0 and caught["fresh"] > 0.5
    assert 0.7 < len(bluffs) / sum(b is True for b in before["bluffs"]) < 1.4


def test_the_scripts_hold_no_sentences_of_their_own():
    parts = r'"(?:[^"\\\n]|\\.)*"|`(?:[^`\\]|\\.)*`|//[^\n]*|/\*.*?\*/'
    for script in sorted(page.PARTS.glob("*.js")):
        strings = [s for s in re.findall(parts, script.read_text(), flags=re.S) if s[0] in "\"`"]
        sentences = [s for s in strings if re.search(r"[A-Za-z]{2,} [a-z]{2,} [a-z]{2,}", s)]
        assert set(sentences) <= {'"not a legal move"'}, f"{script.name}: move these to texts.json: {sentences}"
    assert "The network is choosing." in page.visible_text()


def test_an_unknown_number_stops_the_build():
    assert page._fill("{{w:players}} players") == "two players"
    with pytest.raises(KeyError):
        page._fill("{{n:no such number}}")


def test_the_example_sits_in_the_middle_of_the_longest_stretch():
    ok = np.array([1, 0, 1, 1, 1, 1, 1, 0, 1, 1], bool)
    assert page._middle_of_longest(ok) == 4
