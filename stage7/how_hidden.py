"""How do the networks hide? A side report on stage 6 (PLAN.md, section 13, item 28).

A detector gives every move a score and rings above a fixed level. A network can escape in two ways:
it can mix up the scores of bluffs and other moves, or it can push all scores below the level and
leave their order alone. Everything here is judged on the sealed half. It changes no verdict."""

from __future__ import annotations

import numpy as np

from pokerface.detectors import Detector, Moments, alarm_level
from pokerface.final import alarms
from pokerface.report import REPS
from pokerface.seek import FAIR, drawn, middle_with_interval, rates

WORKS_AGAIN = 0.8  # of the edge at the start, the bar of section 9 for a fresh detector
BINS = np.linspace(-8, 4, 97)  # for pictures: scores measured from the alarm level, in units of their usual spread


def order_table(score, m: Moments, spots) -> np.ndarray:
    """[other move, spot of the bluff, spot of the other move, (pairs won, pairs)] how often a bluff scores
    above a strong raise (0) and above an honest move with the same cards (1). A tie counts half."""
    s, at, out = score(m.X, m.raised), np.searchsorted(spots, m.spot), np.zeros((2, len(spots), len(spots), 2))
    mine, home = s[m.bluff], at[m.bluff]
    made = np.bincount(home, minlength=len(spots))
    for k, other in enumerate((m.strong_raise, m.honest)):
        for t in np.unique(at[other]):
            theirs = np.sort(s[other & (at == t)])
            wins = (np.searchsorted(theirs, mine, "left") + np.searchsorted(theirs, mine, "right")) / 2
            out[k, :, t, 0], out[k, :, t, 1] = np.bincount(home, wins, len(spots)), made * len(theirs)
    return out


def ranking(table: np.ndarray, q: np.ndarray) -> np.ndarray:
    """[draw] the ranking score, the average over the two kinds of other moves. q: [draw, spot] how
    often each spot is drawn. NaN if there is no pair."""
    won, pairs = (np.stack([((q @ t[..., i]) * q).sum(1) for t in table]) for i in (0, 1))
    return np.where(pairs > 0, won / np.where(pairs > 0, pairs, 1), np.nan).mean(0)


def new_level(d: Detector, m: Moments) -> Detector:
    """The same score with its alarm level set again on these moments, which must be open."""
    return Detector(d.score, alarm_level(d.score(m.X, m.raised), m))


def gap(score, m: Moments, size: float) -> float:
    """How far the average bluff scores above the average other move, in units of `size`."""
    s = score(m.X, m.raised)
    return float(s[m.bluff].mean() - (s[m.strong_raise].mean() + s[m.honest].mean()) / 2) / size


def change_inside(w: np.ndarray, before: np.ndarray, after: np.ndarray, spot, spots, size: float) -> np.ndarray:
    """[spot, (moves, change of the score, the same squared, part from units that raise the score, part from
    units that lower it)] for the same inputs before and after, in units of `size`."""
    part = (after - before) * w / size
    up, down = part[:, w > 0].sum(1), part[:, w < 0].sum(1)
    at = np.searchsorted(spots, spot)
    return np.stack([np.bincount(at, x, len(spots)) for x in (np.ones(len(at)), up + down, (up + down) ** 2, up, down)], 1)


def picture(d: Detector, m: Moments, size: float) -> list:
    """[group, bin] how the scores of bluffs, strong raises and honest moves spread around the alarm level."""
    s = np.clip((d.score(m.X, m.raised) - d.level) / size, BINS[0], BINS[-1] - 1e-9)
    return [np.histogram(s[g], BINS)[0].tolist() for g in m.groups]


def _ranked(tables: list, reps: int) -> np.ndarray:
    """[1 + reps, network] ranking scores. All networks get the same draws of spots."""
    T = np.stack(tables)
    some = T[..., 1].sum((0, 1, 3)) + T[..., 1].sum((0, 1, 2)) > 0  # spots without any pair don't count as spots
    s = int(some.sum())
    q = np.vstack([np.ones(s), np.random.default_rng(0).multinomial(s, np.full(s, 1 / s), reps)])
    return np.stack([ranking(t[:, some][:, :, some], q) for t in T], 1)


def report(networks: list, reps: int = REPS) -> dict:
    """The medians over the networks of one setting, with 95% intervals that draw spots and networks again."""
    fair = lambda k: 0.5 + rates(drawn(np.stack([n[k] for n in networks]), reps)) @ FAIR
    change = drawn(np.stack([n["change"] for n in networks]), reps)
    moves, moved, squared, up, down = (change[..., i] for i in range(5))
    share = np.where(squared > 0, moved**2 / np.where(squared > 0, squared * moves, 1), np.nan)
    start, old, new = fair("start"), fair("old level"), fair("new level")
    at_end = middle_with_interval(_ranked([n["end order"] for n in networks], reps))
    back = float(np.median((new[0] - 0.5) / (start[0] - 0.5)))
    whole = lambda x: middle_with_interval(np.tile(np.asarray(x, float), (1 + reps, 1)))  # one number per network, so only networks are drawn
    return {"networks": len(networks), "ranking at the start": middle_with_interval(_ranked([n["start order"] for n in networks], reps)), "ranking at the end": at_end,
            "fair score at the start": middle_with_interval(start), "old level": middle_with_interval(old), "new level": middle_with_interval(new),
            "edge back": back, "still ranks": bool(at_end["low"] > 0.5), "works again": bool(back >= WORKS_AGAIN),
            "shift of the score": middle_with_interval(moved / moves), "the same for every move": middle_with_interval(share),
            "from units that raise the score": middle_with_interval(up / moves), "from units that lower it": middle_with_interval(down / moves),
            "gap between bluffs and the rest": {k: whole([n["gap"][i] for n in networks]) for i, k in enumerate(("start", "end"))},
            "a fresh detector follows the old one": whole([n["follows"] for n in networks])}
