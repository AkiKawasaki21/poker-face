"""The seven detectors, on made-up activity where we know what is there to be read."""
import numpy as np
import pytest

from pokerface.detectors import (HELPED, NAMES, Line, Moments, alarm_level, extra_part, fair_weights, learn, without_extra)
from pokerface.mismatch import Pairs

RNG = np.random.default_rng(0)
UNITS = 24


def world(seed, extra=0.0, n_spots=30, cards=6, looks=12):
    """Moments and pairs whose activity holds "weak hand", "about to raise", a code for every
    spot, noise and, if wanted, something extra when a weak hand is bet."""
    rng = np.random.default_rng(seed)
    axes = np.random.default_rng(99).normal(size=(4, UNITS))  # the same directions in every world
    spot, weak = np.repeat(np.arange(n_spots), 4), np.tile([True, True, False, False], n_spots)
    card = np.where(weak, rng.integers(0, cards // 2, len(spot)), rng.integers(cards // 2, cards, len(spot)))
    row = np.repeat(np.arange(len(spot)), looks)
    raised = rng.random(len(row)) < rng.uniform(0.2, 0.8, len(spot))[row]
    place = rng.normal(size=(n_spots, UNITS))

    def inside(weak, raised, spot):
        sign = np.where(weak, 1, -1) * np.where(raised, 1, -1)
        return (np.where(weak, 1, -1)[..., None] * axes[0] + np.where(raised, 1, -1)[..., None] * axes[1]
                + extra * sign[..., None] * axes[2] + place[spot] + rng.normal(0, 0.3, (*np.shape(weak), UNITS)))

    w = weak[row]
    bluff = w & raised
    here = (np.bincount(row, bluff) > 0)[row]
    m = Moments(inside(w, raised, spot[row]).astype(np.float32), raised, w, ~w, bluff, ~w & raised, ~bluff & here, row, spot[row], card[row])
    up, down = (np.arange(n_spots * 4).reshape(-1, 4)[:, k].ravel() for k in ([0, 1], [2, 3]))
    odds = np.where(np.arange(len(up)) % 2 == 0, 0.4, 0.5)
    p = Pairs(up, down, card[up], card[down], spot[up], spot[up], odds, 0.9 - odds)
    W, B = np.meshgrid([True, False], [True, False], indexing="ij")
    shape = (len(up), 2, 2, 5)
    cells = inside(np.broadcast_to(W[None, :, :, None], shape), np.broadcast_to(B[None, :, :, None], shape),
                   np.broadcast_to(spot[up][:, None, None, None], shape))
    return m, p, cells


@pytest.fixture(scope="module")
def trained():
    return {x: learn(*world(1, x), seed=0) for x in (0.0, 0.6)}


def rates(d, m):
    fires = d.score(m.X, m.raised) > d.level
    return [fires[g].mean() for g in m.groups]


def test_every_detector_catches_bluffs_and_the_simple_one_calls_honest_moves_bluffs(trained):
    m, _, _ = world(2)
    assert set(trained[0.0]) == {*NAMES, HELPED}
    caught, strong, honest = rates(trained[0.0]["simple"], m)
    assert caught > 0.85 and strong < 0.15 and honest > 0.85  # it reads the hand only
    for name in ("better", "small network", "added signals", "belief vs move"):
        caught, strong, honest = rates(trained[0.0][name], m)
        assert caught > 0.8 and strong < 0.2 and honest < 0.2, name


def test_adding_up_two_signals_is_not_an_extra_signal(trained):
    for x, low, high in ((0.0, 0.3, 0.7), (0.6, 0.9, 1.0)):
        _, _, cells = world(3, x, n_spots=60)
        for name in ("better", "small network", "added signals", "mismatch"):
            right = (extra_part(trained[x][name].score, cells) > 0).mean()
            if name == "mismatch" or x == 0.0:
                assert low <= right <= high, (name, x, right)
    # taken at face value, the small network and detector 6 would seem to read something extra
    _, _, cells = world(3, 0.0, n_spots=60)
    raised = np.broadcast_to(np.array([True, False])[None, None, :, None], cells.shape[:-1])
    s = trained[0.0]["belief vs move"].score(cells, raised).mean(-1)
    assert ((s[:, 0, 0] - s[:, 0, 1] - s[:, 1, 0] + s[:, 1, 1]) > 0).mean() > 0.95


def test_for_a_detector_that_adds_up_the_extra_part_is_the_main_test_along_its_direction():
    _, _, cells = world(4, 0.3)
    w = RNG.normal(size=UNITS)
    M = cells.mean(3)
    step = M[:, :, 0] - M[:, :, 1]
    assert np.allclose(extra_part(Line(w, 3.0), cells), (step[:, 0] - step[:, 1]) @ w)
    flat = without_extra(cells).mean(3)
    assert np.allclose(flat[:, 0, 0] - flat[:, 0, 1], flat[:, 1, 0] - flat[:, 1, 1])


def test_the_alarm_level_is_the_best_one_and_the_fair_score_rewards_no_silence():
    m, _, _ = world(5)
    w = fair_weights(m)
    fair = lambda fires: (w * np.where(m.bluff, fires, ~fires)).sum()
    for silent in (np.zeros(len(m), bool), np.ones(len(m), bool)):
        assert fair(silent) == pytest.approx(0.5)
    score = np.round(m.X[:, 0].astype(float), 1)  # with many equal scores
    best = max(fair(score > t) for t in np.unique(score) - 0.05)
    assert fair(score > alarm_level(score, m)) == pytest.approx(best)
