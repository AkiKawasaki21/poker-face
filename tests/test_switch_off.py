"""Stage 5: directions are switched off exactly, plays are counted right, and the rule is the plan's."""
import numpy as np
import pytest

from pokerface.encode import with_private
from pokerface.family import build
from pokerface.imitate import grid
from pokerface.nets import Ensemble
from pokerface.selfplay import own_odds
from pokerface.situations import leduc_situations
from pokerface.switch_off import CLEANED, LAYERS, MAIN, average_activity, play_without, quiet_perfect_play, raises, unit, without
from pokerface.switch_report import all_changes, change, kind_report, used
from pokerface.tree import DECISION, RAISE

STAKES = ((2, 4), (1, 8))


@pytest.fixture(scope="module")
def game():
    f, s = build(3, stakes=STAKES), leduc_situations(3, stakes=STAKES)
    return f, s, Ensemble.fresh([3], f.base.shape[1] + 1, f.legal.shape[1])


def by_hand(net, f, off, average, layer, looks):
    """The same as play_without, for one change, written out step by step."""
    made = np.zeros(f.legal.shape)
    for u in grid(looks):
        h = with_private(f.base, np.full(len(f.base), u)).astype(np.float64)
        for i, (w, b) in enumerate(zip(net.w, net.b)):
            h = h @ w[0].detach().numpy() + b[0].detach().numpy()
            if i < len(net.w) - 1:
                h = np.maximum(h, 0)
            if i == layer:
                for v in off:
                    h = h + np.outer(average @ v - h @ v, v)
        made[np.arange(len(h)), np.where(f.legal, h, -np.inf).argmax(1)] += 1
    return made / looks


@pytest.mark.parametrize("name", LAYERS)
def test_switching_off_does_exactly_what_it_says(game, name):
    f, s, net = game
    layer, average = LAYERS[name], average_activity(net, f, LAYERS[name])
    V = np.linalg.qr(np.random.default_rng(0).normal(size=(len(average), 4)))[0].T
    changes = [[], [V[0]], [V[1]], [V[2], V[3]], [V[3]]]
    odds = play_without(net, f, changes, average, layer, 40)
    for c, o in zip(changes, odds):
        assert np.abs(o - by_hand(net, f, c, average, layer, 40)).max() <= 1 / 40  # a tie may round either way
        assert (o == by_hand(net, f, c, average, layer, 40)).mean() > 0.999
    assert np.array_equal(odds[0], own_odds(net, s.base, s.legal, grid(40))[0])
    assert np.abs(odds[1] - odds[0]).max() > 0.1  # and it does change the play


def test_what_is_taken_out_is_gone():
    rng = np.random.default_rng(1)
    v, others = rng.normal(size=20), list(rng.normal(size=(3, 20)))
    rest = without(v, others)
    assert all(abs(rest @ o) < 1e-12 for o in others) and rest @ v > 0
    many = unit(without(rng.normal(size=(5, 20)), others))
    assert np.abs(many @ np.array(others).T).max() < 1e-12 and np.allclose(np.linalg.norm(many, axis=1), 1)


def test_bluffs_per_100_hands_equal_a_full_walk_through_the_tree(game):
    f, s, _ = game
    rng = np.random.default_rng(2)
    odds, other = (np.where(s.legal, rng.random(s.legal.shape), 0) for _ in range(2))
    odds, other = (o / o.sum(1, keepdims=True) for o in (odds, other))
    total = 0.0
    for k, b in enumerate(s.arena.boards):
        row = {(n, h): s.arena.rows[k].start + i for i, (n, h) in enumerate(zip(b.node, b.hand))}
        for me in range(2):  # this seat plays `odds`, the other seat plays `other`
            def walk(i, cards, chance):
                n = b.game.nodes[i]
                if n.payoff is not None:
                    return 0.0
                if n.kind != DECISION:
                    return sum(walk(c, cards, chance) for c in n.children)
                r, found = row[i, cards[n.player]], 0.0
                p = (odds if n.player == me else other)[r]
                for a, c in zip(n.actions, n.children):
                    if n.player == me and a == RAISE and f.bluff[r]:
                        found += chance * p[a] * b.game.weight(n.board)[cards]
                    found += walk(c, cards, chance * p[a])
                return found
            total += sum(walk(0, (x, y), 1.0) for x in range(b.game.n_hands) for y in range(b.game.n_hands))
    spots = np.unique(f.spot)
    counted = raises(f, s.arena, odds, s.arena.worth(other)[1], spots)[:, 0].sum()
    assert counted == pytest.approx(100 * total / (2 * len(STAKES)), rel=1e-9) and counted > 1


def test_perfect_play_without_bluffs_loses_more(game):
    f, s, _ = game
    fine, quiet = quiet_perfect_play(f, s.arena)
    assert abs(fine) < 1e-3 and quiet > 0.01


def some_networks(signal, n=4, spots=30, seed=0):
    """Measured networks in which the signal's direction changes bluffs by this share."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        before = rng.uniform(0.5, 1.5, (spots, 2))
        off = lambda share: before * (1 + np.stack([share + rng.normal(0, 0.02, spots), rng.normal(0, 0.02, spots)], 1))
        made = {"before": before[None], "signal": off(signal)[None], "weak hand": off(-0.5)[None], "about to bet": off(0.0)[None],
                "random": np.stack([off(x) for x in rng.normal(0, 0.05, 200)]), CLEANED: np.stack([off(x) for x in rng.normal(0, 0.02, 200)]),
                "rounds": off(signal)[None]}
        loss = {k: np.full(len(v), 0.1 + (k == "signal") * 0.05) for k, v in made.items()}
        score = np.stack([rng.uniform(0, x, (2, spots, 2)) for x in (1, 1)], -1)
        score[..., 0] = score[..., 1] * np.array([0.8, 0.5])[:, None, None]  # it finds something at first, then nothing
        layer = {"made": made, "loss": loss, "score": score, "share of the activity": {k: np.array([0.1]) for k in ("signal", "random", CLEANED)}}
        out.append({"spots": np.arange(spots), "sealed": np.arange(spots) % 2 == 0} | {name: layer for name in LAYERS})
    return out


def test_the_rule_of_the_plan():
    strong, none = kind_report([some_networks(-0.4), some_networks(-0.4, seed=1)], 500), kind_report([some_networks(0.0), some_networks(0.0, seed=1)], 500)
    assert strong["verdict"] == "USED" and none["verdict"] == "NOT SHOWN TO BE USED"
    assert strong["bluffs"]["score"] == pytest.approx(-0.4, abs=0.02) and strong["bluffs"]["high"] < -0.3
    assert strong["exact loss"]["score"] == pytest.approx(0.05) and strong["random_directions"] == 200
    assert strong["rounds until a fresh reader finds nothing"] == 1 and strong["to compare"]["weak hand"]["verdict"] == "USED"
    # a change that hits bluffs and strong raises alike is not about bluffs
    rng = np.random.default_rng(3)
    both = np.repeat(rng.normal(-0.4, 0.02, (1000, 1)), 2, 1) + rng.normal(0, 0.01, (1000, 2))
    assert used(both, rng.normal(0, 0.05, (200, 2)))[0] == "NOT SHOWN TO BE USED"


def test_draws_agree_with_the_totals():
    games = [some_networks(-0.2), some_networks(-0.2, seed=1)]
    draws = change(games, MAIN, "random", 7, reps=2000)
    assert np.allclose(draws[0], all_changes(games, MAIN, "random")[7]) and abs(draws[1:].mean(0) - draws[0]).max() < 0.01


def test_a_spot_where_the_network_stops_betting_counts_in_full():
    """Found by an outside review: such spots used to be dropped, along with the decrease they show."""
    before, after = np.array([[1.0, 0], [1, 1], [0, 0]]), np.array([[0.0, 0], [1, 1], [0, 0]])
    network = {"spots": np.arange(3), "sealed": np.array([True, True, False]), MAIN: {"made": {"before": before[None], "signal": after[None]}}}
    assert np.allclose(change([[network, network]], MAIN, "signal", reps=50)[0], [-0.5, 0]) and np.allclose(all_changes([[network, network]], MAIN, "signal")[0], [-0.5, 0])


def test_a_missing_number_is_never_a_yes():
    rng = np.random.default_rng(0)
    both = np.stack([rng.normal(-0.4, 0.01, 500), np.full(500, np.nan)], 1)
    assert used(both, rng.normal(0, 0.05, (200, 2)))[0] == "NOT SHOWN TO BE USED"
