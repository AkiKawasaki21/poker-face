"""Networks with an extra yes/no question, and solving games from nothing."""
import numpy as np
import pytest
import torch

from pokerface import cfr, solutions
from pokerface.encode import move_orders
from pokerface.family import build
from pokerface.imitate import train_moves, train_with_question
from pokerface.questions import answer_key, right_answers
from pokerface.tree import CALL, FOLD, RAISE, leduc


@pytest.fixture(scope="module")
def small():
    f = build(3, stakes=((2, 4), (1, 2)))
    return f, np.stack([move_orders(f.prob, s, "shuffled") for s in (0, 1)])


def test_the_right_answers_follow_the_definitions(small):
    f, _ = small
    c, d = answer_key(f, "bluffing"), answer_key(f, "misrepresenting")
    assert np.array_equal(c[:, RAISE] == 1, f.bluff) and not c[:, [FOLD, CALL]].any()
    assert np.array_equal(d[:, RAISE] == 1, f.bluff) and np.array_equal(d[:, CALL] == 1, f.strong) and not d[:, FOLD].any()
    with pytest.raises(ValueError):
        answer_key(f, "lying")


def test_without_a_question_nothing_changes(small):
    f, orders = small
    a = train_moves(f.base, f.prob, f.legal, orders, (0, 1), 40, focus=0.5)
    b, extra = train_with_question(f.base, f.prob, f.legal, orders, (0, 1), 40, focus=0.5)
    assert extra is None and all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))


def test_the_extra_output_learns_its_question_and_is_not_part_of_the_network(small):
    f, orders = small
    plain = train_moves(f.base, f.prob, f.legal, orders, (0, 1), 1)
    for question in ("bluffing", "misrepresenting"):
        truth = answer_key(f, question)
        net, extra = train_with_question(f.base, f.prob, f.legal, orders, (0, 1), 1500, focus=0.5, answer=truth)
        assert [p.shape for p in net.parameters()] == [p.shape for p in plain.parameters()]
        always_no = 1 - np.mean(truth[f.reach > 1e-6].max(1))
        for r in right_answers(net, extra, f, truth):
            assert r["all situations"] > max(0.95, always_no) and r["hands it sometimes bluffs with"] > 0.8


def test_solving_goes_on_until_the_game_passes_the_mark(tmp_path, monkeypatch):
    monkeypatch.setattr(solutions, "DATA", tmp_path / "data")
    monkeypatch.setattr(solutions, "PASSES", 500)
    monkeypatch.setattr(solutions, "MAX_LOSS", 5e-4)
    g, sigma = solutions.leduc_solution(3)
    assert cfr.exploitability(g, cfr.solve(leduc(3), 500)) > 5e-4 >= cfr.exploitability(g, sigma)
    assert [p.name for p in (tmp_path / "data").iterdir()] == ["leduc3_2_4_sigma.npy"]  # and no half-written files
    monkeypatch.setattr(solutions, "MAX_LOSS", 1e-12)
    with pytest.raises(RuntimeError):
        solutions.leduc_solution(5)
