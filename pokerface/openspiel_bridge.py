"""Hand our strategies to OpenSpiel so its own code can score them."""

from __future__ import annotations

import numpy as np
import pyspiel
from open_spiel.python import policy as os_policy
from open_spiel.python.algorithms import exploitability as os_exploit

from .tree import DECISION, Game


def _leduc_key(state) -> tuple:
    """(own rank, board rank, betting) read from OpenSpiel's raw history."""
    h = state.history()
    me = state.current_player()
    cards, moves = h[:2], h[2:]
    rounds, board = [[]], -1
    facing = False
    k = 0
    while k < len(moves):
        a = moves[k]
        over = a == 1 and (facing or len(rounds[-1]) > 0)
        rounds[-1].append(a)
        facing = a == 2
        k += 1
        if over and len(rounds) == 1 and k < len(moves) + 1 and k < len(moves):
            board = moves[k] // 2
            rounds.append([])
            facing = False
            k += 1
    return cards[me] // 2, board, tuple(tuple(r) for r in rounds)


def leduc_policy(game: Game, sigma: np.ndarray):
    """Our 3-rank Leduc strategy as an OpenSpiel TabularPolicy."""
    assert game.meta["ranks"] == 3, "OpenSpiel's leduc_poker has 3 ranks"
    index = {(n.board, n.history): i for i, n in enumerate(game.nodes) if n.kind == DECISION}
    os_game = pyspiel.load_game("leduc_poker")
    pol = os_policy.TabularPolicy(os_game)
    for row, state in enumerate(pol.states):
        hand, board, hist = _leduc_key(state)
        i = index[(board, hist)]
        node = game.nodes[i]
        assert node.player == state.current_player()
        assert list(node.actions) == state.legal_actions(), (hist, state.legal_actions())
        probs = np.zeros(pol.action_probability_array.shape[1])
        probs[list(node.actions)] = sigma[i, hand, : len(node.actions)]
        pol.action_probability_array[row] = probs / probs.sum()
    return os_game, pol


def openspiel_exploitability(os_game, pol) -> float:
    return float(os_exploit.exploitability(os_game, pol))


def universal_leduc(ranks: int, bets: tuple):
    """Leduc with any number of ranks and any bet sizes, on OpenSpiel's general poker engine."""
    return pyspiel.load_game("universal_poker", {
        "betting": "limit", "numPlayers": 2, "numRounds": 2, "blind": "1 1", "firstPlayer": "1 1",
        "raiseSize": f"{bets[0]} {bets[1]}", "maxRaises": "2 2", "numSuits": 2, "numRanks": ranks,
        "numHoleCards": 1, "numBoardCards": "0 1", "bettingAbstraction": "fcpa"})
