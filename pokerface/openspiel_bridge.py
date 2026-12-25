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


def leduc_table(game: Game, sigma: np.ndarray) -> tuple:
    """(OpenSpiel game, {situation: [(move, odds)]}) for our strategy at any size and stakes.
    One walk through the betting for every own card and public card, suits included."""
    os_game = universal_leduc(game.meta["ranks"], game.meta["bets"])
    index = {(n.board, n.history): i for i, n in enumerate(game.nodes) if n.kind == DECISION}
    n_cards, table = 2 * game.meta["ranks"], {}

    def walk(state, hist, board, cards):
        if state.is_terminal():
            return
        if state.is_chance_node():  # the public card
            for b in range(n_cards):
                if b not in cards:
                    walk(state.child(b), hist + ((),), b // 2, cards)
            return
        me = state.current_player()
        name = state.information_state_string()
        i = index[board, hist]
        node = game.nodes[i]
        assert node.player == me and list(node.actions) == state.legal_actions()
        odds = sigma[i, cards[me] // 2, : len(node.actions)]
        table[name] = [(int(a), float(p)) for a, p in zip(node.actions, odds / odds.sum())]
        for a in node.actions:
            walk(state.child(a), hist[:-1] + (hist[-1] + (a,),), board, cards)

    for own in range(n_cards):  # every own card meets every public card with one of two partners
        for other in ((own + 1) % n_cards, (own + 2) % n_cards):
            for deal in ((own, other), (other, own)):
                start = os_game.new_initial_state()
                for c in deal:
                    start.apply_action(c)
                walk(start, ((),), -1, deal)
    return os_game, table


def dice_table(game: Game, sigma: np.ndarray) -> tuple:
    """The same for Liar's Dice."""
    table = {}
    for i in game.decision_ids:
        n = game.nodes[i]
        said = "".join(f" {b // 6 + 1}-{b % 6 + 1}" for b in n.history[0])
        for die in range(game.n_hands):
            odds = sigma[i, die, : len(n.actions)]
            table[f"{die + 1}{said}"] = [(int(a), float(p)) for a, p in zip(n.actions, odds / odds.sum())]
    return pyspiel.load_game("liars_dice"), table


def score(os_game, table: dict) -> tuple:
    """(exact loss, value for player 1) worked out by OpenSpiel's own code."""
    policy = pyspiel.TabularPolicy(table)
    value = pyspiel.expected_returns(os_game.new_initial_state(), policy, -1, True)
    return pyspiel.nash_conv(os_game, table) / 2, float(value[0])
