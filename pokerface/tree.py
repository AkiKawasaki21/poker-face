"""Two-player card/dice games written as a *public* tree.

Every node is a public situation (what both players can see). Private hands are
handled as vectors, so one node covers all hands at once. Luck (the deal and the
public card) is folded into the terminal payoff matrices.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DECISION, TERMINAL, CHANCE = 0, 1, 2
FOLD, CALL, RAISE = 0, 1, 2  # same numbering as OpenSpiel's Leduc
STANDARD = (2, 4)  # the author's stakes: bets of 2, then 4
STAKES = tuple((a, b) for a in (1, 2, 3) for b in (2, 4, 6, 8))  # includes the standard ones


@dataclass(frozen=True)
class Node:
    kind: int
    player: int  # who acts; -1 for terminal and chance nodes
    history: tuple  # public actions so far (Leduc: one tuple per round)
    board: int  # public card rank, -1 when none is showing
    actions: tuple = ()
    children: tuple = ()
    payoff: np.ndarray | None = None  # chips won by player 0, [hand0, hand1]


@dataclass(frozen=True)
class Game:
    name: str
    n_hands: int
    n_actions: int
    nodes: tuple
    deal: np.ndarray  # P(hand0, hand1)
    board_given_deal: np.ndarray | None  # P(board | hand0, hand1), [board, h0, h1]
    meta: dict = field(default_factory=dict)

    def weight(self, board: int) -> np.ndarray:
        """P(hand0, hand1 and this board); just P(deal) before the board shows."""
        if board < 0 or self.board_given_deal is None:
            return self.deal
        return self.deal * self.board_given_deal[board]

    @property
    def decision_ids(self) -> np.ndarray:
        return np.array([i for i, n in enumerate(self.nodes) if n.kind == DECISION])


def leduc(ranks: int = 3, bets: tuple = (2, 4), max_raises: int = 2) -> Game:
    """Leduc poker with `ranks` ranks and 2 suits. Suits never matter."""
    n_cards = 2 * ranks
    left = 2.0 * np.ones((ranks, ranks)) - np.eye(ranks)
    deal = (2.0 / n_cards) * left / (n_cards - 1)
    counts = 2.0 * np.ones((ranks, ranks, ranks))  # [board, h0, h1]
    for r in range(ranks):
        counts[r, r, :] -= 1
        counts[r, :, r] -= 1
    board_given_deal = np.clip(counts, 0, None) / (n_cards - 2)

    def score(board: int) -> np.ndarray:
        return np.array([ranks + h if h == board else h for h in range(ranks)])

    nodes: list = []

    def add(node: Node) -> int:
        nodes.append(node)
        return len(nodes) - 1

    def build(rnd, board, hist, pot, player, raises, facing) -> int:
        """facing: True when there is a bet to call."""
        idx = add(None)  # reserve the slot so parents come before children
        actions = ((FOLD,) if facing else ()) + (CALL,) + ((RAISE,) if raises < max_raises else ())
        children = tuple(step(rnd, board, hist, pot, player, raises, facing, a) for a in actions)
        nodes[idx] = Node(DECISION, player, hist, board, actions, children)
        return idx

    def step(rnd, board, hist, pot, player, raises, facing, action) -> int:
        new_hist = hist[:-1] + (hist[-1] + (action,),)
        opp = 1 - player
        if action == FOLD:
            sign = -1.0 if player == 0 else 1.0
            pay = np.full((ranks, ranks), sign * pot[player])
            return add(Node(TERMINAL, -1, new_hist, board, payoff=pay))
        if action == RAISE:
            new_pot = list(pot)
            new_pot[player] = pot[opp] + bets[rnd]
            return build(rnd, board, new_hist, tuple(new_pot), opp, raises + 1, True)
        matched = list(pot)
        matched[player] = pot[opp]
        round_over = facing or len(hist[-1]) > 0
        if not round_over:
            return build(rnd, board, new_hist, tuple(matched), opp, raises, False)
        if rnd == 0:
            idx = add(None)
            kids = tuple(
                build(1, b, new_hist + ((),), tuple(matched), 0, 0, False) for b in range(ranks)
            )
            nodes[idx] = Node(CHANCE, -1, new_hist, -1, tuple(range(ranks)), kids)
            return idx
        s = score(board)
        pay = matched[0] * np.sign(s[:, None] - s[None, :]).astype(float)
        return add(Node(TERMINAL, -1, new_hist, board, payoff=pay))

    build(0, -1, ((),), (1, 1), 0, 0, False)
    return Game(
        f"leduc{ranks}", ranks, 3, tuple(nodes), deal, board_given_deal,
        {"ranks": ranks, "bets": bets, "max_raises": max_raises, "kind": "leduc"},
    )


def leduc_showdown_equity(ranks: int) -> np.ndarray:
    """[board, h0, h1] -> 1 if hand0 wins, 0.5 for a tie, 0 if it loses."""
    out = np.zeros((ranks, ranks, ranks))
    for b in range(ranks):
        s = np.array([ranks + h if h == b else h for h in range(ranks)])
        out[b] = 0.5 * (1 + np.sign(s[:, None] - s[None, :]))
    return out


def liars_dice(sides: int = 6) -> Game:
    """Liar's Dice, one die each. A bid is "at least q dice show face f"; the top
    face is wild. Bids must go up. Calling "liar" ends the game: the bidder wins if
    the bid is true. Same rules and numbering as OpenSpiel's `liars_dice`."""
    n_bids = 2 * sides
    challenge = n_bids
    die = np.arange(sides)
    wild = sides - 1

    def bid_true(bid: int) -> np.ndarray:
        need, face = bid // sides + 1, bid % sides
        shows = ((die == face) | (die == wild)).astype(int)
        return shows[:, None] + shows[None, :] >= need

    nodes: list = []

    def build(hist: tuple, player: int) -> int:
        idx = len(nodes)
        nodes.append(None)
        last = hist[-1] if hist else -1
        actions = tuple(range(last + 1, n_bids)) + ((challenge,) if hist else ())
        kids = []
        for a in actions:
            if a == challenge:
                bidder_wins = np.where(bid_true(last), 1.0, -1.0)
                pay = bidder_wins if player == 1 else -bidder_wins
                nodes.append(Node(TERMINAL, -1, (hist + (a,),), -1, payoff=pay))
                kids.append(len(nodes) - 1)
            else:
                kids.append(build(hist + (a,), 1 - player))
        nodes[idx] = Node(DECISION, player, (hist,), -1, actions, tuple(kids))
        return idx

    build((), 0)
    return Game(
        "liars_dice", sides, n_bids + 1, tuple(nodes), np.full((sides, sides), 1 / sides**2), None,
        {"kind": "dice", "sides": sides, "n_bids": n_bids, "challenge": challenge},
    )
