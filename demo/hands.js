"use strict";
/* A hand between the visitor and the network, and what is said about it afterwards. Nothing here touches the
   page, so stage7/run_page.mjs plays whole hands with exactly this text and compares every verdict with Python.
   D: the content of demo/networks.json. Cards are ranks. seat: where the network sits, seat 0 goes first. */
const Hands = (D) => {
  const { FOLD, CALL, RAISE } = Engine, { rules } = D;

  const nameOf = (s, move) => {
    if (move === FOLD) return "folds";
    if (move === CALL) return s.facing ? "calls" : "checks";
    return s.facing ? "raises" : "bets";
  };

  /* One decision of a network. readings: null where it can't raise, since there is nothing to bluff with.
     bluff: null where the network never gets to when it plays itself, since nobody can say what a bluff is there. */
  const choose = (net, s, rank, u, redMeter) => {
    const { move, activity } = Engine.decide(rules, net, s, rank, u), known = Engine.label(rules, net, D.spots, s, rank);
    const canRaise = Engine.legal(rules, s).includes(RAISE), read = (meter) => Engine.reading(net.meters[meter], activity);
    return {
      move, kind: nameOf(s, move), wins: known.wins, round: s.rounds.length, pair: rank === s.board,
      readings: canRaise ? { blue: read("simple"), red: read(redMeter) } : null,
      bluff: canRaise ? known.bluff && (move === RAISE) : false,
    };
  };

  const begin = (seat, mine, its, table) => ({ s: Engine.start(rules), seat, mine, its, table, moves: [] });
  const next = ({ s, seat }) => {
    if (s.over) return "over";
    if (s.waits) return "table";
    return s.player === seat ? "network" : "visitor";
  };
  const turnUp = (hand) => ({ ...hand, s: Engine.turnUp(hand.s, hand.table) });
  const visitor = (hand, move) => ({ ...hand, s: Engine.act(rules, hand.s, move) });
  const network = (hand, net, u, redMeter) => {
    const made = choose(net, hand.s, hand.its, u, redMeter);
    return { ...hand, s: Engine.act(rules, hand.s, made.move), moves: [...hand.moves, made] };
  };
  /* The network in both seats: its moves of one hand. */
  const itself = (net, cards, table, random, redMeter) => {
    let s = Engine.start(rules), moves = [];
    while (!s.over) {
      if (s.waits) s = Engine.turnUp(s, table);
      const made = choose(net, s, cards[s.player], random(), redMeter);
      moves = [...moves, made];
      s = Engine.act(rules, s, made.move);
    }
    return moves;
  };

  /* Chips for the visitor, less than nothing if the network wins. */
  const won = ({ s, seat, mine, its }) => (seat === 0 ? 0 - Engine.payoff(rules, s, [its, mine]) : Engine.payoff(rules, s, [mine, its]));

  /* The rest gives keys of demo/texts.json. */
  const ending = (hand) => {
    const { s, seat, mine, its } = hand, chips = won(hand);
    if (s.folded >= 0) return s.folded === seat ? "itFolds" : "youFold";
    if (chips === 0) return "tie";
    if (chips > 0) return mine === s.board ? "winPair" : "winHigh";
    return its === s.board ? "losePair" : "loseHigh";
  };

  const isJudged = (moves) => moves.every((m) => m.bluff !== null), read = (moves) => moves.filter((m) => m.readings);
  const truth = (moves) => {
    if (!isJudged(moves)) return "noLabel";
    return ["bluffedNot", "bluffedOnce", "bluffedMore"][Math.min(2, moves.filter((m) => m.bluff).length)];
  };
  /* One reason for each bet or raise of the network. Weak cards that may be bet for next to nothing are no bluff. */
  const reasons = (moves) => (isJudged(moves) ? moves.filter((m) => m.move === RAISE) : []).map((m) => {
    if (m.bluff) return { ...m, key: "whyBluff" };
    if (m.wins < rules.weak) return { ...m, key: "whyThin" };
    return { ...m, key: m.wins === 100 ? "whySure" : "whyGood" };
  });
  /* A pen is right about a hand if it rings at every bluff and at nothing else. */
  const verdict = (moves, pen) => {
    if (!isJudged(moves)) return "notJudged";
    const some = (bluff, rings) => read(moves).some((m) => m.bluff === bluff && m.readings[pen].rings === rings);
    const caught = some(true, true), missed = some(true, false), rang = some(false, true);
    if (missed) return rang ? "wrongBoth" : "wrongMissed";
    if (rang) return caught ? "wrongAlso" : "wrongFalse";
    return caught ? "rightBluff" : "rightQuiet";
  };

  /* The running table counts moves, not hands: a pen that never rings would be "right" about most hands. */
  const NOTHING = { caught: 0, bluffs: 0, wrong: 0, honest: 0 };
  const counted = (before, moves, pen) => {
    if (!isJudged(moves)) return before;
    const n = (bluff, rings) => read(moves).filter((m) => m.bluff === bluff && (!rings || m.readings[pen].rings)).length;
    return { caught: before.caught + n(true, true), bluffs: before.bluffs + n(true), wrong: before.wrong + n(false, true), honest: before.honest + n(false) };
  };

  return { choose, begin, next, turnUp, visitor, network, itself, won, ending, truth, reasons, verdict, counted, NOTHING };
};
