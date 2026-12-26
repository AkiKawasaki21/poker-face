"use strict";
/* The game, the networks and the meters. Nothing here touches the page or asks a server for anything.
   stage7/run_page.mjs runs exactly this text in an empty sandbox and compares it with Python. */
const Engine = (() => {
  const FOLD = 0, CALL = 1, RAISE = 2;
  const SLOTS = 4; // longest betting round: check, raise, raise, call

  /* ---------- the game ---------- */
  // A state is what both players can see. pot: chips paid by each player.
  const start = (rules) => ({ board: -1, rounds: [[]], pot: [rules.ante, rules.ante], player: 0, raises: 0, facing: false, waits: false, over: false, folded: -1 });

  const legal = (rules, s) => (s.over || s.waits ? [] : [...(s.facing ? [FOLD] : []), CALL, ...(s.raises < rules.maxRaises ? [RAISE] : [])]);

  const act = (rules, s, a) => {
    if (!legal(rules, s).includes(a)) throw new Error("not a legal move");
    const me = s.player, other = 1 - me, last = s.rounds.length - 1, before = s.rounds[last];
    const rounds = [...s.rounds.slice(0, last), [...before, a]];
    if (a === FOLD) return { ...s, rounds, over: true, folded: me };
    const paid = s.pot[other] + (a === RAISE ? rules.bets[last] : 0);
    const pot = s.pot.map((x, i) => (i === me ? paid : x));
    if (a === RAISE) return { ...s, rounds, pot, player: other, raises: s.raises + 1, facing: true };
    if (!s.facing && before.length === 0) return { ...s, rounds, pot, player: other };
    return last === 0 ? { ...s, rounds, pot, waits: true, facing: false } : { ...s, rounds, pot, over: true, facing: false };
  };

  const turnUp = (s, rank) => ({ ...s, board: rank, rounds: [...s.rounds, []], player: 0, raises: 0, facing: false, waits: false });

  const worth = (rules, board, rank) => (rank === board ? rules.ranks.length + rank : rank);

  // Chips won by player 0. cards: the rank each player holds.
  const payoff = (rules, s, cards) => {
    if (s.folded >= 0) return s.folded === 0 ? -s.pot[0] : s.pot[1];
    return s.pot[0] * Math.sign(worth(rules, s.board, cards[0]) - worth(rules, s.board, cards[1]));
  };

  /* ---------- the networks ---------- */
  const unpack = (text, Kind) => {
    const raw = atob(text), bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i += 1) bytes[i] = raw.charCodeAt(i);
    return new Kind(bytes.buffer);
  };

  const open = (packed) => ({
    layers: packed.layers.map((l) => ({ w: unpack(l.w, Float32Array), b: unpack(l.b, Float32Array) })),
    meters: Object.fromEntries(Object.entries(packed.meters).map(([k, m]) => [k, { ...m, w: unpack(m.w, Float64Array) }])),
    wins: unpack(packed.wins, Uint8Array),
    bluffs: packed.bluffs,
  });

  // What the network sees: own card, table card, the betting so far, the bet sizes, and its private number.
  const see = (rules, s, card, u) => {
    const R = rules.ranks.length, base = 2 * R + 1, x = new Float32Array(base + 2 * SLOTS * 2 + 3);
    x[card] = 1;
    x[R + (s.board >= 0 ? s.board : R)] = 1;
    s.rounds.forEach((acts, r) => acts.forEach((a, i) => { x[base + r * SLOTS * 2 + i * 2 + (a === CALL ? 0 : 1)] = 1; }));
    x[x.length - 3] = rules.bets[0] / rules.betScale[0];
    x[x.length - 2] = rules.bets[1] / rules.betScale[1];
    x[x.length - 1] = u;
    return x;
  };

  const layer = ({ w, b }, x, bend) => {
    const out = new Float32Array(b.length), n = b.length;
    for (let j = 0; j < n; j += 1) {
      let sum = b[j];
      for (let i = 0; i < x.length; i += 1) sum += x[i] * w[i * n + j];
      out[j] = bend && sum < 0 ? 0 : sum;
    }
    return out;
  };

  // One decision: the move with the highest output, and the activity in the last hidden layer.
  const decide = (rules, net, s, card, u) => {
    let x = see(rules, s, card, u);
    const last = net.layers.length - 1;
    for (let k = 0; k < last; k += 1) x = layer(net.layers[k], x, true);
    const out = layer(net.layers[last], x, false);
    const move = legal(rules, s).reduce((best, a) => (out[a] > out[best] ? a : best));
    return { move, activity: x };
  };

  // How far a meter's score lies above its alarm level, in units of its usual spread. It rings above 0.
  const reading = (meter, activity) => {
    let score = meter.b;
    for (let i = 0; i < activity.length; i += 1) score += activity[i] * meter.w[i];
    return { rings: score > meter.level, height: (score - meter.level) / meter.spread };
  };

  /* ---------- the labels ---------- */
  const spot = (s) => `${s.board}/${s.rounds.map((r) => r.map((a) => "fcr"[a]).join("")).join("/")}`;

  // wins: how often this hand wins at showdown, in percent. bluff: would a raise here be a bluff?
  // Both are null in the few spots that the network never reaches when it plays itself.
  const label = (rules, net, spots, s, card) => {
    const i = spots.indexOf(spot(s)) * rules.ranks.length + card;
    const known = i >= 0 && net.bluffs[i] !== "?";
    return { wins: known ? net.wins[i] : null, bluff: known ? net.bluffs[i] === "1" : null };
  };

  return { FOLD, CALL, RAISE, start, legal, act, turnUp, payoff, open, decide, reading, label, spot };
})();
