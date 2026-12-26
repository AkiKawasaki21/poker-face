// Runs the page's own scripts, word for word as they stand in the HTML file, in an empty sandbox: no page,
// no files, no network. Reads {html, questions, chips, hands} from stdin and prints the answers.
import { readFileSync } from "node:fs";
import vm from "node:vm";

const { html, questions = [], chips = [], hands = [] } = JSON.parse(readFileSync(0, "utf8"));
const inside = (id) => {
  const found = html.match(new RegExp(`<script[^>]*\\bid="${id}"[^>]*>([\\s\\S]*?)</script>`));
  if (!found) throw new Error(`no script with the id ${id}`);
  return found[1];
};
const sandbox = vm.createContext({ atob, DATA: inside("networks") }, { codeGeneration: { strings: false, wasm: false } });
for (const id of ["engine", "hands"]) vm.runInContext(inside(id), sandbox);
vm.runInContext("globalThis.D = JSON.parse(DATA); globalThis.E = Engine; globalThis.Play = Hands(D);", sandbox);
const { E, D, Play } = sandbox;
const nets = Object.fromEntries(Object.entries(D.networks).map(([name, packed]) => [name, E.open(packed)]));
const letters = { f: E.FOLD, c: E.CALL, r: E.RAISE };
const pick = (s, chance) => { const can = E.legal(D.rules, s); return can[Math.floor(chance * can.length)]; };

/* single decisions */
const stateOf = ({ board, rounds }) => {
  let s = E.start(D.rules);
  rounds.forEach((acts, i) => {
    if (i) s = E.turnUp(s, board);
    for (const a of acts) s = E.act(D.rules, s, letters[a]);
  });
  return s.waits ? E.turnUp(s, board) : s;
};
const answersOf = (net) => {
  const meters = Object.entries(net.meters), out = { moves: [], alarms: {}, heights: {}, bluffs: [], wins: [] };
  for (const [m] of meters) { out.alarms[m] = []; out.heights[m] = []; }
  for (const q of questions) {
    const s = stateOf(q), { move, activity } = E.decide(D.rules, net, s, q.card, q.u), known = E.label(D.rules, net, D.spots, s, q.card);
    out.moves.push(move);
    for (const [m, meter] of meters) {
      const { rings, height } = E.reading(meter, activity);
      out.alarms[m].push(rings);
      out.heights[m].push(height);
    }
    out.bluffs.push(known.bluff === null ? null : known.bluff && move === E.RAISE);
    out.wins.push(known.wins);
  }
  return out;
};

/* hands with random moves on both sides: only the chips count */
const chipsOf = ({ cards, board, choices }) => {
  let s = E.start(D.rules);
  for (const c of choices) {
    if (s.over) break;
    if (s.waits) s = E.turnUp(s, board);
    s = E.act(D.rules, s, pick(s, c));
  }
  return s.over ? E.payoff(D.rules, s, cards) : null;
};

/* whole hands as the page plays them, and what it says afterwards. Without a seat the network plays itself. */
const handOf = ({ network, red, seat, cards, board, choices, us }) => {
  const net = nets[network], numbers = us[Symbol.iterator](), chances = choices[Symbol.iterator]();
  const chance = () => numbers.next().value;
  const told = (moves) => ({
    kinds: moves.map((m) => m.kind), truth: Play.truth(moves), why: Play.reasons(moves).map(({ key, kind, round, pair, wins }) => [key, kind, round, pair, wins]),
    pens: Object.fromEntries(["blue", "red"].map((pen) => [pen, { verdict: Play.verdict(moves, pen), counted: Play.counted(Play.NOTHING, moves, pen) }])),
  });
  if (seat === null) return told(Play.itself(net, cards, board, chance, red));
  let hand = Play.begin(seat, cards[1 - seat], cards[seat], board);
  for (let next = Play.next(hand); next !== "over"; next = Play.next(hand)) {
    if (next === "table") hand = Play.turnUp(hand);
    else if (next === "network") hand = Play.network(hand, net, chance(), red);
    else hand = Play.visitor(hand, pick(hand.s, chances.next().value));
  }
  return { ...told(hand.moves), won: Play.won(hand), ending: Play.ending(hand) };
};

process.stdout.write(JSON.stringify({
  answers: Object.fromEntries(Object.entries(nets).map(([name, net]) => [name, answersOf(net)])),
  chips: chips.map(chipsOf), hands: hands.map(handOf),
}));
