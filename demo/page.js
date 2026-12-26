"use strict";
/* What the visitor sees and does. The sentences stand in demo/texts.json, the game and the networks in
   engine.js, the course of a hand and its verdicts in hands.js, the chart in pens.js. */
(() => {
  const read = (id) => JSON.parse(document.getElementById(id).textContent);
  const TEXTS = read("texts"), D = read("networks"), RULES = D.rules, RANKS = RULES.ranks;
  const NETS = Object.fromEntries(Object.entries(D.networks).map(([k, n]) => [k, Engine.open(n)]));
  const [TAUGHT, HIDING] = Object.keys(D.networks);
  const { FOLD, CALL, RAISE } = Engine, Play = Hands(D);

  const $ = (id) => document.getElementById(id);
  const say = (key, values = {}) => TEXTS[key].replace(/\{([a-z]+)\}/g, (_, k) => values[k]);
  const rankName = (r) => TEXTS[`rank${RANKS[r]}`] ?? RANKS[r];
  const chips = (n) => say(n === 1 ? "chip" : "chips", { n });
  const random = () => crypto.getRandomValues(new Uint32Array(1))[0] / 2 ** 32;
  const pause = (ms) => new Promise((done) => { setTimeout(done, ms); });
  const add = (parent, tag, props = {}) => parent.appendChild(Object.assign(document.createElement(tag), props));
  const { NAMES: PENS, make: makeStrip, describe, small, calm } = Pens(say);
  // Switched off, but still there for the keyboard: a disabled button would lose its place.
  const isOff = (button) => button.getAttribute("aria-disabled") === "true", setOff = (button, off) => button.setAttribute("aria-disabled", String(off));
  const onPress = (button, go) => button.addEventListener("click", () => { if (!isOff(button)) go(); });

  /* ---------- cards ---------- */
  // A card is a number: its rank times the number of suits, plus the suit. Both suits are black, red belongs to the pen.
  const SUITS = ["\u2660\uFE0E", "\u2663\uFE0E"], rankOf = (card) => Math.floor(card / SUITS.length);
  /* A shuffled deck: every call takes one card. next: where chance comes from. */
  const shuffled = (next) => {
    const deck = Array.from({ length: RANKS.length * SUITS.length }, (_, i) => i);
    return () => deck.splice(Math.floor(next() * deck.length), 1)[0];
  };
  // state: up, down (its back), or none (an empty place)
  const showCard = (el, card, state) => {
    if (!el.firstChild) {
      add(el, "span", { className: "rank" });
      add(el, "span", { className: "suit" });
      el.setAttribute("role", "img");
    }
    const before = el.dataset.shows, shows = state === "up" ? `${state}${card}` : state;
    if (shows === before) return;
    el.querySelector(".rank").textContent = state === "up" ? RANKS[rankOf(card)] : "";
    el.querySelector(".suit").textContent = state === "up" ? SUITS[card % SUITS.length] : "";
    el.dataset.state = state;
    el.dataset.shows = shows;
    el.setAttribute("aria-label", state === "up" ? rankName(rankOf(card)) : say(state === "down" ? "hidden" : "nocard"));
    if (before && state !== "none" && !calm.matches) el.animate([{ transform: "scaleX(0)" }, { transform: "scaleX(1)" }], { duration: 340, easing: "cubic-bezier(0.16, 1, 0.3, 1)" });
  };

  const makeStage = (root) => {
    root.append($("stage").content.cloneNode(true));
    const seat = (name) => root.querySelector(`[data-seat="${name}"]`);
    return {
      strip: makeStrip(root.querySelector(".strip")),
      show: ({ its, mine, table, itsUp = false, paid }) => {
        showCard(seat("its").querySelector(".card"), its, itsUp ? "up" : "down");
        showCard(seat("mine").querySelector(".card"), mine, "up");
        showCard(seat("table").querySelector(".card"), table, table === null ? "none" : "up");
        seat("its").querySelector(".paid").textContent = say("paid", { n: paid.its });
        seat("mine").querySelector(".paid").textContent = say("paid", { n: paid.mine });
        seat("table").querySelector(".paid").textContent = say("pot", { n: paid.its + paid.mine });
      },
    };
  };

  /* A whole hand of the network against itself. */
  const itself = (net, redMeter, next) => {
    const take = shuffled(next), cards = [take(), take()].map(rankOf);
    return Play.itself(net, cards, rankOf(take()), next, redMeter);
  };

  /* ---------- the roll at the top: real readings of real hands ---------- */
  const seeded = (seed) => () => { // a small repeatable source of chance, so that everybody sees the same roll
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
  const unroll = () => {
    const strip = makeStrip($("roll"), { picture: true }), first = 3, enough = 26;
    const handsFrom = (seed) => {
      const next = seeded(seed);
      let hands = [], count = 0;
      while (count < enough) { const h = itself(NETS[TAUGHT], "better", next); hands = [...hands, h]; count += h.length; }
      return hands;
    };
    let seed = 1, hands = handsFrom(seed);
    while (!hands.flat().slice(0, first).some((m) => m.bluff)) hands = handsFrom((seed += 1)); // the first roll that shows a bluff on a phone, too
    hands.forEach((hand, i) => {
      if (i) strip.mark("");
      hand.forEach((m) => strip.add(m, true));
      strip.reveal(hand.length);
    });
    $("roll").querySelector(".scroller").scrollTo({ left: 0, behavior: "auto" });
  };

  /* ---------- one hand explained ---------- */
  const lesson = () => {
    const e = D.example, net = NETS[TAUGHT], stage = makeStage($("lesson-stage")), mine = e.mine * SUITS.length, its = e.its * SUITS.length + 1, table = e.board * SUITS.length;
    const deck = add($("lesson-stage"), "div", { className: "deck" });
    for (let i = 0; i < RANKS.length * SUITS.length; i += 1) showCard(add(deck, "div", { className: "card" }), Math.floor(i / RANKS.length) + (i % RANKS.length) * SUITS.length, "up");
    $("lesson-stage").prepend(deck);

    const dealt = Play.begin(1, e.mine, e.its, e.board), checked = Play.visitor(dealt, CALL), bet = Play.network(checked, net, e.bluff, "better");
    const called = Play.turnUp(Play.visitor(bet, CALL)), over = Play.network(Play.visitor(called, CALL), net, e.end, "better"), again = Play.network(checked, net, e.honest, "better");
    const words = { low: RANKS[0], high: rankName(RANKS.length - 1), mine: rankName(e.mine), its: rankName(e.its), bet: RULES.bets[0], wins: bet.moves[0].wins, chips: Play.won(over) };
    const steps = [
      { key: "Deck", deck: true },
      { key: "Deal", hand: dealt },
      { key: "Bet", hand: bet, silent: true },
      { key: "Pens", hand: bet },
      { key: "Call", hand: called, table },
      { key: "Show", hand: over, table, up: true },
      { key: "Again", hand: again, up: true, anew: true },
    ];
    const drawn = (step) => (step.silent || step.deck ? [] : step.hand.moves);
    let at = 0;
    const render = (alive) => {
      const step = steps[at], before = at > 0 ? drawn(steps[at - 1]).length : 0;
      $("step-count").textContent = say("stepOf", { i: at + 1, n: steps.length });
      $("step-title").textContent = say(`step${step.key}Title`);
      $("step-text").textContent = say(`step${step.key}`, words);
      setOff($("step-back"), at === 0);
      $("step-next").textContent = say(at === steps.length - 1 ? "stepPlay" : "stepNext");
      deck.hidden = !step.deck;
      for (const el of $("lesson-stage").children) if (el !== deck) el.hidden = Boolean(step.deck);
      if (step.deck) return;
      const { pot } = step.hand.s;
      stage.show({ its, mine, table: step.table ?? null, itsUp: step.up, paid: { mine: pot[0], its: pot[1] } });
      stage.strip.clear();
      drawn(step).forEach((m, i) => stage.strip.add(m, alive && (step.anew || i >= before)));
      if (step.up) stage.strip.reveal(drawn(step).length);
    };
    const move = (by) => { at += by; render(by > 0); };
    onPress($("step-back"), () => move(-1));
    onPress($("step-next"), () => {
      if (at < steps.length - 1) { move(1); return; }
      $("play").scrollIntoView();
      $("play").focus({ preventScroll: true });
    });
    render(false);
  };

  /* ---------- the game ---------- */
  const SETTLE = 350; // ms in which new buttons take no press: the second tap of a double tap was meant for the old ones
  const QUICK = Number($("quick").textContent.replace(/\D/g, ""));
  const NO_COUNT = { own: 0, quick: 0, up: 0, blue: Play.NOTHING, red: Play.NOTHING };
  const counted = (tally, moves) => ({ ...tally, blue: Play.counted(tally.blue, moves, "blue"), red: Play.counted(tally.red, moves, "red") });

  const game = () => {
    const stage = makeStage($("game-stage"));
    // cards: what lies on the table. hand: the course of the hand, in ranks. tallies: one per network and red pen.
    let hiding = false, fresh = false, hands = 0, run = 0, cards = null, hand = null, tallies = {};
    const net = () => NETS[hiding ? HIDING : TAUGHT], redMeter = () => (hiding && fresh ? "fresh" : "better");
    const which = () => `${hiding}${fresh}`, tally = () => tallies[which()] ?? NO_COUNT;
    /* What happened, and what comes next. Only what changes is written, so that it is read out once. */
    const tell = (happened, comes = "") => Object.entries({ say: happened, turn: comes }).forEach(([id, text]) => { if ($(id).textContent !== text) $(id).textContent = text; });

    const showTable = () => {
      const { s, seat } = hand;
      stage.show({ ...cards, table: s.board < 0 ? null : cards.table, itsUp: s.over, paid: { its: s.pot[seat], mine: s.pot[1 - seat] } });
    };
    const showTally = () => {
      const t = tally(), { rows } = $("tally"), empty = !t.own && !t.quick;
      PENS.forEach((pen, k) => {
        const c = t[pen], cells = rows[k].querySelectorAll("td"), of = (a, b) => (empty ? "\u2013" : say("ofCount", { a, b }));
        [of(c.caught, c.bluffs), of(c.wrong, c.honest)].forEach((text, i) => { cells[i].textContent = text; });
      });
      const some = (n) => say(n === 1 ? "countHand" : "countHands", { n });
      const score = t.up > 0 ? say("score", { n: chips(t.up) }) : t.up < 0 ? say("scoreDown", { n: chips(-t.up) }) : say("scoreEven");
      $("counted").textContent = empty ? say("emptyTally") : [say("counted", { own: some(t.own), quick: some(t.quick) }), t.own ? score : ""].join(" ");
    };

    /* Buttons under the text. The keyboard stays where it was. */
    const offer = (list) => {
      const had = $("moves").contains(document.activeElement), since = performance.now();
      $("moves").replaceChildren(...list.map(({ text, hint, main, go }) => {
        const b = Object.assign(document.createElement("button"), { type: "button", className: main ? "move main" : "move" });
        b.append(text, Object.assign(document.createElement("small"), { textContent: hint }));
        onPress(b, () => { if (performance.now() - since > SETTLE) go(); });
        return b;
      }));
      if (had) $("moves").querySelector("button").focus({ preventScroll: true });
    };
    $("moves").addEventListener("keydown", (event) => { if (event.repeat) event.preventDefault(); }); // a held key is one press
    const wait = () => $("moves").querySelectorAll("button").forEach((b) => setOff(b, true));
    const offerMoves = () => {
      const { s } = hand, size = RULES.bets[s.rounds.length - 1], owed = Math.abs(s.pot[0] - s.pot[1]);
      const pick = (move) => () => { hand = Play.visitor(hand, move); wait(); showTable(); bringIntoView(); go(""); };
      offer(Engine.legal(RULES, s).map((move) => {
        if (move === FOLD) return { text: say("fold"), hint: say("foldHint"), go: pick(move) };
        if (move === CALL) return { text: s.facing ? say("call", { n: owed }) : say("check"), hint: say(s.facing ? "callHint" : "checkHint"), go: pick(move) };
        return { text: say(s.facing ? "raise" : "bet", { n: size }), hint: say(s.facing ? "raiseHint" : "betHint"), go: pick(move) };
      }));
    };

    /* On a small screen the chart may lie behind the buttons. Then the table moves to the top. */
    const bringIntoView = () => {
      const chart = $("game-stage").querySelector(".strip").getBoundingClientRect(), buttons = document.querySelector(".console").getBoundingClientRect();
      if (small.matches && chart.bottom > buttons.top + 4) $("game-stage").scrollIntoView({ block: "start", behavior: calm.matches ? "auto" : "smooth" });
    };

    /* Go on until it is the visitor's turn or the hand is over. run: a newer hand stops an older one. */
    const go = async (before) => {
      const mineToRun = (run += 1), late = () => mineToRun !== run;
      let line = before;
      for (;;) {
        const next = Play.next(hand);
        if (next === "over") { finish(); return; }
        if (next === "visitor") { tell(line, say("yourTurn")); offerMoves(); return; }
        tell(line, next === "network" ? say("thinking") : "");
        await pause(next === "network" ? 700 : 450);
        if (late()) return;
        if (next === "table") {
          hand = Play.turnUp(hand);
          line = say("tableCard", { table: rankName(hand.table), who: say(hand.table === hand.mine ? "pairYou" : "pairNo") });
        } else {
          const size = RULES.bets[hand.s.rounds.length - 1];
          hand = Play.network(hand, net(), random(), redMeter());
          const made = hand.moves[hand.moves.length - 1];
          stage.strip.add(made);
          line = [say(`did_${made.kind}`, { n: chips(size) }), describe(made.readings)].join(" ");
        }
        showTable();
        tell(line);
        await pause(700);
        if (late()) return;
      }
    };

    const finish = () => {
      const { moves } = hand, won = Play.won(hand), words = { mine: rankName(hand.mine), its: rankName(hand.its), n: chips(Math.abs(won)) };
      showTable();
      stage.strip.reveal(moves.length);
      tell([say(Play.ending(hand), words), say(Play.truth(moves))].join(" "));
      PENS.forEach((pen) => {
        const row = $("verdict").querySelector(`.pen-${pen}`);
        row.querySelector("dt").textContent = say(pen);
        row.querySelector("dd").textContent = say(Play.verdict(moves, pen));
      });
      $("verdict").hidden = false;
      tallies = { ...tallies, [which()]: { ...counted(tally(), moves), own: tally().own + 1, up: tally().up + won } };
      showTally();
      offer([{ text: say("next"), hint: say("nextHint"), main: true, go: deal }]);
    };

    const deal = () => {
      const take = shuffled(random);
      hands += 1;
      cards = { mine: take(), its: take(), table: take() };
      hand = Play.begin(hands % 2, rankOf(cards.mine), rankOf(cards.its), rankOf(cards.table));
      $("verdict").hidden = true;
      if (!stage.strip.isEmpty()) stage.strip.mark(say("handMark", { n: hands }));
      showTable();
      wait();
      go(say(Play.next(hand) === "visitor" ? "youStart" : "itStarts", { mine: rankName(hand.mine) }));
    };

    const change = () => {
      $("hiding").setAttribute("aria-checked", String(hiding));
      $("hiding-help").textContent = say(!hiding ? "helpFirst" : fresh ? "helpFresh" : "helpHiding");
      $("fresh").hidden = !hiding;
      $("fresh").textContent = say(fresh ? "freshOff" : "freshOn");
      stage.strip.clear();
      showTally();
    };
    onPress($("hiding"), () => { hiding = !hiding; fresh = false; change(); deal(); });
    onPress($("fresh"), () => { fresh = !fresh; change(); deal(); });
    onPress($("quick"), () => {
      let t = tally();
      for (let i = 0; i < QUICK; i += 1) t = counted(t, itself(net(), redMeter(), random));
      tallies = { ...tallies, [which()]: { ...t, quick: t.quick + QUICK } };
      showTally();
    });
    change();
    deal();
  };

  /* The tab's icon is drawn here. Without one, a browser would ask the server for it. */
  const pen = (color, low) => `<path d="M4 ${low}c6 0 4-10 12-10s6 10 12 10" fill="none" stroke="${color}" stroke-width="3" stroke-linecap="round"/>`;
  const icon = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="6" fill="#fdfcf7"/>${pen("#2a6fbb", 15)}${pen("#d13f2f", 28)}</svg>`;
  add(document.head, "link", { rel: "icon", href: `data:image/svg+xml,${encodeURIComponent(icon)}` });

  const values = { low: RANKS[0], high: rankName(RANKS.length - 1), first: RULES.bets[0], second: RULES.bets[1], most: RULES.maxRaises };
  for (const key of ["ruleDeck", "ruleDeal", "ruleBets", "ruleWin"]) add($("rules"), "li", { textContent: say(key, values) });
  unroll();
  lesson();
  game();
})();
