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
  const rankName = (r) => TEXTS[`rank${RANKS[r]}`] ?? RANKS[r], cardsOf = (r, pair) => say(pair ? "aPair" : "oneCard", { rank: rankName(r) });
  const chips = (n) => say(n === 1 ? "chip" : "chips", { n });
  const random = () => crypto.getRandomValues(new Uint32Array(1))[0] / 2 ** 32;
  const pause = (ms) => new Promise((done) => { setTimeout(done, ms); });
  const add = (parent, tag, props = {}) => parent.appendChild(Object.assign(document.createElement(tag), props));
  const { NAMES: PENS, make: makeStrip, describe, calm } = Pens(say);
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

  const makeStage = (root, options) => {
    root.append($("stage").content.cloneNode(true));
    const seat = (name) => root.querySelector(`[data-seat="${name}"]`);
    return {
      strip: makeStrip(root.querySelector(".strip"), options),
      clear: () => ["its", "table", "mine"].forEach((name) => {
        showCard(seat(name).querySelector(".card"), null, "none");
        seat(name).querySelector(".paid").textContent = "";
      }),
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

  /* Where the buttons stick to the bottom of the screen, the cards and the pens may have left the view, or lie behind the
     buttons. top: what has to be in view, down to the chart in it. */
  const sticks = (bar) => getComputedStyle(bar).position === "sticky";
  const bringIntoView = (top, stage, buttons) => {
    if (!sticks(buttons)) return;
    const chart = stage.querySelector(".strip").getBoundingClientRect(), behavior = calm.matches ? "auto" : "smooth";
    const hiddenBelow = chart.bottom - buttons.getBoundingClientRect().top + 4, above = top.getBoundingClientRect().top;
    if (above < 0) top.scrollIntoView({ block: "start", behavior });
    else if (chart.height && hiddenBelow > 0) window.scrollBy({ top: Math.min(above, hiddenBelow), behavior }); // but never past the top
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

    const dealt = Play.begin(1, e.mine, e.its, e.board), passed = Play.network(Play.visitor(dealt, CALL), net, e.first, "better"), opened = Play.turnUp(passed), checked = Play.visitor(opened, CALL);
    const bet = Play.network(checked, net, e.bluff, "better"), over = Play.visitor(bet, CALL), again = Play.network(checked, net, e.honest, "better");
    const words = { low: RANKS[0], high: rankName(RANKS.length - 1), mine: rankName(e.mine), its: rankName(e.its), table: rankName(e.board), bet: chips(RULES.bets[1]), wins: bet.moves[1].wins, chips: chips(Play.won(over)) };
    const steps = [
      { key: "Deck", deck: true },
      { key: "Deal", hand: dealt },
      { key: "First", hand: passed },
      { key: "Table", hand: opened, table },
      { key: "Bet", hand: bet, table },
      { key: "Pens", hand: bet, table, pens: true },
      { key: "Show", hand: over, table, up: true, pens: true },
      { key: "Again", hand: again, table, up: true, pens: true, anew: true },
    ];
    const drawn = (step) => (step.pens ? step.hand.moves.slice(1) : []); // the pens come in with the bet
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
    const move = (by) => { at += by; render(by > 0); bringIntoView($("step-title"), $("lesson-stage"), document.querySelector(".lesson-buttons")); };
    onPress($("step-back"), () => move(-1));
    onPress($("step-next"), () => {
      if (at < steps.length - 1) { move(1); return; }
      $("play").scrollIntoView();
      $("play").focus({ preventScroll: true });
    });
    document.querySelector('a[href="#learn"]').addEventListener("click", () => { at = 0; render(false); }); // whoever comes back wants to see it again
    render(false);
  };

  /* ---------- the game ---------- */
  const SETTLE = 350; // ms in which new buttons take no press: the second tap of a double tap was meant for the old ones
  const QUICK = Number($("quick").textContent.replace(/\D/g, ""));
  const NO_COUNT = { own: 0, quick: 0, up: 0, blue: Play.NOTHING, red: Play.NOTHING };
  const counted = (tally, moves) => ({ ...tally, blue: Play.counted(tally.blue, moves, "blue"), red: Play.counted(tally.red, moves, "red") });

  const SETUPS = ["taught", "hiding", "fresh"], GROUPS = { taught: "groupTaught", hiding: "groupHiding", fresh: "groupFresh" };
  const HELP = { taught: "helpFirst", hiding: "helpHiding", fresh: "helpFresh" };

  const game = () => {
    const stage = makeStage($("game-stage"), { marks: true });
    // setup: which network and which red pen. cards: what lies on the table. hand: the course of the hand, in ranks.
    let setup = "taught", hands = 0, run = 0, cards = null, hand = null, tallies = {};
    let playing = false; // has the visitor pressed anything? Before that the page never scrolls by itself
    const net = () => NETS[setup === "taught" ? TAUGHT : HIDING], redMeter = () => (setup === "fresh" ? "fresh" : "better");
    const tallyOf = (which) => tallies[which] ?? NO_COUNT, tally = () => tallyOf(setup);
    /* What has happened since the visitor's last press stays on the screen. New lines are added, so that only they are read out. */
    const tell = (text) => add($("say"), "span", { textContent: `${text} ` }), hush = () => $("say").replaceChildren();
    const comes = (text) => { if ($("turn").textContent !== text) $("turn").textContent = text; };
    const inView = () => { if (playing) bringIntoView($("game-stage"), $("game-stage"), document.querySelector(".console")); };

    /* open: only when the hand is told and counted does the network's card turn up. */
    const showTable = (open = false) => {
      const { s, seat } = hand;
      stage.show({ ...cards, table: s.board < 0 ? null : cards.table, itsUp: open, paid: { its: s.pot[seat], mine: s.pot[1 - seat] } });
    };

    /* One part of the table for each network and red pen that was played, so that they can be compared. */
    const count = (n) => say(n === 1 ? "countHand" : "countHands", { n });
    const parts = Object.fromEntries(SETUPS.map((which) => {
      const part = $("group").content.cloneNode(true).querySelector("tbody");
      part.querySelector(".group span").textContent = say(GROUPS[which]);
      PENS.forEach((pen) => { part.querySelector(`.pen-${pen} th`).textContent = say(which === "fresh" && pen === "red" ? "newRed" : pen); });
      return [which, $("tally").appendChild(part)];
    }));
    const showShare = (cell, a, b) => {
      cell.replaceChildren(b ? say("share", { n: Math.round((100 * a) / b) }) : "\u2013");
      if (b) add(cell, "small", { textContent: say("ofCount", { a, b }) });
    };
    const showTally = () => {
      SETUPS.forEach((which) => {
        const t = tallyOf(which), part = parts[which];
        part.hidden = which !== setup && !t.own && !t.quick;
        part.querySelector(".group small").textContent = say(which === setup ? "countedNow" : "counted", { own: count(t.own), quick: count(t.quick) });
        PENS.forEach((pen) => {
          const c = t[pen], [caught, wrong] = part.querySelectorAll(`.pen-${pen} td`);
          showShare(caught, c.caught, c.bluffs);
          showShare(wrong, c.wrong, c.honest);
        });
      });
      const all = SETUPS.map(tallyOf), own = all.reduce((n, t) => n + t.own, 0), up = all.reduce((n, t) => n + t.up, 0);
      const key = up > 0 ? "score" : up < 0 ? "scoreDown" : "scoreEven";
      $("score").textContent = own ? say(key, { n: chips(Math.abs(up)), hands: count(own) }) : say("scoreNone");
    };

    /* Buttons under the text. The keyboard stays there, on the button marked as first. */
    const offer = (list) => {
      const had = $("moves").contains(document.activeElement), since = performance.now();
      const buttons = list.map(({ text, hint, main, go }) => {
        const b = Object.assign(document.createElement("button"), { type: "button", className: main ? "move main" : "move" });
        b.append(text, Object.assign(document.createElement("small"), { textContent: hint }));
        onPress(b, () => { if (performance.now() - since > SETTLE) go(); });
        return b;
      });
      $("moves").replaceChildren(...buttons);
      if (had) buttons[Math.max(0, list.findIndex((x) => x.first))].focus({ preventScroll: true });
    };
    $("moves").addEventListener("keydown", (event) => { if (event.repeat) event.preventDefault(); }); // a held key is one press
    const wait = () => $("moves").querySelectorAll("button").forEach((b) => setOff(b, true));
    const offerMoves = () => {
      const { s } = hand, owed = Math.abs(s.pot[0] - s.pot[1]), more = owed + RULES.bets[s.rounds.length - 1];
      const pick = (move) => () => { playing = true; hand = Play.visitor(hand, move); hush(); wait(); showTable(); inView(); go(); };
      offer(Engine.legal(RULES, s).map((move) => {
        if (move === FOLD) return { text: say("fold"), hint: say("foldHint"), go: pick(move) };
        if (move === CALL) return { text: say(s.facing ? "call" : "check"), hint: s.facing ? say("callHint", { n: chips(owed) }) : say("checkHint"), first: true, go: pick(move) };
        return { text: say(s.facing ? "raise" : "bet"), hint: say(s.facing ? "raiseHint" : "betHint", { n: chips(more) }), go: pick(move) };
      }));
    };

    /* Go on until it is the visitor's turn or the hand is over. run: a newer hand stops an older one. */
    const go = async () => {
      const mineToRun = (run += 1), late = () => mineToRun !== run;
      for (;;) {
        const next = Play.next(hand);
        if (next === "over") { finish(); return; }
        if (next === "visitor") { comes(say("yourTurn")); offerMoves(); inView(); return; }
        comes(next === "network" ? say("thinking") : "");
        await pause(next === "network" ? 700 : 450);
        if (late()) return;
        if (next === "table") {
          hand = Play.turnUp(hand);
          tell(say("tableCard", { table: rankName(hand.table), who: say(hand.table === hand.mine ? "pairYou" : "pairNo") }));
        } else {
          const size = RULES.bets[hand.s.rounds.length - 1];
          hand = Play.network(hand, net(), random(), redMeter());
          const made = hand.moves[hand.moves.length - 1];
          stage.strip.add(made);
          tell([say(`did_${made.kind}`, { n: chips(size) }), describe(made.readings)].join(" "));
          comes("");
        }
        showTable();
        await pause(700);
        if (late()) return;
      }
    };

    /* Why it was a bluff or not, bet by bet. */
    const explain = (moves) => {
      const lines = Play.reasons(moves).map((m) => say(m.key, { when: say(m.round === 1 ? "beforeTable" : "afterTable"), did: say(`past_${m.kind}`, { hand: cardsOf(hand.its, m.pair) }), act: say(`act_${m.kind}`), wins: m.wins }));
      const truth = Play.truth(moves), other = truth === "noLabel" ? say("noLabel") : say("whyQuiet");
      $("why").replaceChildren();
      (lines.length ? lines : [other]).forEach((textContent) => add($("why"), "p", { textContent }));
    };
    const finish = () => {
      const { moves, s } = hand, won = Play.won(hand), words = { mine: rankName(hand.mine), its: rankName(hand.its), hand: cardsOf(hand.its, hand.its === s.board), n: chips(Math.abs(won)) };
      showTable(true);
      stage.strip.reveal(moves.length);
      comes("");
      tell([say(Play.ending(hand), words), say(Play.truth(moves))].join(" "));
      explain(moves);
      PENS.forEach((pen) => {
        const row = $("verdict").querySelector(`.pen-${pen}`);
        row.querySelector("dt").textContent = say(setup === "fresh" && pen === "red" ? "newRed" : pen);
        row.querySelector("dd").textContent = say(Play.verdict(moves, pen));
      });
      $("verdict").hidden = false;
      tallies = { ...tallies, [setup]: { ...counted(tally(), moves), own: tally().own + 1, up: tally().up + won } };
      showTally();
      offer([{ text: say("next"), hint: say("nextHint"), main: true, go: deal }]);
      inView();
    };

    const start = () => {
      const take = shuffled(random);
      hands += 1;
      cards = { mine: take(), its: take(), table: take() };
      hand = Play.begin(hands % 2, rankOf(cards.mine), rankOf(cards.its), rankOf(cards.table));
      $("verdict").hidden = true;
      stage.strip.mark(say("handMark", { n: hands }));
      showTable();
      wait();
      hush();
      tell(say(Play.next(hand) === "visitor" ? "youStart" : "itStarts", { mine: rankName(hand.mine) }));
      go();
    };
    const deal = () => { playing = true; start(); inView(); };

    const show = () => {
      $("hiding").setAttribute("aria-checked", String(setup !== "taught"));
      $("hiding-help").textContent = say(HELP[setup]);
      $("fresh").hidden = setup === "taught";
      $("fresh").textContent = say(setup === "fresh" ? "freshOff" : "freshOn");
      showTally();
    };
    /* Another network or another red pen: the running hand is dropped, and nothing starts before the visitor says so. */
    const change = (to, news) => {
      const dropped = hand !== null && $("verdict").hidden; // a hand counts from the moment its verdict is there
      run += 1;
      hand = null;
      setup = to;
      show();
      stage.clear();
      stage.strip.clear();
      $("verdict").hidden = true;
      hush();
      tell(dropped ? `${say(news)} ${say("dropped")}` : say(news));
      comes("");
      offer([{ text: say("deal"), hint: say("dealHint"), main: true, go: deal }]);
      const bar = document.querySelector(".console"), below = bar.getBoundingClientRect().bottom - window.innerHeight; // the new button may lie under the edge
      if (sticks(bar) && below > 0) window.scrollBy({ top: Math.min(below, $("hiding").getBoundingClientRect().top), behavior: calm.matches ? "auto" : "smooth" });
    };
    onPress($("hiding"), () => (setup === "taught" ? change("hiding", "newOpponent") : change("taught", "oldOpponent")));
    onPress($("fresh"), () => (setup === "hiding" ? change("fresh", "newPen") : change("hiding", "oldPen")));
    onPress($("quick"), () => {
      let t = tally();
      for (let i = 0; i < QUICK; i += 1) t = counted(t, itself(net(), redMeter(), random));
      tallies = { ...tallies, [setup]: { ...t, quick: t.quick + QUICK } };
      showTally();
    });
    show();
    start();
  };

  /* The tab's icon is drawn here. Without one, a browser would ask the server for it. */
  const pen = (color, low) => `<path d="M4 ${low}c6 0 4-10 12-10s6 10 12 10" fill="none" stroke="${color}" stroke-width="3" stroke-linecap="round"/>`;
  const icon = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="6" fill="#fdfcf7"/>${pen("#2a6fbb", 15)}${pen("#d13f2f", 28)}</svg>`;
  add(document.head, "link", { rel: "icon", href: `data:image/svg+xml,${encodeURIComponent(icon)}` });

  const values = { low: RANKS[0], high: rankName(RANKS.length - 1), first: RULES.bets[0], second: RULES.bets[1], most: RULES.maxRaises };
  for (const key of ["ruleDeck", "ruleDeal", "ruleMoves", "ruleBets", "ruleWin", "ruleBluff"]) add($("rules"), "li", { textContent: say(key, values) });
  unroll();
  lesson();
  game();
})();
