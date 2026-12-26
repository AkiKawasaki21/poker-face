"use strict";
/* The chart paper. For every decision of the network each pen rises to what its detector reads and falls
   back to rest. A strip keeps everything on it as a list, so it can be drawn again when the screen turns.
   say(key, values) gives the sentences, which all stand in demo/texts.json. */
const Pens = (say) => {
  const NAMES = ["blue", "red"], SVG = "http://www.w3.org/2000/svg", ENDLESS = 99999;
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)");
  const small = window.matchMedia("(max-width: 40rem), (max-height: 34rem)"), short = window.matchMedia("(max-width: 40rem) and (max-height: 46rem)"); // the same rules stand in page.css
  // In pixels. wide: one decision. band: one pen, with a row for its name above. above: from the top of the
  // band to the alarm line. per: one usual spread of the score. foot: the rows with the moves and the truth.
  // MARKS: a row at the top for the numbers of the hands.
  const LARGE = { wide: 88, top: 28, band: 94, space: 28, above: 38, per: 24, foot: 54 };
  const SMALL = { wide: 80, top: 26, band: 68, space: 26, above: 29, per: 18, foot: 48 }; // cards and both pens fit on a phone
  const SHORT = { wide: 80, top: 24, band: 54, space: 24, above: 24, per: 14, foot: 44 }; // and on one whose browser takes a lot of room
  const MARKS = 17;

  const put = (parent, tag, attributes, text = "") => {
    const el = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attributes)) el.setAttribute(k, v);
    el.textContent = text;
    return parent.appendChild(el);
  };
  const add = (parent, tag, props) => parent.appendChild(Object.assign(document.createElement(tag), props));

  /* What the pens did at one decision, in words. */
  const describe = (readings) => {
    if (!readings) return say("rest");
    const { blue, red } = readings;
    if (blue.rings) return say(red.rings ? "ringsBoth" : "ringsBlue");
    return say(red.rings ? "ringsRed" : "ringsNone");
  };

  let strips = 0;
  /* picture: a strip to look at, with one label. Otherwise screen readers get a list of the moves. marks: it counts hands. */
  const make = (root, { picture = false, marks = false } = {}) => {
    const id = `strip${(strips += 1)}`;
    const scroller = add(root, "div", { className: "scroller", tabIndex: 0 });
    scroller.setAttribute("role", picture ? "img" : "group");
    scroller.setAttribute("aria-label", say(picture ? "rollLabel" : "stripLabel"));
    const svg = put(scroller, "svg", { "aria-hidden": "true" });
    const spoken = picture ? null : add(root, "ol", { className: "spoken" });
    const labels = NAMES.map((pen) => add(root, "span", { className: `pen-name is-${pen}`, textContent: say(`${pen}Name`) }));
    labels.forEach((label) => label.setAttribute("aria-hidden", "true"));

    let size = LARGE, items = [], end = 0;
    const top = (k) => (marks ? MARKS : 0) + size.top + k * (size.band + size.space), alarm = (k) => top(k) + size.above, rest = (k) => top(k) + size.band - 3;
    const high = () => top(NAMES.length) - size.space + size.foot;

    const wave = (x, y, low) => {
      const { wide } = size;
      return `M${x} ${low}C${x + 16} ${low} ${x + 14} ${y} ${x + 32} ${y}L${x + wide - 32} ${y}C${x + wide - 14} ${y} ${x + wide - 16} ${low} ${x + wide} ${low}`;
    };
    const drawPen = (pen, k, reading, x, alive) => {
      const low = rest(k), y = reading ? Math.min(low, Math.max(top(k) + 4, alarm(k) - reading.height * size.per)) : low, d = wave(x, y, low);
      if (reading?.rings) put(svg, "path", { class: `over is-${pen}`, d: `${d}Z`, "clip-path": `url(#${id}${pen})` });
      const trace = put(svg, "path", { class: `trace is-${pen}`, d });
      const dot = reading && put(svg, "circle", { class: `dot is-${pen}${reading.rings ? " rings" : ""}`, cx: x + size.wide / 2, cy: y, r: 4.6 });
      if (!alive || calm.matches) return;
      const long = trace.getTotalLength();
      trace.animate([{ strokeDasharray: `${long}`, strokeDashoffset: `${long}` }, { strokeDasharray: `${long}`, strokeDashoffset: "0" }], { duration: 620, easing: "cubic-bezier(0.3, 0, 0.2, 1)", fill: "backwards" });
      dot?.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 160, delay: 340, fill: "backwards" });
    };
    /* After the hand: was it a bluff? */
    const drawTruth = ({ move, x }) => {
      const m = x + size.wide / 2, y = high() - 9;
      if (!move.readings) return; // the pens rested, and the strip says so already
      if (!move.bluff) { put(svg, "text", { class: "truth", x: m, y }, say(move.bluff === null ? "truthUnknown" : "truthNone")); return; }
      const stamp = put(svg, "g", { class: "truth-stamp" });
      put(stamp, "rect", { x: m - 25, y: y - 15, width: 50, height: 20, rx: 2 });
      put(stamp, "text", { x: m, y }, say("truthBluff"));
    };
    const speak = ({ move, shown, line }) => {
      const truth = !shown || move.bluff === null ? "" : say(move.bluff ? "spokenBluff" : "spokenNone");
      if (line) line.textContent = say("spokenMove", { did: say(move.kind), pens: describe(move.readings), truth });
    };
    const drawItem = (item, alive) => {
      if ("mark" in item) {
        put(svg, "line", { class: "divider", x1: end + 0.5, x2: end + 0.5, y1: 0, y2: high() });
        put(svg, "text", { class: "mark", x: end + 6, y: 13 }, item.mark);
        return item;
      }
      const x = end;
      NAMES.forEach((pen, k) => drawPen(pen, k, item.move.readings?.[pen], x, alive));
      put(svg, "text", { x: x + size.wide / 2, y: high() - 30 }, say(item.move.kind));
      if (!item.move.readings) put(svg, "text", { class: "truth", x: x + size.wide / 2, y: high() - 9 }, say("rests"));
      end += size.wide;
      const placed = { ...item, x };
      if (item.shown) drawTruth(placed);
      return placed;
    };

    const fit = () => svg.setAttribute("width", Math.max(end + 12, scroller.clientWidth));
    const follow = (behavior = calm.matches ? "auto" : "smooth") => { // keep the newest move in sight
      fit();
      scroller.scrollTo({ left: Math.max(0, end + 24 - scroller.clientWidth), behavior });
    };
    const redraw = () => {
      size = short.matches ? SHORT : small.matches ? SMALL : LARGE;
      end = 0;
      svg.replaceChildren();
      svg.setAttribute("height", high());
      const clips = put(svg, "defs", {});
      NAMES.forEach((pen, k) => {
        labels[k].style.top = `${top(k) - size.top}px`;
        put(put(clips, "clipPath", { id: `${id}${pen}` }), "rect", { x: 0, y: top(k), width: ENDLESS, height: size.above });
        put(svg, "line", { class: "alarm-line", x1: 0, x2: ENDLESS, y1: alarm(k), y2: alarm(k) });
      });
      items = items.map((item) => drawItem(item, false));
      fit();
    };
    /* A turned phone has another width. A bar that slides away only changes the height, and moves nothing. */
    let width = window.innerWidth;
    const turned = () => {
      fit();
      if (width !== window.innerWidth && !picture) follow("auto");
      width = window.innerWidth;
    };
    for (const rule of [small, short]) rule.addEventListener("change", redraw);
    window.addEventListener("resize", turned);
    redraw();

    return {
      clear: () => { items = []; spoken?.replaceChildren(); redraw(); follow(); },
      isEmpty: () => items.length === 0,
      mark: (text) => { items = [...items, drawItem({ mark: text }, false)]; },
      add: (move, alive = true) => {
        const item = drawItem({ move, shown: false, line: spoken && add(spoken, "li", {}) }, alive);
        items = [...items, item];
        speak(item);
        follow();
      },
      /* The cards are on the table: mark the last moves as bluffs or not. */
      reveal: (count) => {
        let left = count;
        const latestFirst = [...items].reverse().map((item) => {
          if (!item.move || left === 0) return item;
          left -= 1;
          const open = { ...item, shown: true };
          drawTruth(open);
          speak(open);
          return open;
        });
        items = latestFirst.reverse();
      },
    };
  };

  return { NAMES, make, describe, calm };
};
