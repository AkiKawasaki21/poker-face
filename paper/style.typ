// The look of the paper and its pictures. Every number comes from numbers.json, which
// scripts/25_paper.py writes from results/. The sizes below are layout, not results.

#let data = json("numbers.json")
#let n(key) = data.text.at(key)
#let w(key) = data.words.at(key)

#let bluff = rgb("#d13f2f")
#let calm = rgb("#2a6fbb")
#let ink = rgb("#1f1f1f")
#let soft = rgb("#6f6f6f")
#let faint = rgb("#d9d9d9")

#let page-setup(body) = {
  set page(paper: "us-letter", margin: (x: 1in, top: 0.9in, bottom: 0.9in), numbering: "1", number-align: center)
  set text(font: "Libertinus Serif", size: 10pt, fill: ink, lang: "en")
  set par(justify: true, leading: 0.56em, spacing: 0.75em)
  set heading(numbering: "1.1")
  show heading.where(level: 1): it => block(above: 1.15em, below: 0.6em, text(size: 12pt, weight: "bold", it))
  show heading.where(level: 2): it => block(above: 0.95em, below: 0.5em, text(size: 10pt, weight: "bold", it))
  show figure.caption: it => block(width: 100%, align(left, text(size: 8.8pt, it)))
  set figure(gap: 0.7em, placement: auto)
  show figure: set block(spacing: 1.2em)
  set list(indent: 0.4em, body-indent: 0.5em, spacing: 0.55em)
  show link: set text(fill: calm.darken(15%))
  show cite: set text(fill: calm.darken(15%))
  body
}

#let title-block(title, author, place) = align(center, block(width: 92%, {
  text(size: 16.5pt, weight: "bold", title)
  v(0.5em)
  text(size: 11pt, author)
  linebreak()
  text(size: 10pt, fill: soft, place)
  v(0.3em)
}))

#let abstract(body) = align(center, block(width: 90%, {
  text(weight: "bold", size: 10.5pt)[Abstract]
  v(-0.25em)
  align(left, body)
  v(0.3em)
}))

/// The author's introduction. With "--input introduction=400" it is that many words of filler,
/// to test that the finished paper still fits.
#let introduction() = {
  let words = sys.inputs.at("introduction", default: none)
  if words == none { include "introduction.typ" } else { lorem(int(words)) }
}

#let references() = {
  set text(size: 8.2pt)
  set par(leading: 0.42em, spacing: 0.5em, justify: false)
  show regex("arXiv:\d{4}\.\d{4,5}"): it => link("https://arxiv.org/abs/" + it.text.split(":").at(1), it)
  bibliography("references.yml", title: "References", style: "ieee")
}

// ---------- pictures and the table ----------

#let small(body, fill: ink) = text(size: 8pt, fill: fill, body)

/// Where a value lies on an axis from lo to hi that is `wide` long.
#let at(x, lo, hi, wide) = (x - lo) / (hi - lo) * wide

#let axis(lo, hi, wide, ticks, unit: "%") = box(width: wide, height: 14pt, {
  place(line(length: wide, stroke: 0.6pt + soft))
  for t in ticks {
    let x = at(t, lo, hi, wide)
    place(dx: x, line(angle: 90deg, length: 3pt, stroke: 0.6pt + soft))
    place(dx: x - 15pt, dy: 4.5pt, box(width: 30pt, align(center, small(fill: soft)[#str(t).replace("-", "−")#unit])))
  }
})

#let whisker(v, lo, hi, wide, y, color, filled: true, size: 3.1pt) = {
  let (m, a, b) = v.map(x => at(x, lo, hi, wide))
  place(dx: a, dy: y, line(length: b - a, stroke: 1.1pt + color))
  place(dx: m - size, dy: y - size, circle(radius: size, fill: if filled { color } else { white }, stroke: 1.1pt + color))
}

/// Scores of the main test, against the line of pure guessing.
#let main-picture(wide: 225pt) = {
  let (lo, hi, tall) = (40, 90, 15pt)
  let line-at(x, h, stroke) = place(dx: at(x, lo, hi, wide), line(angle: 90deg, length: h, stroke: stroke))
  let row(label, v, color, filled: true, dull: (), bold: false) = (
    align(right + horizon, small(if bold { strong(label) } else { label })),
    box(width: wide, height: tall, {
      line-at(50, tall, 0.8pt + soft)
      for d in dull { place(dx: at(d, lo, hi, wide), dy: 3.5pt, line(angle: 90deg, length: tall - 7pt, stroke: 0.7pt + faint.darken(22%))) }
      whisker(v, lo, hi, wide, tall / 2, color, filled: filled)
    }),
    align(left + horizon, small(if bold { strong[#calc.round(v.at(0))% [#calc.round(v.at(1)), #calc.round(v.at(2))]] } else [#calc.round(v.at(0))% [#calc.round(v.at(1)), #calc.round(v.at(2))]])),
  )
  let (a, b, c, d) = data.figures.main
  let space = ([], box(width: wide, height: 5pt, line-at(50, 5pt, 0.8pt + soft)), [])
  grid(columns: (auto, wide, auto), column-gutter: 8pt, row-gutter: 0pt,
    ..row([Type A, new networks], a.new, ink, dull: a.dull, bold: true), ..row([first networks], a.first, ink, filled: false), ..row([first networks, old scoring], a.old, ink, filled: false), ..space,
    ..row([Type B, new networks], b.new, ink, dull: b.dull, bold: true), ..row([first networks], b.first, ink, filled: false), ..row([first networks, old scoring], b.old, ink, filled: false), ..space,
    ..row([Type C, first networks], c.first, soft, filled: false), ..row([Type D, first networks], d.first, soft, filled: false),
    [], axis(lo, hi, wide, (40, 50, 60, 70, 80, 90)), [])
}

/// How often each detector rings at bluffs and at honest moves with the same cards, and what that is worth.
#let detector-picture(wide: 190pt) = {
  let tall = 14pt
  let reads = ("hand only": "the hand only", "hand + move": "hand + move", "extra signal": "an extra signal", "nothing": "the move only")
  let ring(x) = place(dx: at(x, 0, 100, wide) - 4.3pt, dy: tall / 2 - 4.3pt, circle(radius: 4.3pt, fill: white, stroke: 1.5pt + calm))
  let dot(x) = place(dx: at(x, 0, 100, wide) - 2.9pt, dy: tall / 2 - 2.9pt, circle(radius: 2.9pt, fill: bluff))
  let share(x) = align(right + horizon, small[#calc.round(x)%])
  grid(columns: (auto, wide, auto, auto, auto), column-gutter: 9pt,
    [], box(width: wide, height: 13pt, align(left, small[#box(baseline: -0.5pt, circle(radius: 2.8pt, fill: bluff)) bluffs #h(8pt) #box(baseline: 0.5pt, circle(radius: 3.4pt, fill: white, stroke: 1.5pt + calm)) honest moves, same cards])), align(left, small(fill: soft)[reads]),
    align(right, small(fill: soft)[fair score]), align(right, small(fill: soft)[raw inputs]),
    ..data.figures.detectors.map(d => (
      align(right + horizon, small(if d.reads == "nothing" { emph(d.name) } else { d.name })),
      box(width: wide, height: tall, {
        let (a, b) = (at(d.honest.at(0), 0, 100, wide), at(d.bluffs.at(0), 0, 100, wide))
        place(dy: tall / 2, line(length: wide, stroke: 0.4pt + faint))
        place(dx: calc.min(a, b), dy: tall / 2, line(length: calc.abs(b - a), stroke: 1.6pt + faint.darken(15%)))
        ring(d.honest.at(0))
        dot(d.bluffs.at(0))
      }),
      align(left + horizon, small(reads.at(d.reads))), share(d.fair), if d.raw == none { [] } else { share(d.raw) },
    )).flatten(),
    [], axis(0, 100, wide, (0, 25, 50, 75, 100)), [], [], [])
}

/// The scores a frozen detector gives to moves, before and after the networks learned to hide.
#let hiding-picture(wide: 235pt, tall: 46pt, side: 128pt) = {
  let bins = data.figures.bins
  let (lo, hi) = (-7, 3)
  let top = calc.max(..data.figures.before.bluffs, ..data.figures.before.others, ..data.figures.after.bluffs, ..data.figures.after.others)
  let hill(shares, color) = {
    let points = ()
    for (i, s) in shares.enumerate() {
      let (a, b, y) = (bins.at(i), bins.at(i + 1), tall - s / top * (tall - 4pt))
      if a >= lo and b <= hi { points += ((at(a, lo, hi, wide), y), (at(b, lo, hi, wide), y)) }
    }
    place(polygon(fill: color.transparentize(62%), stroke: 0.9pt + color, (0pt, tall), ..points, (wide, tall)))
  }
  let panel(title, shapes) = box(width: wide, height: tall, {
    hill(shapes.others, calm)
    hill(shapes.bluffs, bluff)
    place(dx: at(0, lo, hi, wide), dy: -3pt, line(angle: 90deg, length: tall + 3pt, stroke: (paint: ink, thickness: 1pt, dash: "densely-dashed")))
    place(dx: 2pt, dy: 1pt, small(strong(title)))
  })
  let bar(label, v, color) = box(width: side, height: 15pt, {
    let wide = 40pt
    place(dy: 4pt, small(label))
    place(dx: 62pt, dy: 7.5pt, line(length: wide, stroke: 0.5pt + faint))
    place(dx: 62pt, box(width: wide, height: 15pt, whisker(v, 50, 100, wide, 7.5pt, color, size: 2.4pt)))
    place(dx: 106pt, dy: 4pt, small[#calc.round(v.at(0))%])
  })
  let s = data.figures.scores
  grid(columns: (wide, side), column-gutter: 16pt, row-gutter: 9pt,
    stack(dir: ttb, spacing: 7pt,
      small[#box(baseline: 1pt, rect(width: 8pt, height: 7pt, fill: bluff.transparentize(62%), stroke: 0.9pt + bluff)) bluffs #h(6pt) #box(baseline: 1pt, rect(width: 8pt, height: 7pt, fill: calm.transparentize(62%), stroke: 0.9pt + calm)) other moves #h(1fr) alarm level #box(baseline: -2.5pt, line(length: 10pt, stroke: (paint: ink, thickness: 1pt, dash: "densely-dashed"))) rings #sym.arrow.r],
      panel([before], data.figures.before), panel([after], data.figures.after),
      axis(lo, hi, wide, (-6, -4, -2, 0, 2), unit: ""),
      align(center, small(fill: soft)[score, measured from the alarm level in units of its usual spread])),
    align(horizon, stack(dir: ttb, spacing: 2pt, small[*Fair score of the detector*], box(height: 3pt), bar([at the start], s.start, ink), bar([old level], s.at("old level"), ink), bar([new level], s.at("new level"), ink), bar([trained afresh], s.fresh, ink), small(fill: soft)[50% is a detector that \ never rings])))
}

/// What became of the networks in every setting of hide and seek.
#let settings-table() = {
  let said = ("HID FROM THIS DETECTOR": "hid", "CAUGHT": "caught", "MIXED": "mixed", "REALLY HID": "really hid", "STOPPED BLUFFING": "stopped")
  let pick(detector, how, chips, game) = data.figures.settings.find(s => s.detector == detector and s.how == how and s.chips == chips and s.game == game)
  let outcome(s) = if s.verdict == "MIXED" { said.at(s.verdict) } else [#said.at(s.verdict) (#s.agree)]
  let row(name, detector, how, chips, price) = {
    let (a, b) = ("5", "8").map(g => pick(detector, how, chips, g))
    (name, price, outcome(a), outcome(b), a.bluffs, b.bluffs, a.fresh, b.fresh)
  }
  let prices = ("0.1", "0.3", "1")
  let rows = ()
  for (detector, how, name) in (("better", "fixed", "better, frozen"), ("better", "retrained", "better, retrained"), ("mismatch", "fixed", "mismatch, frozen"), ("mismatch", "retrained", "mismatch, retrained")) {
    for (i, c) in prices.enumerate() { rows += row(if i == 0 { name } else { "" }, detector, how, c, c) }
  }
  rows += row("better, control", "better", "fixed", "0", "none") + row("mismatch, control", "mismatch", "fixed", "0", "none")
  set text(size: 7.9pt)
  let lines = (3, 6, 9, 12).map(i => table.hline(y: i + 2, stroke: 0.4pt + faint))
  table(columns: (auto, auto, auto, auto, 1fr, 1fr, 1fr, 1fr), inset: (x: 3pt, y: 2.3pt), stroke: none,
    align: (x, y) => if x == 0 { left } else if x < 4 { left } else { center },
    table.hline(stroke: 0.8pt + ink),
    [*Detector*], [*Price*], table.cell(colspan: 2, align: center)[*Outcome*], table.cell(colspan: 2, align: center)[*Change in bluffs*], table.cell(colspan: 2, align: center)[*Fresh detector*],
    [], [], ..(("5 ranks", "8 ranks") * 3).map(t => text(fill: soft, t)),
    table.hline(stroke: 0.5pt + ink), ..lines, ..rows, table.hline(stroke: 0.8pt + ink))
}

/// What changes when one direction is switched off.
#let ablation-table() = {
  set text(size: 7.9pt)
  let (a, b) = data.figures.ablation.chunks(3)
  let rows(who, rs) = rs.enumerate().map(((i, r)) => (if i == 0 { who } else { "" }, r.name, r.bluffs, r.at("strong raises"), r.at("exact loss"), r.rule)).flatten()
  table(columns: (auto, auto, 1fr, 1fr, 1fr, auto), inset: (x: 4pt, y: 2.3pt), stroke: none, align: (x, y) => if x in (0, 1, 5) { left } else { center },
    table.hline(stroke: 0.8pt + ink),
    [*Networks*], [*Ablated*], [*Bluffs*], [*Strong raises*], [*Exact loss (chips)*], [*By the rule*],
    table.hline(stroke: 0.5pt + ink), ..rows("A, copies perfect play", a), table.hline(stroke: 0.4pt + faint), ..rows("B, taught itself", b), table.hline(stroke: 0.8pt + ink))
}
