// Explanatory diagrams for the summary and the slides, drawn in Typst like the TFIM
// circuits (report/circuits.typ there): vector, in the document's fonts, in the deck's
// palette. Each takes `unit` (cm per lattice spacing) so one drawing serves page and slide.
#import "@preview/cetz:0.5.2"
#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node
#import "slides_conf.typ": accent, ink, muted, rule-color

#let _pale = rgb("#F7F1EC")
#let _link = 0.7pt + muted

// (a) The lattice as a graph: matter on nodes, links on edges, one transported hop and one
// plaquette. The hop is T_{+mu} psi(x) = U_mu(x) psi(x + mu), Eq. (dirac) of the summary.
#let lattice-diagram(unit: 1.15) = cetz.canvas(length: unit * 1cm, {
  import cetz.draw: *
  let n = 3
  // plaquette at the lower-left square, drawn first so links sit on top
  rect((0.12, 0.12), (0.88, 0.88), fill: _pale, stroke: none)
  content((0.5, 0.5), text(fill: accent)[$U_p$])
  for i in range(n) {
    for j in range(n) {
      if i < n - 1 {
        line((i + 0.13, j), (i + 0.87, j), stroke: _link, mark: (end: "stealth", fill: muted, scale: 0.6))
      }
      if j < n - 1 {
        line((i, j + 0.13), (i, j + 0.87), stroke: _link, mark: (end: "stealth", fill: muted, scale: 0.6))
      }
    }
    // periodic boundary: links leave the patch
    line((n - 1 + 0.13, i), (n - 1 + 0.45, i), stroke: (paint: muted, thickness: 0.7pt, dash: "dotted"))
    line((i, n - 1 + 0.13), (i, n - 1 + 0.45), stroke: (paint: muted, thickness: 0.7pt, dash: "dotted"))
  }
  // the hop: psi(x + mu) transported back to x by U_mu(x)
  line((1.87, 0.8), (1.13, 0.8), stroke: 1.4pt + accent, mark: (end: "stealth", fill: accent, scale: 0.8))
  content((1.5, 0.72), text(fill: accent, size: 0.85em)[$U_mu (x)$], anchor: "north")
  for i in range(n) {
    for j in range(n) {
      let on = (i, j) == (1, 1) or (i, j) == (2, 1)
      circle((i, j), radius: 0.11, fill: if on { accent } else { white },
             stroke: 0.8pt + if on { accent } else { ink })
    }
  }
  content((1.08, 1.1), text(size: 0.8em)[$psi(x)$], anchor: "south-west")
  content((2.08, 1.1), text(size: 0.8em)[$psi(x + hat(mu))$], anchor: "south-west")
  // axes
  line((-0.55, -0.45), (0.05, -0.45), stroke: 0.6pt + muted, mark: (end: "stealth", fill: muted, scale: 0.5))
  line((-0.55, -0.45), (-0.55, 0.15), stroke: 0.6pt + muted, mark: (end: "stealth", fill: muted, scale: 0.5))
  content((0.12, -0.45), text(fill: muted, size: 0.75em)[$hat(mu)$], anchor: "west")
  content((-0.55, 0.22), text(fill: muted, size: 0.75em)[$hat(nu)$], anchor: "south")
})

// (b) Where the network acts: inside the solve of the HMC force, never in the Metropolis
// test, which uses the action alone; this is why the preconditioner cannot bias the chain.
#let hmc-flow-diagram(size: 0.85em) = {
  set text(size: size)
  diagram(
    spacing: (1.6em, 2.6em),
    node-stroke: 0.7pt + ink,
    node-inset: 5pt,
    node-corner-radius: 3pt,
    node((0, 0), [draw \ momenta $pi$], name: <mom>),
    node((1, 0), [leapfrog \ $U <- e^(i epsilon pi) U$], name: <leap>),
    node((2, 0), [accept with \ $min(1, e^(-Delta H))$], name: <acc>),
    node((1, 1), [force: CG solves \ $(D^dagger D) x = b$], name: <cg>),
    node((2, 1), text(fill: accent)[network \ $M = K K^dagger$], name: <net>,
         stroke: 1pt + accent, fill: _pale),
    edge(<mom>, <leap>, "-|>"),
    edge(<leap>, <acc>, "-|>"),
    edge(<acc>, <mom>, "-|>", bend: -28deg, label: text(fill: muted)[next], label-side: right),
    edge(<leap>, <cg>, "<|-|>"),
    edge(<net>, <cg>, "-|>", stroke: 1pt + accent),
    edge(<acc>, <net>, "..", stroke: 0.6pt + muted,
         label: text(fill: muted, size: 0.85em)[never \ enters], label-side: left,
         label-sep: 0.4em),
  )
}

// (c) The parallel-transport stencil of K around x: paths of length <= 2, each with its
// own learned matrix W_p and its link product U_p. Straight paths in accent, corner paths
// (two per diagonal site) in muted, the length-0 path is the site itself.
#let stencil-diagram(unit: 0.62) = cetz.canvas(length: unit * 1cm, {
  import cetz.draw: *
  let r = 2
  for i in range(-r, r + 1) {
    for j in range(-r, r + 1) {
      if calc.abs(i) + calc.abs(j) <= 2 {
        circle((i, j), radius: 0.09, fill: white, stroke: 0.6pt + muted)
      }
    }
  }
  let arrow(pts, paint, w) = line(..pts, stroke: (paint: paint, thickness: w, join: "round"),
                                  mark: (end: "stealth", fill: paint, scale: 0.5))
  let off = 0.12
  // corner paths: two per diagonal site, one bending through x + mu and one through
  // x + nu, drawn as curves so they stay clear of the straight paths on the axes
  let curve(a, b, c) = bezier(a, b, c, stroke: (paint: muted, thickness: 0.7pt),
                              mark: (end: "stealth", fill: muted, scale: 0.45))
  for (dx, dy) in ((1, 1), (1, -1), (-1, 1), (-1, -1)) {
    curve((dx * 0.2, dy * 0.1), (dx * 0.9, dy * 0.83), (dx * 0.92, dy * 0.12))
    curve((dx * 0.1, dy * 0.2), (dx * 0.83, dy * 0.9), (dx * 0.12, dy * 0.92))
  }
  for (dx, dy) in ((1, 0), (-1, 0), (0, 1), (0, -1)) {
    arrow(((dx * off, dy * off), (dx * (2 - off), dy * (2 - off))), accent, 1.1pt)
  }
  circle((0, 0), radius: 0.15, fill: accent, stroke: none)
  content((0.22, -0.18), text(size: 0.8em)[$x$], anchor: "north-west")
  content((2.25, 0), text(fill: accent, size: 0.8em)[$W_p U_p$], anchor: "west")
})

// (d) The layer stack of K: eight layers, channel widths 1 -> 4 -> ... -> 4 -> 1, each the
// transport convolution sum_p W_p U_p over the empty path and the four one-link hops; layers
// 3-6 are drawn as one dotted box. Under each layer, how many links away a site's output can
// see.
#let network-diagram(size: 0.85em) = {
  set text(size: size)
  let layer(a, b) = [$#a -> #b$ \ #text(fill: muted, size: 0.85em)[$sum_p W_p U_p$]]
  let reach(body) = text(fill: muted, size: 0.85em, body)
  diagram(
    spacing: (0.75em, 0.5em),
    node-stroke: 0.7pt + ink,
    node-inset: 4pt,
    node-corner-radius: 3pt,
    node((0, 0), $psi$, stroke: none, name: <in>),
    node((1, 0), layer(1, 4), name: <l1>),
    node((2, 0), layer(4, 4), name: <l2>),
    node((3, 0), [4 more \ #text(fill: muted, size: 0.85em)[$4 -> 4$]], name: <mid>,
         stroke: (paint: muted, thickness: 0.7pt, dash: "dashed")),
    node((4, 0), layer(4, 4), name: <l7>),
    node((5, 0), layer(4, 1), name: <l8>),
    node((6, 0), text(fill: accent)[$K psi$], stroke: none, name: <out>),
    edge(<in>, <l1>, "-|>"),
    edge(<l1>, <l2>, "-|>"),
    edge(<l2>, <mid>, "-|>"),
    edge(<mid>, <l7>, "-|>"),
    edge(<l7>, <l8>, "-|>"),
    edge(<l8>, <out>, "-|>", stroke: 0.7pt + accent),
    node((1, 1), reach[1 link], stroke: none),
    node((2, 1), reach[2], stroke: none),
    node((3, 1), reach[3–6], stroke: none),
    node((4, 1), reach[7], stroke: none),
    node((5, 1), reach[8 links], stroke: none),
  )
}
