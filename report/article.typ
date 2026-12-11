// The physics-article style shared by the full summary and the two-page exam summary.
// Template: the TFIM report (~/projects/tfim, report/report.typ): Computer Modern,
// "I. SECTION" headings, "FIG. 1." captions; two columns follow REVTeX (APS), with
// full-width figures floated across the page.
#import "common.typ": ink

#let base-size(twocol) = if twocol { 10pt } else { 11pt }

// A figure as wide as the text: in two columns it spans both, at the top of a page.
#let wide-figure(twocol, ..args) = if twocol {
  figure(placement: top, scope: "parent", ..args)
} else { figure(..args) }

#let article(title: none, author: none, twocol: false, body) = {
  let base = base-size(twocol)
  set document(title: title, author: author)
  set page(
    paper: "a4",
    margin: if twocol { (x: 1.9cm, top: 2.2cm, bottom: 2.4cm) } else {
      (x: 2.5cm, top: 2.5cm, bottom: 2.7cm)
    },
    columns: if twocol { 2 } else { 1 },
    numbering: "1",
  )
  set columns(gutter: 0.65cm)
  set text(font: "New Computer Modern", size: base, fill: ink)
  show math.equation: set text(font: "New Computer Modern Math")
  set par(
    justify: true,
    leading: if twocol { 0.55em } else { 0.62em },
    spacing: if twocol { 0.55em } else { 0.62em },
    first-line-indent: if twocol { 1em } else { 1.5em },
  )

  set heading(
    numbering: (..n) => {
      let n = n.pos()
      if n.len() == 1 { numbering("I.", ..n) } else { numbering("A.", n.last()) }
    },
    supplement: [Sec.],
  )
  show heading: it => {
    let number = if it.numbering != none {
      counter(heading).display(it.numbering)
      h(0.4em)
    }
    let body = if it.level == 1 { upper(it.body) } else { it.body }
    block(above: 1.3em, below: 0.8em, width: 100%, align(center, text(
      size: base,
      weight: "bold",
    )[#number#body]))
  }

  set math.equation(numbering: "(1)", supplement: [Eq.])
  // References as in LaTeX physics papers: "Eq. (2)", "Sec. IV" (no trailing dot).
  show ref: it => {
    let el = it.element
    if el == none { return it }
    if el.func() == math.equation {
      link(el.location())[Eq.~(#counter(math.equation).at(el.location()).first())]
    } else if el.func() == heading and el.numbering == none {
      link(el.location())[the Appendix]
    } else if el.func() == heading {
      let n = counter(heading).at(el.location())
      link(el.location())[Sec.~#numbering("I", n.first())]
    } else { it }
  }
  set figure(supplement: [Fig.])
  show figure: set block(spacing: 1.2em)
  show bibliography: set text(size: base - 1pt)
  show figure.caption: it => {
    set par(justify: true, first-line-indent: 0em)
    set align(left)
    text(size: base - 1.5pt)[#upper(it.supplement)~#context it.counter.display(it.numbering).~#it.body]
  }
  body
}

// Title, author line and abstract; in two columns floated across both at the top.
#let title-block(twocol: false, title: none, abstract: none) = {
  let base = base-size(twocol)
  let content = [
    #text(size: base + 3.5pt, weight: "bold", title)
    #v(0.9em)
    #text(size: base + 0.5pt)[Lorenzo Liuzzo]
    #v(0.2em)
    #text(size: base - 1pt, style: "italic")[AI Models for Physics · code at #link("https://github.com/lorenzoliuzzo/EGNN")[github.com/lorenzoliuzzo/EGNN]]
    #v(1.2em)
    #block(width: if twocol { 82% } else { 85% })[
      #set par(justify: true, first-line-indent: 0em)
      #set text(size: base - 1pt)
      #abstract
    ]
  ]
  if twocol {
    place(top + center, float: true, scope: "parent", clearance: 1.6em, content)
  } else {
    align(center, content)
  }
}
