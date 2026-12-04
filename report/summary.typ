// The 2-page summary for the examiners (only the first two pages are read).
// Build from the repository root, in either layout from the same source:
//   typst compile --root . report/summary.typ                                  (one column)
//   typst compile --root . --input columns=2 report/summary.typ report/summary-2col.pdf
// Template: the TFIM report (~/projects/tfim, branch of the qc-project-plan worktree,
// report/report.typ), copied as is: physics-article style, Computer Modern, "I. SECTION"
// headings, "FIG. 1." captions; the two-column layout follows REVTeX (APS), with
// full-width figures floated across the page.
#import "common.typ": num, claim, ink, muted, accent

#let twocol = sys.inputs.at("columns", default: "1") == "2"
#let base = if twocol { 10pt } else { 11pt }

// A figure as wide as the text: in two columns it spans both, at the top of a page.
#let wide-figure(..args) = if twocol {
  figure(placement: top, scope: "parent", ..args)
} else { figure(..args) }

#set document(
  title: "Gauge-Equivariant Message Passing for Lattice Gauge Theory",
  author: "Lorenzo Liuzzo",
)
#set page(
  paper: "a4",
  margin: if twocol { (x: 1.9cm, top: 2.2cm, bottom: 2.4cm) } else {
    (x: 2.5cm, top: 2.5cm, bottom: 2.7cm)
  },
  columns: if twocol { 2 } else { 1 },
  numbering: "1",
)
#set columns(gutter: 0.65cm)
#set text(font: "New Computer Modern", size: base, fill: ink)
#show math.equation: set text(font: "New Computer Modern Math")
#set par(
  justify: true,
  leading: if twocol { 0.55em } else { 0.62em },
  spacing: if twocol { 0.55em } else { 0.62em },
  first-line-indent: if twocol { 1em } else { 1.5em },
)

#set heading(
  numbering: (..n) => {
    let n = n.pos()
    if n.len() == 1 { numbering("I.", ..n) } else { numbering("A.", n.last()) }
  },
  supplement: [Sec.],
)
#show heading: it => {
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

#set math.equation(numbering: "(1)", supplement: [Eq.])
// References as in LaTeX physics papers: "Eq. (2)", "Sec. IV" (no trailing dot).
#show ref: it => {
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
#set figure(supplement: [Fig.])
#show figure: set block(spacing: 1.2em)
#show bibliography: set text(size: base - 1pt)
#show figure.caption: it => {
  set par(justify: true, first-line-indent: 0em)
  set align(left)
  text(size: base - 1.5pt)[#upper(it.supplement)~#context it.counter.display(it.numbering).~#it.body]
}

#let title-block = [
  #text(size: base + 3.5pt, weight: "bold")[
    Gauge-Equivariant Message Passing for Lattice Gauge Theory: \
    an Exact Sampler and a Learned Solver That Cannot Bias It
  ]
  #v(0.9em)
  #text(size: base + 0.5pt)[Lorenzo Liuzzo]
  #v(0.2em)
  #text(size: base - 1pt, style: "italic")[AI Models for Physics · code at #link("https://github.com/lorenzoliuzzo/EGNN")[github.com/lorenzoliuzzo/EGNN]]
  #v(1.2em)
  #block(width: if twocol { 82% } else { 85% })[
    #set par(justify: true, first-line-indent: 0em)
    #set text(size: base - 1pt)
    Can a gauge-equivariant network make an exact lattice simulation cheaper without
    changing what it samples? This summary builds lattice gauge theory as message passing on
    a graph, where sending a message along a link is parallel transport, and validates an
    exact Hybrid Monte Carlo sampler on it against exact results in 2D U(1) and 3D SU(2) and
    on the electroweak sector. With fermions the cost is the Dirac solve: in the 2D
    Schwinger model conjugate gradient needs #num("cg.L32.growth", digits: 0) times more
    iterations near the critical mass at $L = 32$. A gauge-equivariant network is trained to precondition that solve; it
    changes how fast the solver converges and never what it converges to, so the sampler
    stays exact. #text(fill: muted)[Results of the preconditioner: to be added.]
  ]
]
#if twocol {
  place(top + center, float: true, scope: "parent", clearance: 1.6em, title-block)
} else {
  align(center, title-block)
}

= Introduction

Lattice gauge theory puts a quantum field theory on a grid: matter on the sites, the gauge
field as group elements on the links. A graph neural network does the same thing with
different words: features on the nodes, messages along the edges. The two coincide once a
message is transported by the link it travels along; then every layer respects the local
gauge symmetry by construction, the property equivariant networks are built for. Rayat,
Li and Chern use this to _learn_ observables from configurations @rayat2026. Here the same
algebra implements the exact operators of the theory, and the question is where a network
can help without making the simulation approximate.

@sec-graph sets up the theory as message passing and @sec-sampler validates the exact sampler
built on it. @sec-cost locates the cost: the Dirac solve, which grows sharply toward the
critical mass. @sec-precond introduces the learned preconditioner, whose results
@sec-results reports, and @sec-conclusions states what is shown and what is not. Every
number in the text is written by the code that computed it and read into the document
from one file.

= Gauge theory on a graph <sec-graph>

Sites are nodes and links are directed edges carrying a group element $U_e$. A gauge
transformation $G_x$ acts as
$ U_e -> G_("dst") U_e G_("src")^dagger, quad psi_x -> G_x psi_x, $ <eq-gauge>
so a message $U_e psi_("src")$ arriving at the destination transforms like the field there:
the aggregation step of a graph network is the covariant hop of lattice field theory. The
Wilson action $S_G = beta sum_p (1 - "Re" U_p)$ and the Wilson–Dirac operator
#if twocol [
  $ D = (m_0 + 2r) - 1/2 sum_(mu) [(r - gamma_mu) T_(+mu) \
    + (r + gamma_mu) T_(-mu)], $ <eq-dirac>
] else [
  $ D = (m_0 + 2r) - 1/2 sum_(mu) [(r - gamma_mu) T_(+mu) + (r + gamma_mu) T_(-mu)], $ <eq-dirac>
]
with the transported hops
#if twocol [
  $ T_(+mu) psi(x) = U_mu (x) psi(x + hat(mu)), \
    T_(-mu) psi(x) = U_mu^dagger (x - hat(mu)) psi(x - hat(mu)), $
] else [
  $ T_(+mu) psi(x) = U_mu (x) psi(x + hat(mu)), quad
    T_(-mu) psi(x) = U_mu^dagger (x - hat(mu)) psi(x - hat(mu)), $
]
are each one round of message passing. The test suite checks their invariance under random transformations of
the form @eq-gauge.

= An exact sampler, validated <sec-sampler>

The sampler is exact: in 2D U(1) the average plaquette matches the exact
$I_1(beta)\/I_0(beta)$ across $beta$. Links are updated by Hybrid Monte Carlo on the group
manifold @duane1987, with momenta in the Lie algebra, $U <- e^(i epsilon pi) U$, and a
Metropolis accept/reject step, so the chain samples $e^(-S)$ with no step-size bias. Errors
are jackknife, inflated by the integrated autocorrelation time. At $beta = 1$ the plaquette
is #num("quoted.u1_plaquette_b1") against the exact
#num("quoted.u1_plaquette_b1_exact", digits: 4), and no point of the scan
$beta in [0.25, 3]$ lies further than #num("quoted.u1_max_dev_sigma", digits: 1)$sigma$
off; in 3D SU(2) at $beta = 0.5$ it is #num("quoted.su2_plaquette_b05") against the
strong-coupling value $beta\/4 = 0.125$.

The same graph carries the electroweak sector. On thermalized SU(2)×U(1)+Higgs ensembles
the photon stays massless, $rho =$ #num("quoted.ew_rho"), and
$M_W \/ M_Z =$ #num("quoted.ew_mw_over_mz", digits: 4) against
$cos theta_W =$ #num("quoted.ew_cos_theta_w", digits: 4).

= The cost of the Dirac solve <sec-cost>

Toward the critical mass the Dirac solve becomes the bottleneck, and the more so the larger
the lattice. With dynamical fermions every HMC force needs $x = (D^dagger D)^(-1) b$, with
$D$ from @eq-dirac, solved by conjugate gradient (CG). In the 2D U(1) two-flavour Schwinger
model at $beta = 2$, CG needs #num("cg.L32.m+0.50.iters_median", digits: 0) iterations at
$L = 32$ and $m_0 = 0.5$ but #num("cg.L32.m-0.20.iters_median", digits: 0) at
$m_0 = -0.2$, #num("cg.L32.growth", digits: 1) times more (@fig-cg(a)), because the
condition number of $D^dagger D$ grows by three orders of magnitude as $m_0$ approaches the
critical mass (@fig-cg(b)). At $L = 8$ finite volume cuts the low modes off and the cost
barely moves.

#wide-figure(
  image("../plots/cg_cost.pdf", width: 100%),
  caption: [The solve gets expensive toward criticality. (a) CG iterations to a relative
    residual $10^(-8)$, median and range over three quenched configurations per volume;
    (b) the condition number of $D^dagger D$ from a dense eigensolve ($L <= 16$).
    `benchmarks/cg_cost.py`, 45 s on four CPU threads.],
) <fig-cg>

= A learned preconditioner <sec-precond>

The network $K$ is a stack of parallel-transport convolutions @lehner2023,
$ (K psi)(x) = sum_p W_p U_p (x) psi(x + p), $ <eq-ptc>
over paths $p$ of length $<= 2$ with learned spin matrices $W_p$. It is linear in $psi$
and gauge-equivariant by construction. Preconditioned CG uses $M = K K^dagger$, Hermitian
positive definite for any weights, trained to make $M D^dagger D$ close to the identity on
random vectors. Since $M$ changes how fast CG converges and never what it converges to,
the HMC ensemble stays exact. This is the setting of Calì et al. @cali2023, rebuilt on the
graph operators of @sec-graph; the ablation replaces $U_p$ in @eq-ptc by the identity, a
plain CNN with the same weights.

= Results <sec-results>

#claim(5)[A gauge-equivariant network learns a preconditioner that cuts the iterations.
_Not measured yet (21 Dec)._]
#claim(6)[Equivariance is what makes it generalize: the plain CNN loses its gain on
gauge-rotated configurations. _Not measured yet (21 Dec)._]
#claim(7)[Trained at $L = 8$, it transfers to $L = 16, 32$ without retraining.
_Not measured yet (22 Dec)._]
#claim(8)[Solutions and the pseudofermion action agree with plain CG to solver tolerance.
_Not measured yet (22 Dec)._]

= Conclusions and limits <sec-conclusions>

#text(fill: muted)[To be written from the results.] Limits already known: the study is 2D
only, while 4D SU(3) is where learned preconditioners pay in practice @lehner2023; the
electroweak transport with a Wilson term is not an exactly gauge-invariant chiral theory,
so quantitative claims rest on the vector-like sectors; flow-based samplers @kanwar2020
were set aside because their scaling to large volumes is unresolved @abbott2022scaling.

#bibliography("refs.bib", title: [References], style: "american-physics-society")
