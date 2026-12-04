// The 2-page summary for the examiners (only the first two pages are read).
// Build from the repository root, in either layout from the same source:
//   typst compile --root . report/summary.typ                                  (one column)
//   typst compile --root . --input columns=2 report/summary.typ report/summary-2col.pdf
// Template: the TFIM report (~/projects/tfim, branch of the qc-project-plan worktree,
// report/report.typ), copied as is: physics-article style, Computer Modern, "I. SECTION"
// headings, "FIG. 1." captions; the two-column layout follows REVTeX (APS), with
// full-width figures floated across the page.
#import "common.typ": num, claim, ink, muted, accent
#import "diagrams.typ": lattice-diagram, hmc-flow-diagram, stencil-diagram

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
    iterations near the critical mass at $L = 32$. A gauge-equivariant network is trained
    to precondition that solve; it changes how fast the solver converges and never what it
    converges to, so the sampler stays exact. The measurements that test it, and when they
    are made, are set out in Table 1. #text(fill: muted)[Results of the preconditioner: to
    be added.]
  ]
]
#if twocol {
  place(top + center, float: true, scope: "parent", clearance: 1.6em, title-block)
} else {
  align(center, title-block)
}

= Introduction

Lattice gauge theory puts a quantum field theory on a grid: matter on the sites, the gauge
field as group elements on the links @wilson1974. A graph neural network does the same
thing with different words: features on the nodes, messages along the edges
@gilmer2017. The two coincide once a message is transported by the link it travels along;
then every layer respects the local gauge symmetry by construction, the property
equivariant networks are built for @cohen2019 @bronstein2021. Lattice gauge-equivariant
convolutions @favoni2022 and gauge-equivariant graph networks @rayat2026 use this to
_learn_ observables from configurations. Here the same algebra implements the exact
operators of the theory, and the question is where a network can help without making the
simulation approximate.

@sec-graph and @sec-sampler build and validate the exact simulation, @sec-cost locates its
cost, @sec-precond introduces the learned preconditioner and @sec-results how it is
tested; methods are in @sec-methods. Every number is written by the code that computed
it.

= Gauge theory on a graph <sec-graph>

Sites are nodes and links are directed edges carrying a group element $U_e$. A gauge
transformation $G_x$ acts as
$ U_e -> G_("dst") U_e G_("src")^dagger, quad psi_x -> G_x psi_x, $ <eq-gauge>
so a message $U_e psi_("src")$ arriving at the destination transforms like the field there:
the aggregation step of a message-passing network @gilmer2017 is the covariant hop of
lattice field theory. The Wilson action $S_G = beta sum_p (1 - "Re" U_p)$ @wilson1974 and
the Wilson–Dirac operator @gattringer2010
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
are each one round of message passing (@fig-lattice). The test suite checks their
invariance under random transformations of the form @eq-gauge.

#figure(
  lattice-diagram(unit: if twocol { 1.05 } else { 1.25 }),
  caption: [The lattice as a graph: fields on nodes, links $U$ on directed edges. One hop
    $T_(+mu)$ of @eq-dirac transports $psi(x + hat(mu))$ to $x$; a plaquette $U_p$ is the
    loop the Wilson action measures.],
) <fig-lattice>

= An exact sampler, validated <sec-sampler>

The sampler is exact: in 2D U(1) the average plaquette matches the exact
$I_1(beta)\/I_0(beta)$ across $beta$. Links are updated by Hybrid Monte Carlo
@duane1987 on the group manifold @gattringer2010, with a Metropolis accept/reject step, so
the chain samples $e^(-S)$ with no step-size bias (@sec-methods). At $beta = 1$ the
plaquette is #num("quoted.u1_plaquette_b1") against the exact
#num("quoted.u1_plaquette_b1_exact", digits: 4), and no point of the scan
$beta in [0.25, 3]$ lies further than #num("quoted.u1_max_dev_sigma", digits: 1)$sigma$
off; in 3D SU(2) at $beta = 0.5$ it is #num("quoted.su2_plaquette_b05") against the
leading strong-coupling value $beta\/4 = 0.125$ @gattringer2010.

The same graph carries the electroweak sector. On thermalized SU(2)×U(1)+Higgs ensembles
the photon stays massless and $rho =$ #num("quoted.ew_rho"), with
$M_W \/ M_Z =$ #num("quoted.ew_mw_over_mz", digits: 4) against
$cos theta_W =$ #num("quoted.ew_cos_theta_w", digits: 4), the tree-level relations of the
Standard Model @navas2024.

= The cost of the Dirac solve <sec-cost>

Toward the critical mass the Dirac solve becomes the bottleneck, and the more so the larger
the lattice. With dynamical fermions every HMC force needs $x = (D^dagger D)^(-1) b$, with
$D$ from @eq-dirac, the pseudofermion construction @gattringer2010, solved by conjugate
gradient (CG) @hestenes1952. CG needs a number of iterations that grows like the square
root of the condition number of $D^dagger D$ @saad2003. In the 2D U(1) two-flavour
Schwinger model @schwinger1962 at $beta = 2$, CG needs
#num("cg.L32.m+0.50.iters_median", digits: 0) iterations at $L = 32$ and $m_0 = 0.5$ but
#num("cg.L32.m-0.20.iters_median", digits: 0) at $m_0 = -0.2$,
#num("cg.L32.growth", digits: 1) times more (@fig-cg(a)), because the condition number
grows by three orders of magnitude as $m_0$ approaches the critical mass (@fig-cg(b)). At
$L = 8$ finite volume cuts the low modes off and the cost barely moves.

#wide-figure(
  image("../plots/cg_cost.pdf", width: 100%),
  caption: [The solve gets expensive toward criticality. (a) CG iterations to a relative
    residual $10^(-8)$, median and range over three quenched configurations per volume;
    (b) the condition number of $D^dagger D$ from a dense eigensolve ($L <= 16$).
    `benchmarks/cg_cost.py`, 45 s on four CPU threads.],
) <fig-cg>

= A learned preconditioner <sec-precond>

The network $K$ is a stack of parallel-transport convolutions @lehner2023 (@fig-stencil),
$ (K psi)(x) = sum_p W_p U_p (x) psi(x + p), $ <eq-ptc>
over paths $p$ of length $<= 2$ with learned spin matrices $W_p$.

#figure(
  stencil-diagram(unit: if twocol { 0.72 } else { 0.8 }),
  caption: [One layer of $K$, @eq-ptc, around $x$: straight paths (accent) and the two
    corner paths to each diagonal site, each with its own $W_p$ and transport $U_p$.],
) <fig-stencil>
 It is linear in $psi$
and gauge-equivariant by construction. Preconditioned CG uses $M = K K^dagger$, Hermitian
positive definite for any weights, trained to make $M D^dagger D$ close to the identity on
random vectors. Since $M$ changes how fast CG converges and never what it converges to,
the HMC ensemble stays exact (@fig-flow). This is the setting of Calì et al. @cali2023, rebuilt on the
graph operators of @sec-graph. The ablation replaces $U_p$ in @eq-ptc by the identity: a
plain convolutional network with the same weights, which tests whether the gauge
structure, rather than the capacity, makes the difference @favoni2022.

#figure(
  hmc-flow-diagram(size: if twocol { 0.85em } else { 0.9em }),
  caption: [Where the network acts in one HMC trajectory: it preconditions the solve
    inside the force, while the accept/reject step uses the action alone, so the chain
    stays exact.],
) <fig-flow>

= Results and next steps <sec-results>

The preconditioner is tested by four claims, rows 5–8 of Table 1, each with the
condition under which it holds fixed before the run. All reuse the cached ensembles of
@sec-cost, with ten held-out configurations per volume, over the mass window where the
cost grows, $m_0 in {0, -0.1, -0.15, -0.2}$, plus $-0.22$ and $-0.25$ to bracket the
critical mass.

#wide-figure(
  kind: table,
  supplement: [Table],
  table(
    columns: (auto, 1.2fr, 2.2fr, 1.8fr, auto),
    align: (center, left, left, left, center),
    stroke: (x, y) => if y <= 1 { (top: 0.6pt) } else { none },
    inset: (x: 5pt, y: 3.5pt),
    table.header([Row], [Claim], [Measurement], [Holds if], [Date]),
    [5], [$M$ cuts the iterations],
      [PCG iterations against $m_0$ at $L = 16$; plain and even–odd CG as baselines],
      [fewer at every $m_0$, more so toward $m_c$], [21 Dec],
    [6], [equivariance makes it generalize],
      [the same on gauge-rotated configurations, equivariant net against plain CNN],
      [equivariant gain unchanged, CNN's drops], [21 Dec],
    [7], [it transfers across volume],
      [train at $L = 8$, apply at $L = 16, 32$ without retraining],
      [the gain persists at $L = 32$], [22 Dec],
    [8], [the ensemble is unchanged],
      [$||x_"PCG" - x_"CG"|| \/ ||x||$, pseudofermion action; plaquette if HMC fits],
      [agreement to $10^(-8)$], [22 Dec],
    table.hline(stroke: 0.6pt),
  ),
  caption: [The measurements still to be made: a claim, a measurement and a condition
    fixed in advance.],
) <tab-plan>

_Next steps._ The July validation runs of @sec-sampler are rerun through the pipeline of
@fig-cg, so every number comes from one cache (15 Dec); $K$ and $M$ are built with tests
for equivariance, positive definiteness and an unchanged solution (16 Dec); rows 5–8 are
measured (21–22 Dec); code freeze 27 Dec, summary and code sent 7 Jan. If row 5 shows no
gain at these volumes, the fallback is the L-CNN task @favoni2022: regress Wilson loops
with both networks and compare them on gauge-rotated data, the same inductive bias at a
fraction of the cost.

= Conclusions and limits <sec-conclusions>

#text(fill: muted)[To be written from the results.] Limits already known: the study is 2D
only, while 4D SU(3) is where learned preconditioners pay in practice @lehner2023; the
electroweak transport with a Wilson term is not an exactly gauge-invariant chiral theory
@nielsen1981, so quantitative claims rest on the vector-like sectors; flow-based samplers
@kanwar2020 were set aside because they lack an exactness guarantee without reweighting
and their scaling to large volumes is unresolved @abbott2022scaling.

#heading(numbering: none)[Appendix: numerical methods] <sec-methods>

_Lattice and fields._ The lattice is a periodic graph with one directed edge per link and
orientation; backward links carry $U^dagger$ of their forward partner. The Dirac operator
@eq-dirac uses $4 times 4$ chiral Euclidean gamma matrices @gattringer2010 with only
$gamma_1, gamma_2$ active, a reducible representation that describes two degenerate
two-component flavours with $D^dagger = gamma_5 D gamma_5$ intact: the two-flavour
Schwinger model.

_Sampler._ Hybrid Monte Carlo @duane1987 draws momenta in the Lie algebra, integrates
with a leapfrog of ten steps whose link update is $U <- e^(i epsilon pi) U$, projects back
onto the group by a singular-value decomposition against float drift, and accepts with
probability $min(1, e^(-Delta H))$ @gattringer2010. During warm-up the step size is tuned
toward 75% acceptance by a Robbins–Monro rule with a gain decaying as $1\/sqrt(k)$, then
held fixed. On a periodic 2D torus with $N_p$ plaquettes the U(1) partition function is
$Z = sum_n I_n (beta)^(N_p)$, which gives the exact finite-volume plaquette; it differs
from $I_1(beta)\/I_0(beta)$ by at most $10^(-4)$ in the scan of @sec-sampler.

_Errors._ Every error is a single-elimination jackknife @gattringer2010, multiplied by
$sqrt(2 tau_"int")$, with the integrated autocorrelation time $tau_"int"$ summed over a
self-consistent window $W >= 5 tau_"int"$ @madras1988.

_Solver._ CG and preconditioned CG start from $x_0 = 0$ and stop at a relative residual
$||r|| \/ ||b|| < 10^(-8)$, in double precision. The ensembles of @fig-cg are quenched, at
$beta = 2$, three configurations per volume, 20 trajectories apart after 200 of warm-up.
Condition numbers come from the full spectrum of the dense $D^dagger D$ (LAPACK
@anderson1999), affordable up to $L = 16$.

_Training (planned)._ $K$ is trained at $L = 8$ with Adam @kingma2015 on
$||M D^dagger D v - v||^2$ over random vectors $v$, within five minutes of CPU time.

_Software and compute._ PyTorch @paszke2019 and PyTorch Geometric @fey2019; every
measurement runs on four CPU threads of a laptop.

#bibliography("refs.bib", title: [References], style: "american-physics-society")
