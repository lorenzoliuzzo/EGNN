// The 2-page summary for the examiners (only the first two pages are read), written
// once. summary.typ sets it in TFIM's report template (~/projects/tfim/report/report.typ)
// unchanged; summary_2col.typ sets the same template in two columns. The two-column
// version changes only what two columns force: the column count and gutter, the title
// block and the wide figure spanning both columns. Fonts, sizes, margins, headings and
// captions are TFIM's in both.
#import "common.typ": num, claim, ink, muted, accent

#let summary(columns: 1) = {
  let two = columns == 2

  set document(
    title: "Gauge-Equivariant Message Passing for Lattice Gauge Theory",
    author: "Lorenzo Liuzzo",
  )
  set page(paper: "a4", margin: (x: 2.2cm, y: 2.4cm), numbering: "1", columns: columns)
  set std.columns(gutter: 0.8cm)
  set text(font: "Libertinus Serif", size: 10.5pt, fill: ink)
  set par(justify: true, leading: 0.6em)
  set heading(numbering: "1.1")
  show heading: set text(fill: ink)
  show figure.caption: set text(size: 9pt)
  set math.equation(numbering: "(1)")
  // an inline formula never breaks across lines ("beta =" / "2"), which narrow columns
  // otherwise do often
  show math.equation.where(block: false): box

  let head = [
    #align(center)[
      #text(size: 17pt, weight: "bold")[Gauge-Equivariant Message Passing for Lattice Gauge Theory]
      #v(0.2em)
      #text(size: 12pt)[an exact sampler, and a learned solver that cannot bias it]
      #v(0.6em)
      #text(fill: muted)[Lorenzo Liuzzo · AI Models for Physics]
    ]

    #v(1em)
    #set align(left)
    *Guiding question.* Can a gauge-equivariant network make an exact lattice simulation
    cheaper without changing what it samples? We build lattice gauge theory as message
    passing on a graph, validate an exact Hybrid Monte Carlo sampler on it, and train a
    gauge-equivariant network to precondition the Dirac solve that dominates the cost with
    fermions. Code: #link("https://github.com/lorenzoliuzzo/EGNN")[github.com/lorenzoliuzzo/EGNN].
  ]
  if two {
    place(top + center, float: true, scope: "parent", clearance: 1.4em, head)
  } else {
    head
  }

  [
    = Lattice gauge theory as a graph
    #claim(1)[On a lattice graph, message passing along links is parallel transport, so every
    operator is gauge-equivariant by construction.]

    Sites are nodes, links are directed edges carrying a group element $U_e$; matter fields
    live on nodes. A gauge transformation $G_x$ acts as
    $ U_e -> G_("dst") U_e G_("src")^dagger, quad psi_x -> G_x psi_x, $
    so a message $U_e psi_("src")$ arriving at the destination transforms like the field
    there: the aggregation step of a graph network is the covariant hop of lattice field
    theory. The Wilson action $S_G = beta sum_p (1 - "Re" U_p)$ and the Wilson–Dirac operator
    // one line fits a full-width column; a narrow column needs the break
    #if two [
      $ D = (m_0 + 2r) - 1/2 sum_(mu) [(r - gamma_mu) T_(+mu) \
        + (r + gamma_mu) T_(-mu)], $
    ] else [
      $ D = (m_0 + 2r) - 1/2 sum_(mu) [(r - gamma_mu) T_(+mu) + (r + gamma_mu) T_(-mu)], $
    ]
    with the transported hops
    $ T_(+mu) psi(x) = U_mu (x) psi(x + hat(mu)), \
      T_(-mu) psi(x) = U_mu^dagger (x - hat(mu)) psi(x - hat(mu)), $
    are both one round of message passing, and the test suite pins their invariance under
    random transformations. Rayat, Li and Chern use the same algebra to _learn_
    observables @rayat2026; here it implements exact operators.

    = An exact sampler, validated
    #claim(2)[The sampler is exact: the 2D U(1) plaquette matches $I_1(beta)\/I_0(beta)$ across
    $beta$.]

    Links are updated by HMC on the group manifold @duane1987 (momenta in the Lie algebra,
    $U <- e^(i epsilon pi) U$, Metropolis accept/reject), so the chain samples $e^(-S)$ with no
    step-size bias. Errors are jackknife, inflated by the integrated autocorrelation time.
    In 2D U(1) the plaquette at $beta = 1$ is #num("quoted.u1_plaquette_b1") against the exact
    #num("quoted.u1_plaquette_b1_exact", digits: 4), and no point of the scan
    $beta in [0.25, 3]$ is further than #num("quoted.u1_max_dev_sigma", digits: 1)$sigma$
    off; 3D SU(2) at $beta = 0.5$ gives #num("quoted.su2_plaquette_b05") against the strong
    coupling $beta\/4 = 0.125$.

    #claim(3)[The same graph carries the electroweak sector.]

    On thermalized SU(2)×U(1)+Higgs ensembles the photon stays massless, $rho =$
    #num("quoted.ew_rho"), and $M_W \/ M_Z =$ #num("quoted.ew_mw_over_mz", digits: 4) against
    $cos theta_W =$ #num("quoted.ew_cos_theta_w", digits: 4).

    = The bottleneck: the Dirac solve
    #claim(4)[Toward the critical mass the Dirac solve becomes the bottleneck, and the more so
    the larger the lattice.]

    With dynamical fermions every HMC force needs $x = (D^dagger D)^(-1) b$, solved by
    conjugate gradient (CG). In the 2D U(1) two-flavour Schwinger model at $beta = 2$
    (@fig-cg), CG needs #num("cg.L32.m+0.50.iters_median", digits: 0) iterations at
    $L = 32$ and $m_0 = 0.5$ but #num("cg.L32.m-0.20.iters_median", digits: 0) at
    $m_0 = -0.2$, #num("cg.L32.growth", digits: 1) times more, because the condition number
    of $D^dagger D$ grows by three orders of magnitude as $m_0$ approaches the critical
    mass. At $L = 8$ finite volume cuts the low modes off and the cost barely moves.

    #figure(
      image("../plots/cg_cost.pdf", width: 100%),
      scope: if two { "parent" } else { "column" },
      placement: if two { auto } else { none },
      caption: [The solve gets expensive toward criticality. (a) CG iterations to a relative
        residual $10^(-8)$, median and range over three quenched configurations per volume;
        (b) the condition number of $D^dagger D$ from a dense eigensolve ($L <= 16$).
        `benchmarks/cg_cost.py`, 45 s on four CPU threads.],
    ) <fig-cg>

    = A learned preconditioner that cannot bias the sampler
    The network $K$ is a stack of parallel-transport convolutions
    $ (K psi)(x) = sum_p W_p U_p (x) psi(x + p), $
    over paths $p$ of length $<= 2$ with learned spin matrices $W_p$ @lehner2023. It is linear
    in $psi$ and gauge-equivariant by construction. Preconditioned CG uses
    $M = K K^dagger$, Hermitian positive definite for any weights, trained to make
    $M D^dagger D$ close to the identity on random vectors. Since $M$ changes how fast CG
    converges and never what it converges to, the HMC ensemble stays exact. This is the
    setting of Calì et al. @cali2023, rebuilt on our graph operators; the ablation replaces
    $U_p$ by the identity, a plain CNN with the same weights.

    = Results
    #claim(5)[A gauge-equivariant network learns a preconditioner that cuts the iterations.
    _Not measured yet (21 Dec)._]
    #claim(6)[Equivariance is what makes it generalize: the plain CNN loses its gain on
    gauge-rotated configurations. _Not measured yet (21 Dec)._]
    #claim(7)[Trained at $L = 8$, it transfers to $L = 16, 32$ without retraining.
    _Not measured yet (22 Dec)._]
    #claim(8)[Solutions and the pseudofermion action agree with plain CG to solver
    tolerance. _Not measured yet (22 Dec)._]

    = Conclusions and limits
    To be written from rows 5–8. Limits already known: 2D only (4D SU(3) is where learned
    preconditioners pay in practice @lehner2023); the electroweak transport with a Wilson
    term is not an exactly gauge-invariant chiral theory, so quantitative claims rest on
    vector-like sectors; flows @kanwar2020 were set aside because their scaling to large
    volumes is unresolved @abbott2022scaling.

    #bibliography("refs.bib", title: [References], style: "american-physics-society")
  ]
}
