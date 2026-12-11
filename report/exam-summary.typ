// The two-page summary for the examiners (only the first two pages are read; the
// references may run onto a third). Cut from summary.typ, the full write-up, which holds
// every method and check. Build from the repository root:
//   typst compile --root . report/exam-summary.typ
#import "common.typ": num
#import "article.typ": article, title-block, wide-figure as article-wide-figure
#import "diagrams.typ": hmc-flow-diagram

#let twocol = true
#let wide-figure = article-wide-figure.with(twocol)

#show: article.with(
  title: "Gauge-Equivariant Message Passing for Lattice Gauge Theory",
  author: "Lorenzo Liuzzo",
  twocol: twocol,
)

#title-block(
  twocol: twocol,
  title: [Gauge-Equivariant Message Passing for Lattice Gauge Theory: \
    an Exact Sampler and a Learned Solver That Cannot Bias It],
  abstract: [
    Can a gauge-equivariant network make an exact lattice simulation cheaper without
    changing what it samples? Lattice gauge theory is built here as message passing on a
    graph, where a message carried along a link is parallel transport, and an exact Hybrid
    Monte Carlo sampler on it is validated against exact results. With quarks, the cost is
    the Dirac solve. A network made of parallel-transport convolutions preconditions it:
    trained on $8 times 8$ lattices only, it cuts conjugate gradient's iterations at
    $L = 32$ by a factor #num("lp.L32.m-0.20.transport.gain") near the critical mass and
    #num("lp.L32.m+0.20.transport.gain") away from it, identically in any gauge, never changes the solution, and inside dynamical two-flavour HMC leaves every
    accept/reject decision unchanged. It falls short near the critical mass, and on the clock
    against even–odd preconditioning.
  ],
)

= Setup: lattice gauge theory as message passing

In imaginary time a gauge theory is a Boltzmann average,
$chevron.l O chevron.r = Z^(-1) integral cal(D) U thin O[U] e^(-S[U])$, over gauge fields
on a grid. A gauge symmetry rotates the frame of every charged field independently at each
site, $psi_x -> G_x psi_x$, so the gauge field lives on the links, as parallel transporters
$U_e$ that carry a field from one site to the next and transform as
$ U_e -> G_("dst") U_e G_("src")^dagger. $ <eq-gauge>
Read as a graph, sites are nodes and links directed edges, and a message $U_e psi_("src")$
transforms like the field at its destination: message passing along links _is_ parallel
transport @gilmer2017 @favoni2022. The theory's own operators are then message-passing
layers with fixed weights: the Wilson action $S_G = beta sum_p (1 - "Re" U_p)$ over
elementary loops, and the Wilson–Dirac operator @gattringer2010
$ D = (m_0 + 2r) - 1/2 sum_(mu) [(r - gamma_mu) T_(+mu) \
  + (r + gamma_mu) T_(-mu)], $ <eq-dirac>
whose hops $T_(plus.minus mu)$ transport a neighbour's field to $x$. The Wilson term $r$
removes the $2^d - 1$ doublers of the naive derivative at the price of chiral symmetry:
the massless point moves to a negative critical mass $m_c$.

Quarks are integrated out exactly. Two degenerate flavours leave $det D^dagger D$, written
with a pseudofermion field as $integral cal(D) phi thin e^(-phi^dagger (D^dagger D)^(-1)
phi)$, so every force evaluation needs one solve of $A x = phi$, $A = D^dagger D$. The
sampler is Hybrid Monte Carlo @duane1987: momenta in the Lie algebra, a reversible,
volume-preserving leapfrog, and an accept step with probability $min(1, e^(-Delta H))$,
which makes it exact for any step size. It reproduces the exact plaquette of 2D U(1)
($chi^2 =$ #num("plaq.u1.chi2", digits: 1) for #num("plaq.u1.n_betas", digits: 0) couplings)
and of 2D SU(3) ($chi^2 =$ #num("sc.scan_chi2", digits: 1) for
#num("sc.n_betas", digits: 0)), and the same tests catch it when it is broken on
purpose: without the accept step the plaquette's pull from its exact value is
#num("sc.no_metropolis.pull", digits: 1)$sigma$. In quenched 2D SU(3) it
measures confinement with the exact string tension and locates $m_c =$
#num("qcd.m_c.all") twice, from the pion and from the axial Ward identity. The testbed for
what follows is the two-flavour Schwinger model, 2D U(1) with Wilson quarks, at $beta = 2$.

= Problem: the Dirac solve

Conjugate gradient (CG) solves $A x = b$ in about $sqrt(kappa)$ iterations, $kappa$ the
condition number of $A$. Near the critical mass the smallest eigenvalue of $A$ falls like
$(m_0 - m_c)^2$, so the cost grows like $1 \/ |m_0 - m_c|$, and more so on larger lattices:
at $L = 32$ CG needs #num("cg.L32.m+0.50.iters_median", digits: 0) iterations at
$m_0 = 0.5$ and #num("cg.L32.m-0.20.iters_median", digits: 0) at $m_0 = -0.2$.

#wide-figure(
  image("../plots/learned_preconditioner.pdf", width: 100%),
  caption: [The learned preconditioner on held-out configurations. (a) Median iterations,
    CG dashed and PCG solid. (b) Gain over CG at $m_0 = -0.2$ in the gauge each model was
    trained in (solid) and after a random gauge rotation (hatched). (c) The equivariant
    model's gain against volume, trained at $L = 8$. `benchmarks/learned_preconditioner.py`.],
) <fig-lp>

= Method: a preconditioner that cannot bias

Preconditioned CG with an approximate inverse $M approx A^(-1)$ converges with
$kappa(M A)$ in place of $kappa(A)$. If $M$ is Hermitian positive definite, CG remains
valid and its solution does not depend on $M$ at all: a preconditioner changes the path to
$x = A^(-1) b$, never $x$. A learned $M$ therefore cannot bias the sampler, even when
badly trained (@fig-flow). The network is $M = K K^dagger$, Hermitian by construction and
positive definite whenever $K$ is invertible, with $K$ a stack of parallel-transport
convolutions @lehner2023,
$ psi'_o (x) = sum_p sum_i W_(p, o i) thin U_p (x) thin psi_i (x + p), $ <eq-ptc>
over the empty path and the one-link hops $p$, each $W_(p, o i)$ a learned $4 times 4$
spin matrix. $W$ acts on spin and $U$ on colour, so every layer is gauge-equivariant for
any weights; there is no bias and no nonlinearity, so that $M$ is a fixed matrix. Eight
layers of four channels (#num("lp.n_params", digits: 0) complex weights) make $K$ a
learned, truncated _hopping expansion_: $D^(-1) = c^(-1) sum_n (T \/ 2c)^n$,
$c = m_0 + 2r$, is a sum over lattice paths, and $K$ weights every path of up to eight
links. Training needs no solves: on random vectors $v$ it minimises
$||M A v - v||^2 \/ ||v||^2$, each $v$ half noise and half the lowest eigenvectors of $A$.
One network per mass is trained at $L = 8$; the control is the same network with every
$U_p$ set to one, a plain CNN.

#figure(
  hmc-flow-diagram(size: 0.8em),
  caption: [Where the network acts in one HMC trajectory: it preconditions the solves; the
    accept step uses the action, whose solve is converged to $10^(-10)$ whatever $M$ is.],
) <fig-flow>

= Results

The claims and their conditions were fixed before the first run (@tab-claims). On ten
held-out configurations per volume at $L = 32$, preconditioned CG needs
#num("lp.L32.m-0.20.transport.iters_median", digits: 0) iterations at $m_0 = -0.2$
against #num("lp.L32.m-0.20.cg.iters_median", digits: 0) for CG, a gain of
#num("lp.L32.m-0.20.transport.gain"), and #num("lp.L32.m+0.20.transport.gain") at
$m_0 = 0.2$ (@fig-lp). After a random gauge rotation the counts are the same solve by
solve, while the plain CNN is _worse_ than no preconditioner at $m_0 = -0.2$
(#num("lp.L32.m-0.20.cnn.gain")): in the random gauges HMC produces, links look like
noise to it, and a CNN trained in a fixed gauge loses its gain to a rotation. The weights
act locally, so they transfer: at $L = 64$, a lattice 64 times larger than any seen in
training, the gain is #num("lp.L64.m+0.20.transport.gain") at $m_0 = 0.2$. Every solution
agrees with CG's to #num("lp.transport.max_x_rel_err", sci: true), and in four-dimensional
quenched SU(3) the same network, unchanged but for its eight hop directions, gains a factor
#num("su3.light.gain") on $8^4$.

_Dynamical quarks._ Inside two-flavour HMC on $16 times 16$ two chains start from the same
configuration with the same random numbers, one solving with CG, one with the learned $M$.
Over #num("sw.twin.n_traj", digits: 0) trajectories at each of
#num("sw.twin.n_same_accepts", digits: 0) masses they take the same accept/reject decision
every time, and $M$ cuts the solver's iterations
#num("sw.twin.iteration_gain.min", digits: 1)- to
#num("sw.twin.iteration_gain.max", digits: 1)-fold. The pion mass is consistent with the
$m^(2\/3)$ law of the Schwinger model (exponent #num("sw.exponent")), though not yet
sharply distinguished from the $1\/2$ of a Goldstone pion.

_Where it falls short._ The gain shrinks toward $m_c$, where it is needed most. A dense
eigensolve shows why: $M$ divides the condition number by the same factor at every mass,
but near $m_c$ a pair of real modes of the Wilson operator, tied to the topological
charge, and a band of low modes behind them span the lattice, beyond the reach of eight
local layers. Deflating the 32 lowest modes exactly, on top of $M$, gains a factor
#num("dg.defl.L32.k32.transport.gain") at $L = 32$. On the clock (four CPU threads,
$L = 32$, $m_0 = -0.2$) the learned solve is #num("lp.cpu.L32.m-0.20.time_gain") times
faster than plain CG, but even–odd preconditioning, the classical baseline, is faster
still: the network cuts even–odd CG's iterations by a
further factor #num("eo.claim.eo_learned_over_eo"), yet each of its steps costs more than the
iterations it saves.

#figure(
  kind: table,
  supplement: [Table],
  {
    set text(size: 8.5pt)
    set par(justify: false)
    table(
      columns: (1.3fr, 1.4fr, auto),
      align: left,
      stroke: (x, y) => if y <= 1 { (top: 0.6pt) } else { none },
      inset: (x: 3pt, y: 2.5pt),
      table.header([Claim (fixed 4 Dec)], [Measured], [Verdict]),
      [$M$ cuts the iterations, more so toward $m_c$],
        [#num("lp.L32.m-0.20.transport.gain") to #num("lp.L32.m+0.20.transport.gain")×;
        smallest at $m_c$], [in part],
      [equivariance makes it generalise], [same counts after rotation; CNN no better than CG],
        [holds],
      [it transfers across volume], [#num("lp.L64.m+0.20.transport.gain")× at $L = 64$],
        [holds],
      [the ensemble is unchanged], [same decisions in dynamical HMC], [holds],
      [it saves time (added later)], [vs CG yes; vs even–odd no], [in part],
      table.hline(stroke: 0.6pt),
    )
  },
  caption: [The pre-registered claims and what was measured.],
) <tab-claims>

= Conclusions and limits

A gauge-equivariant network can make an exact simulation cheaper without touching what it
samples: exactness comes from the algorithm, the gain from the symmetry. The limits are as clear. The gain is smallest near the critical mass,
whose slowest modes are global; coarse-grid layers @lehner2023 are the scalable way to the
reach deflation buys here. Against even–odd preconditioning the network wins on iterations,
not yet on time. And apart from a 4D pilot the study is two-dimensional.

_The code._ Each number above is written by the script that computed it, one per result
in `benchmarks/`; `report/summary.pdf` holds the methods and controls, and
`notebooks/code_tour.ipynb` runs the argument on a laptop CPU in about a minute.

#bibliography("refs.bib", title: [References], style: "american-physics-society")
