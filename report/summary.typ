// The full write-up: every result, its methods and its checks. The two-page summary for the
// examiners is exam-summary.typ, cut from this one. Build from the repository root, in
// either layout from the same source:
//   typst compile --root . report/summary.typ                                  (one column)
//   typst compile --root . --input columns=2 report/summary.typ report/summary-2col.pdf
#import "common.typ": num, numbers
#import "article.typ": article, title-block, wide-figure as article-wide-figure
#import "diagrams.typ": lattice-diagram, hmc-flow-diagram, stencil-diagram, network-diagram

#let twocol = sys.inputs.at("columns", default: "1") == "2"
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
    changing what it samples? This summary builds lattice gauge theory as message passing on
    a graph, where sending a message along a link is parallel transport, and validates an
    exact Hybrid Monte Carlo sampler on it against exact results in 2D U(1) and SU(3),
    3D SU(2) and the electroweak sector, and shows that the same tests catch it when it is
    broken on purpose. With fermions the cost is the Dirac solve: in the 2D
    Schwinger model conjugate gradient needs #num("cg.L32.growth", digits: 0) times more
    iterations near the critical mass at $L = 32$. A gauge-equivariant network is trained
    to precondition that solve; it changes how fast the solver converges and never what it
    converges to, so the sampler stays exact. Trained on $8 times 8$ lattices only, it cuts
    the iterations at $L = 32$ by a factor #num("lp.L32.m-0.20.transport.gain") near the
    critical mass and #num("lp.L32.m+0.20.transport.gain") away from it, with the same count
    after a random gauge rotation, while a plain CNN of the same size gains nothing, and near
    the critical mass makes the solve slower than no preconditioner at all. Every solution agrees with conjugate gradient to solver
    tolerance. The gain
    is smallest where it is needed most: near the critical mass a few topological modes
    and a band of low modes lie beyond the network's reach, and deflating the 32 lowest
    as well cuts the iterations #num("dg.defl.L32.k32.transport.gain")-fold at $L = 32$. One
    preconditioned step costs #num("lp.cpu.L32.step_cost", digits: 1) plain ones, so the
    solve is #num("lp.cpu.L32.m-0.20.time_gain") times faster on the clock near the
    critical mass and #num("lp.cpu.L32.m+0.20.time_gain") times away from it than plain
    CG, though not yet faster than even–odd CG, the classical baseline. Inside a dynamical
    two-flavour simulation two chains run with and without it take the same accept/reject
    decisions over #num("sw.twin.n_traj", digits: 0) trajectories, with
    #num("sw.twin.iteration_gain.min", digits: 0) times fewer solver iterations or more, and
    the pion mass is consistent with the $m^(2\/3)$ law of the Schwinger model.
  ],
)

= Introduction

The forces of the Standard Model are gauge theories: the matter fields carry a charge, and
the physics is unchanged if the phase (or, for the strong force, the SU(3) frame) in which
that charge is described is rotated independently at every point of spacetime. Where the
coupling is small, perturbation theory computes their predictions as a series in the
coupling. Where it is large, as for quarks bound into hadrons, the series is useless, and
the facts that matter most, that quarks are never seen alone and that a pion is light,
come from the theory as a whole. Lattice gauge theory computes them from first principles
@wilson1974 @gattringer2010: space and time become a grid of spacing $a$, the path integral
becomes an ordinary integral over finitely many variables with a positive weight, and Monte
Carlo estimates it. The result is exact up to a statistical error that shrinks as more
configurations are drawn, and up to the limits $a -> 0$ and infinite volume, which are
taken by extrapolation.

Almost all of the cost of such a simulation goes into one operation. With dynamical
quarks, every update of the gauge field needs the solution of a large, sparse linear
system for the lattice Dirac operator, and that system becomes ill-conditioned exactly as
the quark mass approaches the light, physical value one wants (@sec-cost). A network can
enter a simulation in two ways with very different consequences. It can replace the
sampler, as normalizing flows do @kanwar2020, and then exactness has to be restored by an
accept/reject step or by reweighting. Or it can accelerate an algorithm that is already
exact without changing the distribution it samples. This summary takes the second road: a
network that preconditions the Dirac solve changes how fast the solver converges and never
what it converges to, and the sampler's accept/reject step does not involve it at all.

The network can be built from the theory's own operations. Lattice gauge theory puts matter
on the sites and the gauge field on the links, as group elements that carry a field from
one site to the next; a graph neural network puts features on the nodes and passes messages
along the edges @gilmer2017. The two coincide once each message is carried by the link it
travels along. Then every layer respects the local gauge symmetry by construction, the
property equivariant networks are designed for @cohen2019 @bronstein2021. Lattice
gauge-equivariant convolutions @favoni2022 and gauge-equivariant graph networks @rayat2026
use this to _learn_ observables from configurations. Here the same algebra implements the
exact operators of the theory, and the question is where a network can help without making
the simulation approximate.

@sec-lgt recalls lattice gauge theory, @sec-graph and @sec-sampler build and validate the
exact simulation, @sec-qcd measures confinement and the pion with it, @sec-cost locates
its cost, @sec-precond introduces the learned
preconditioner and its structure, @sec-results measures it, @sec-diagnosis traces where
it falls short, @sec-su3 carries it to four-dimensional SU(3), and @sec-evidence asks
which of these tests could have failed; methods are in @sec-methods. Every number is written by the code that computed it.

= Lattice gauge theory in brief <sec-lgt>

_From quantum to statistical mechanics._ A path integral weights every history of the
fields by $e^(i S)$, a phase that oscillates too fast for any sampling method. Continued to
imaginary time, $t -> -i tau$, the phase becomes a real weight $e^(-S)$ with $S$ the
Euclidean action, and an expectation value takes the form of a thermal average,
$ chevron.l O chevron.r = 1/Z integral cal(D) U thin O[U] thin e^(-S[U]), $ <eq-pathint>
with the action in the role of energy over temperature. Real-time information is not lost:
masses, for example, appear as decay rates $e^(-m tau)$ of correlation functions in
imaginary time, which is how @sec-qcd measures the pion. Once the quarks are integrated out
(below) the weight is real and positive, so Monte Carlo can sample it: it draws
configurations $U$ with probability $e^(-S[U]) \/ Z$ and averages $O$ over them. A
hypercubic grid of spacing $a$ makes the integral finite-dimensional, and it is the one
regulator that keeps the gauge symmetry exact @wilson1974 @gattringer2010; physics is the
continuum limit $a -> 0$.

_Why the gauge field lives on the links._ A gauge symmetry rotates the internal frame of a
charged field independently at every point, $psi(x) -> G(x) psi(x)$, with $G(x)$ a phase
$e^(i alpha(x))$ for U(1) and a unitary $3 times 3$ matrix of unit determinant for SU(3).
Any derivative compares the field at two different points, $psi(x + hat(mu)) - psi(x)$,
whose frames are rotated differently, so the difference has no definite transformation
law. Continuum theory repairs this with the covariant derivative and the gauge field
$A_mu$. The lattice repairs it with one group element per link, the parallel transporter
$U_mu (x) = e^(i a g A_mu (x)) in G$, which carries a field at $x + hat(mu)$ back to $x$
and transforms as
$ U_mu (x) -> G(x) thin U_mu (x) thin G(x + hat(mu))^dagger $ <eq-link>
so that $U_mu (x) psi(x + hat(mu))$ transforms like $psi(x)$ and can be compared with it.
The links, not the potential $A_mu$, are the variables that are integrated over. Products
of links along an open path transform at its two ends; only along a closed loop do the $G$
cancel, under the trace, so closed loops are the gauge-invariant objects of pure gauge
theory. The smallest one, the plaquette
#if twocol [
  $ U_p = U_mu (x) U_nu (x + hat(mu)) U_mu^dagger (x + hat(nu)) U_nu^dagger (x) \
    = e^(i a^2 g F_(mu nu)(x) + O(a^3)), $ <eq-plaq>
] else [
  $ U_p = U_mu (x) U_nu (x + hat(mu)) U_mu^dagger (x + hat(nu)) U_nu^dagger (x)
    = e^(i a^2 g F_(mu nu)(x) + O(a^3)), $ <eq-plaq>
]
is a lattice field strength: the phase a charge picks up going once around an elementary
square measures the flux of $F_(mu nu)$ through it, as the Aharonov–Bohm phase does in the
continuum. The Wilson action adds one term per plaquette, $S_G = beta sum_p (1 - "Re"
U_p)$, which vanishes for a field-free configuration. For U(1),
$"Re" U_p = cos(a^2 g F_(mu nu)) = 1 - a^4 g^2 F_(mu nu)^2 \/ 2 + O(a^6)$, so with
$sum_x a^d -> integral d^d x$ the action tends to the Maxwell action
$1/4 integral d^d x thin F_(mu nu) F_(mu nu)$ if $beta = 1\/(g^2 a^(4-d))$ (for SU($N$),
$"Re" U_p -> "Re" "tr" U_p \/ N$ and, in four dimensions, $beta = 2N\/g^2$). Large $beta$
is weak coupling and small lattice spacing. In two dimensions $g$ has the dimension of a
mass, so the continuum limit at fixed physics is $beta = 1\/(g a)^2 -> infinity$. On a
periodic U(1) lattice the plaquette angles, each taken in $(-pi, pi]$, also add up to an
integer, the topological charge $Q = 1/(2 pi) sum_p arg U_p$, the lattice form of the flux
$1/(2 pi) integral F$: configurations fall into sectors that no small change of the links
connects.

_Quarks and the linear solve._ Quarks are fermions, described by anticommuting (Grassmann)
variables, which no computer can sample. Their action is bilinear,
$overline(psi) D psi$ with $D$ the lattice Dirac operator, and the Gaussian integral over
Grassmann variables is exact:
$ integral cal(D) overline(psi) thin cal(D) psi thin e^(-overline(psi) D psi) = det D. $
The quarks therefore leave behind only $det D[U]$, a factor in the weight of each gauge
configuration that encodes every closed quark loop. The Wilson operator obeys
$D^dagger = gamma_5 D gamma_5$, so $det D$ is real, and two degenerate flavours give
$(det D)^2 = det(D^dagger D) >= 0$, a weight that can be sampled. A determinant of a
matrix with $4 V$ rows (here) or $12 V$ (in four-dimensional QCD) is far too expensive to
compute at every update. Instead it is written as a Gaussian integral over a complex,
bosonic pseudofermion field $phi$ @gattringer2010:
$ det(D^dagger D) prop integral cal(D) phi^dagger cal(D) phi thin
  e^(-phi^dagger (D^dagger D)^(-1) phi). $ <eq-pf>
The price is the inverse in the exponent: evaluating this pseudofermion action, or the
force it exerts on the links, requires the solution $x$ of $D^dagger D thin x = phi$. That
linear solve is the cost of every simulation with dynamical quarks (@sec-cost).

_Doublers, and Wilson's way out._ The obvious lattice derivative, the symmetric difference
$[psi(x + hat(mu)) - psi(x - hat(mu))]\/2a$, turns the free Dirac operator in momentum
space into $i sum_mu gamma_mu sin(p_mu a)\/a + m$. The sine vanishes at $p_mu = 0$, as it
should, but also at the edge of the Brillouin zone, $p_mu = pi\/a$, so in $d$ dimensions
this operator describes $2^d$ particles instead of one. These doublers cannot be removed
by any local lattice operator that keeps the exact chiral symmetry of massless quarks
@nielsen1981. Wilson adds a second-derivative term which in momentum space reads
$(r\/a) sum_mu (1 - cos p_mu a)$: zero at $p = 0$, and $2r\/a$ for every component at the
zone edge, so the doublers acquire a mass that diverges as $a -> 0$ and they drop out of
the continuum limit. In position space this is @eq-dirac below. The price is chiral
symmetry: the quark mass is no longer protected from additive shifts, and the massless
point moves from $m_0 = 0$ to a negative critical mass $m_c$. Near $m_c$ the smallest
eigenvalue of $D^dagger D$ heads to zero, the slow-down of @sec-cost. Since $D$ depends on
$m_0$ only through $D(m_0) = D(0) + m_0$, each real eigenvalue $lambda$ of $D(0)$ gives a
mass $m_0 = -lambda$ at which that configuration has an exact zero mode, and on smooth
configurations the chirality-weighted count of these real modes is fixed by $Q$, the
lattice index theorem @gattringer2010. Each configuration therefore has its own critical
mass.

_The testbed: the two-flavour Schwinger model._ Most of this summary works with U(1) gauge
theory in two dimensions with two flavours of Wilson quarks: quantum electrodynamics in one
space and one time dimension @schwinger1962. It is the standard test ground for lattice algorithms, and
the setting of Calì et al. @cali2023, because it shares the features that make QCD hard
while staying cheap. Its gauge field has topological sectors, as QCD's does. Its photon is
not massless: with one massless flavour the fermions screen it into a free boson of mass
$g\/sqrt(pi)$ @schwinger1962. Its quarks are bound into a light meson, the "pion", whose
mass vanishes with the quark mass but, since two dimensions allow no Goldstone bosons
@coleman1973, as $m^(2\/3)$ rather than $m^(1\/2)$ (@sec-schwinger). And its Dirac solve
slows down near the critical mass for the same spectral reasons as in four dimensions. The
coupling sets the units: with $beta = 1\/(g a)^2$, a lattice quantity is measured in units
of $g$ through $g a = 1\/sqrt(beta)$.

= Gauge theory on a graph <sec-graph>

A message-passing network @gilmer2017 updates the feature $h_x$ of every node from the
messages its neighbours send along the edges,
$ h'_x = phi.alt (h_x, thin sum_(e: thin "src"(e) -> x) m(h_("src"(e)), thin e)), $
with learned functions $phi.alt$ and $m$. The lattice is such a graph. Sites are nodes and
links are directed edges, one per direction and orientation, carrying a group element
$U_e$; a backward edge carries $U^dagger$ of its forward partner. In this language
@eq-link reads
$ U_e -> G_("dst") U_e G_("src")^dagger, quad psi_x -> G_x psi_x, $ <eq-gauge>
and a message is gauge covariant exactly when it is _transported_: $U_e psi_("src")$
transforms with $G_("dst")$, like the field already at the destination, so the two can be
added. A map $f$ of the fields is called gauge equivariant if transforming its input
transforms its output the same way, $f(G dot U, G psi) = G f(U, psi)$; it is invariant if
the output does not change. Physical observables are invariant (traces of loops,
$psi^dagger psi$); operators that act on fields, like the Dirac operator and the network of
@sec-precond, must be equivariant, and a sum of transported messages is. The aggregation
step of a message-passing network is then the covariant hop of lattice field theory, and
the theory's operators are message-passing layers with fixed weights. The Wilson action
$S_G = beta sum_p (1 - "Re" U_p)$ @wilson1974 and the Wilson–Dirac operator
@gattringer2010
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
are each one round of message passing (@fig-lattice). Read term by term, the $gamma_mu$
parts of the hops form the symmetric covariant derivative of the naive operator, the $r$
parts with $2r$ of the diagonal form Wilson's second derivative of @sec-lgt, and $m_0$ is
the bare quark mass; in $d$ dimensions the diagonal is $m_0 + d r$, and $r = 1$
throughout. $D$ is a sparse matrix with $2d + 1$ blocks per row: it couples each site
only to itself and its nearest neighbours. The test suite checks the invariance of the
action and the equivariance of $D$ under random transformations of the form @eq-gauge,
and the identity $D^dagger = gamma_5 D gamma_5$.

#figure(
  lattice-diagram(unit: if twocol { 1.05 } else { 1.25 }),
  caption: [The lattice as a graph: fields on nodes, links $U$ on directed edges. One hop
    $T_(+mu)$ of @eq-dirac transports $psi(x + hat(mu))$ to $x$; a plaquette $U_p$ is the
    loop the Wilson action measures.],
) <fig-lattice>

= An exact sampler, validated <sec-sampler>

_How Hybrid Monte Carlo works._ Changing one link at a time decorrelates a lattice slowly,
and with quarks every change needs a new solve. Hybrid Monte Carlo @duane1987
@gattringer2010 moves all links at once. It gives each link a fictitious momentum $pi$, an
element of the Lie algebra of the gauge group drawn from a Gaussian, and defines the
energy
$ H(pi, U) = 1/2 sum_("links") "tr" pi^2 + S[U], $ <eq-hmc>
whose Boltzmann weight $e^(-H)$ is the target $e^(-S)$ times a Gaussian in $pi$. Hamilton's
equations for $H$, integrated numerically for a fictitious time (a trajectory), move the
links far through configuration space along a path of nearly constant $H$; the force on
each link is $-partial S \/ partial U$, which with quarks contains the pseudofermion term of
@eq-pf and so a solve at every step. The leapfrog integrator is reversible and preserves
phase-space volume, so accepting the end of the trajectory with probability
$min(1, e^(-Delta H))$ satisfies detailed balance with respect to $e^(-S)$ for any step
size: the integration error lowers the acceptance rate but leaves no bias. This is the
sense in which the sampler is _exact_, and it is why a preconditioner is harmless. In the
force, any solver that returns the same answer for the same links, as CG from a zero start
does, keeps the leapfrog reversible and volume preserving, so exactness survives even an
inaccurate force. In the accept step, $Delta H$ contains the pseudofermion action, whose
solve is converged to a tight tolerance ($10^(-10)$ here) whichever preconditioner is used,
so the network can change how fast that number is computed but not the number
(@fig-flow).

The sampler is exact in practice too: in 2D U(1) the average plaquette matches the exact
$I_1(beta)\/I_0(beta)$ across $beta$. Links are updated by Hybrid Monte Carlo on the group
manifold, with the accept/reject step above, so the chain samples $e^(-S)$ with no
step-size bias (@sec-methods). At $beta = 1$ the
plaquette is #num("plaq.u1.b1.00") against the exact
#num("plaq.u1.b1.00.exact", digits: 4); over the #num("plaq.u1.n_betas", digits: 0)
couplings of the scan, $beta in [0.25, 3]$ on a $6 times 6$ lattice, the pulls give
$chi^2 =$ #num("plaq.u1.chi2", digits: 1), the largest
#num("plaq.u1.max_abs_pull", digits: 1)$sigma$
(`benchmarks/hmc_plaquette_scan.py`); in 3D SU(2) at $beta = 0.5$ it is
#num("plaq.su2.b0.50") against the
strong-coupling value $I_2(beta) \/ I_1(beta) = 0.124$ (to leading order $beta\/4$)
@gattringer2010.

The same graph carries the electroweak sector. On thermalized SU(2)×U(1)+Higgs ensembles
the photon stays massless and $rho =$ #num("quoted.ew_rho"), with
$M_W \/ M_Z =$ #num("quoted.ew_mw_over_mz", digits: 4) against
$cos theta_W =$ #num("quoted.ew_cos_theta_w", digits: 4), the tree-level relations of the
Standard Model @navas2024.

= Confinement and the pion <sec-qcd>

Quenched two-dimensional SU(3), the gauge group of the strong force on a plane, confines
exactly, and its pion tests the Wilson fermions the rest of this summary solves for. Both
are measured on #num("qcd.n_configs", digits: 0) configurations of a $16 times 16$
lattice at $beta = 6$ (@fig-qcd, @sec-methods).

_String tension._ In two dimensions the plaquettes of the Wilson action are independent
variables, so a Wilson loop of area $A$ in lattice units is the product of $A$ plaquettes,
$W = chevron.l P chevron.r^A$ @gross1980, up to corrections that vanish exponentially with
the volume. The potential between static charges is then linear at every distance, with
string tension $sigma = -ln chevron.l P chevron.r$. The plaquette
#num("qcd.plaquette", digits: 4) agrees with its exact value
#num("qcd.plaquette_exact", digits: 4) from the character expansion @gross1980, and gives
$sigma =$ #num("qcd.sigma_area_law"). Two
measurements that do not assume the area law agree with it: the Creutz ratio
@creutz1980 $chi(2, 2) = -ln[W(2,2) W(1,1) \/ W(2,1)^2]$, in which perimeter and corner
terms cancel, gives #num("qcd.sigma_creutz22"); a straight line through $-ln W$ against
$A$ over every loop up to $A = 4$ has slope #num("qcd.sigma_area_fit") and intercept
#num("qcd.area_fit_intercept"), where the area law puts zero (@fig-qcd(a)). Larger loops
are lost in the noise, since $W(3,3) approx chevron.l P chevron.r^9 approx 5 times 10^(-4)$:
the signal falls exponentially with the area while the noise does not, the same problem
that makes string tensions expensive in four dimensions.

_Pion and quark mass._ The lightest meson is read off the correlator $C(t) = sum_arrow(x) "tr" |S(arrow(x),
t; 0)|^2$, with $S = D^(-1)$ the quark propagator from a point source: one Dirac solve per
colour and spin component, so that the trace is gauge invariant. By $D^dagger = gamma_5 D
gamma_5$ it is the correlator of the pseudoscalar $overline(psi) gamma_5 psi$, and on the
periodic lattice it falls as $cosh[m_pi (t - T\/2)]$. Its effective mass reaches a plateau
from $t = 3$ (@fig-qcd(b)), giving $m_pi =$ #num("qcd.m+0.30.m_pi") at $m_0 = 0.3$ down to
#num("qcd.m-0.20.m_pi") at $m_0 = -0.2$. With Wilson fermions the quark is massless not at
$m_0 = 0$ but at a critical $m_c < 0$ (@sec-lgt). Two observables locate it independently:
$m_pi^2$ vanishes there, and so does the PCAC quark mass
$m_"PCAC" = partial_t C_(A P) \/ 2 C_(P P)$ of the axial Ward identity, from the
correlator of the axial current $overline(psi) gamma_t gamma_5 psi$ with the pseudoscalar,
which the same solves provide. For free quarks both reproduce their exact values in the
test suite, the pion mass to 2% and $m_"PCAC"$ to $10^(-3)$.

The first version of this analysis, like the July one, drew a straight line
$m_pi^2 = B (m_0 - m_c)$ through every mass and found $m_c =$ #num("qcd.straight_line_m_c").
The line looks convincing (@fig-qcd(c), dashed) and is wrong: a parabola through the same
points has curvature #num("qcd.curvature"), #num("qcd.curvature_sigma", digits: 0)
standard deviations from zero. The points look collinear because they share
configurations, so their errors move together; all eight cannot even be fitted at once,
since their covariance, estimated from #num("qcd.n_configs", digits: 0) configurations, is
too ill-conditioned to invert. The analysis therefore fits only near $m_c$: the three, four
or five lightest masses, with every polynomial that leaves a degree of freedom, by the
correlated $chi^2$, keeping the fits with $p >= 0.05$. PCAC gives
$m_c =$ #num("qcd.m_c.pcac") and the pion #num("qcd.m_c.pion"), two determinations that
agree; together $m_c =$ #num("qcd.m_c.all") (statistical
#num("qcd.m_c.all.stat", digits: 3), fit and plateau choice
#num("qcd.m_c.all.sys", digits: 3)), #num("qcd.shift_sigma", digits: 0) of the straight
line's own errors away from it. Close to $m_c$, $m_pi^2$ is linear in the quark mass, the
Gell-Mann–Oakes–Renner form; in two dimensions this is not a statement about Goldstone
bosons, which cannot exist there @coleman1973, and the same law holds in the large-$N_c$
solution of two-dimensional QCD @thooft1974. These measurements replace the July ones
($8 times 8$, 20 configurations, a pion from distance shells of a single summed source).

#wide-figure(
  if "qcd.n_configs" in numbers { image("../plots/qcd_observables.pdf", width: 100%) } else {
    rect(width: 100%, height: 4cm, stroke: red)[figure pending]
  },
  caption: [Quenched 2D SU(3), $16 times 16$, $beta = 6$. (a) $-ln W$ of the Wilson loops
    against their area, and the exact area law $-A ln chevron.l P chevron.r$ (dashed).
    (b) The cosh effective mass of the pion at each bare mass $m_0$, with its plateau.
    (c) $m_pi^2$ and the PCAC quark mass against $m_0$, with the accepted correlated fits
    over the lightest masses, which vanish at the critical mass $m_c$ (dotted); the
    straight line through every $m_pi^2$ (dashed) misses it.
    `benchmarks/qcd_observables.py`, jackknife errors.],
) <fig-qcd>

= The cost of the Dirac solve <sec-cost>

Toward the critical mass the Dirac solve becomes the bottleneck, and the more so the larger
the lattice. With dynamical fermions every HMC force needs $x = (D^dagger D)^(-1) b$, with
$D$ from @eq-dirac, the pseudofermion construction of @eq-pf. The matrix
$A = D^dagger D$ is Hermitian and positive definite, far too large to factorise but cheap
to apply, since it is two rounds of message passing. Conjugate gradient (CG) @hestenes1952
needs nothing else: each iteration applies $A$ once and picks the best approximation to
$x$ in the space spanned by $b, A b, A^2 b, dots$. Its error after $k$ iterations obeys
@saad2003
$ ||x_k - x||_A <= 2 ((sqrt(kappa) - 1) / (sqrt(kappa) + 1))^k thin ||x_0 - x||_A, $ <eq-cg>
with $kappa = lambda_max \/ lambda_min$ the condition number of $A$, so reaching a
tolerance $epsilon$ takes about $(sqrt(kappa)\/2) ln(2\/epsilon)$ iterations. The largest
eigenvalue of $D^dagger D$ is set by the lattice, about $(m_0 + 2 d r)^2 approx 16$ for
the doublers at the edge of the Brillouin zone; the smallest is set by the physics. A
quark of mass $m_0 - m_c$ above the critical point gives $lambda_min prop (m_0 - m_c)^2$,
so $kappa prop (m_0 - m_c)^(-2)$ and the iteration count grows like $1 \/ |m_0 - m_c|$:
light quarks are expensive because they are light. In the 2D U(1) two-flavour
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

The network $K$ is a stack of parallel-transport convolutions @lehner2023. One layer maps
$C$ input channels, each a field with four spinor components per site, to $C'$ output
channels:
$ psi'_o (x) = sum_p sum_(i = 1)^C W_(p, o i) thin U_p (x) thin psi_i (x + p), $ <eq-ptc>
where $p$ runs over the empty path and the four one-link hops, $U_p (x)$ is the link along
$p$ (the identity for the empty path), and each $W_(p, o i)$ is a learned complex
$4 times 4$ spin matrix. $W$ acts on spin and $U$ on the gauge index, so the two commute,
and under @eq-gauge every term turns into $G_x$ times itself: the layer is
gauge-equivariant for any weights. It has no bias and no nonlinearity on purpose, because
$K$ must be linear in $psi$ for $M$ to be a fixed matrix that CG can use. Its dependence on
the gauge field is not linear. Eight layers, one field in, four channels inside and one
out (#num("lp.n_params", digits: 0) complex weights, @fig-net), make $K$ a sum over every
lattice path of at most eight links, each with a learned spin matrix times the product of
the links along it (@fig-stencil). That is the structure of the exact inverse. Writing the
hops of @eq-dirac as $T = sum_mu [(r - gamma_mu) T_(+mu) + (r + gamma_mu) T_(-mu)]$, so
that $D = (m_0 + 2r)[1 - T \/ (2(m_0 + 2r))]$, the geometric series gives the hopping
expansion @gattringer2010
$ D^(-1) = 1/(m_0 + 2r) sum_(n = 0)^infinity (T / (2(m_0 + 2r)))^n, $ <eq-hopping>
whose $n$-th term is a sum over all lattice paths of $n$ links, each weighted by the
product of its links and of spin factors $r plus.minus gamma_mu$: a quark propagates by
hopping. $K$ is a learned, truncated version of this series. Its weights can do better
than the first eight terms, because they are trained to compensate for the terms they
cannot reach, but they cannot reach further than eight links. For heavy quarks the series
converges fast and that is enough. Toward the critical mass it does not: $D$ acquires an
eigenvalue near zero, so $T\/(2(m_0 + 2r))$ acquires one near one, and the terms decay
slowly; the inverse is then dominated by long paths, a quark that travels across the
lattice, which no local network contains (@sec-diagnosis). If $K approx D^(-1)$, then
$M = K K^dagger approx (D^dagger D)^(-1)$, which reaches sixteen links. Every layer starts
as the identity on the empty path plus small noise, and the first is scaled so that
$K = 1\/(m_0 + 2r)$, the $n = 0$ term of @eq-hopping: training starts from plain CG. The price is arithmetic: $K$ alone costs
#num("lp.n_params", digits: 0) complex multiplications per site, far more than one
application of $D$. Depth buys reach, and reach buys iterations, while width mostly buys
cost: a sweep at $m_0 = -0.2$ (@sec-methods) chose this shape over the first run's four
layers of eight channels, which needed more iterations and more time.

#figure(
  network-diagram(size: if twocol { 0.72em } else { 0.85em }),
  caption: [The eight layers of $K$, @eq-ptc: one field in, four channels inside, one field
    out. Under each layer, how far away the sites are that its output depends on. $K^dagger$
    runs the same layers backwards with $W_p^dagger$ and $U_p^dagger$.],
) <fig-net>

#figure(
  stencil-diagram(unit: if twocol { 0.72 } else { 0.8 }),
  caption: [Two layers of $K$, @eq-ptc, around $x$. Each layer hops one link with its own
    $W_p U_p$; composed, they reach every site within two links, along the straight paths
    (accent) and both corner paths to each diagonal site. The trained $K$ stacks eight.],
) <fig-stencil>

A preconditioner is an approximate inverse $M approx A^(-1)$ that CG applies once per
iteration. Preconditioned CG is CG on the equivalent system
$M^(1\/2) A M^(1\/2) y = M^(1\/2) b$, $x = M^(1\/2) y$, so @eq-cg holds with $kappa(M A)$ in
place of $kappa(A)$: the closer $M A$ is to the identity, the fewer the iterations, and
$M = A^(-1)$ would finish in one. CG's optimality rests on $A$ being Hermitian and positive
definite, and the transformed system keeps that property only if $M$ has it too. Hence
$M = K K^dagger$, Hermitian by construction and positive definite whenever $K$ is
invertible, whatever the weights. The solution does not depend on $M$ at all: every HPD
$M$ gives the same $x = A^(-1) b$, and only the path to it changes. So the network cannot
bias the HMC ensemble even when it is badly trained; it can only make the solve slower
(@fig-flow). It is trained to make $M D^dagger D$ close to the identity on random vectors
$v$, by the loss $||M A v - v||^2 \/ ||v||^2$, which needs one application of $A$ per
vector and no solves. This is the setting of Calì et al. @cali2023, rebuilt on the
graph operators of @sec-graph. The ablation replaces $U_p$ in @eq-ptc by the identity: a
plain convolutional network with the same weights, which tests whether the gauge
structure, rather than the capacity, makes the difference @favoni2022. HMC leaves each
configuration in a random gauge, so a second CNN is trained and tested in the axial gauge,
with every link of a maximal tree set to one: the best a gauge-blind network can be
offered.

#figure(
  hmc-flow-diagram(size: if twocol { 0.85em } else { 0.9em }),
  caption: [Where the network acts in one HMC trajectory: it preconditions the solve
    inside the force, while the accept/reject step uses the action alone, so the chain
    stays exact.],
) <fig-flow>

= Results <sec-results>

The learned preconditioner cuts the iterations on lattices it never saw, does so in any
gauge, and leaves every solution unchanged, in less time than plain CG (even–odd CG, the
stronger classical baseline, is still faster on the clock: @sec-harder). The four claims of
Table 1 and their conditions were fixed on 4 December, before the first run (8 December).
The network measured here was chosen on 9 December, after that run, by a sweep over depth
and width that this section's test configurations took no part in (@sec-methods); the first
run's network gained #num("dg.lowmode.L32.m-0.20.f0.0.gain") to
#num("dg.lowmode.L32.m+0.20.f0.0.gain") at $L = 32$ and was slower than CG on the clock.
One model per mass is trained at $L = 8$ and tested on ten held-out configurations per
volume, at $m_0 in {0.2, 0, -0.1, -0.15, -0.2}$.

_Row 5._ At $L = 32$ and $m_0 = -0.2$ preconditioned CG needs
#num("lp.L32.m-0.20.transport.iters_median", digits: 0) iterations against
#num("lp.L32.m-0.20.cg.iters_median", digits: 0) for CG, a gain of
#num("lp.L32.m-0.20.transport.gain");; at $m_0 = 0.2$ it is
#num("lp.L32.m+0.20.transport.gain") (@fig-lp(a)). The second half of the claim fails: the
gain shrinks toward the critical mass instead of growing. There the slowest modes of
$D^dagger D$ span the lattice, while $K$ reaches eight sites (@sec-diagnosis); this is what
the multigrid structure of Lehner and Wettig @lehner2023 addresses. Against the even–odd
baseline the network still gains on iterations but not on time (@sec-harder).

_Row 6._ A random gauge rotation of every configuration changes nothing physical. The
transport network's iteration counts stay the same solve by solve, and $K$ violates
equivariance by #num("lp.equivariance_violation.transport", sci: true). The plain CNN
gains nothing at $m_0 = 0.2$ (#num("lp.L32.m+0.20.cnn.gain")) and is worse than no
preconditioner at $m_0 = -0.2$ (#num("lp.L32.m-0.20.cnn.gain")): in random gauges the links
look like noise to it, and a preconditioner fitted to noise misdirects CG. In the axial gauge it
reaches #num("lp.L32.m+0.20.cnn_fixed.gain"), and after a rotation it falls to
#num("lp.L32.m+0.20.rot.cnn_fixed.gain") (@fig-lp(b)).

_Row 7._ Trained at $L = 8$ only, the gain at $m_0 = 0.2$ rises from
#num("lp.L8.m+0.20.transport.gain") to #num("lp.L16.m+0.20.transport.gain") at $L = 16$,
#num("lp.L32.m+0.20.transport.gain") at $L = 32$ and #num("lp.L64.m+0.20.transport.gain")
at $L = 64$, a lattice 64 times larger than any it was trained on; at $m_0 = -0.2$ it goes
from #num("lp.L8.m-0.20.transport.gain") to #num("lp.L32.m-0.20.transport.gain") and
#num("lp.L64.m-0.20.transport.gain") (@fig-lp(c)). The weights act locally, so they apply
to any volume; what changes with the volume is the spectrum they meet, and at $L = 64$ plain
CG needs #num("lp.L64.m-0.20.cg.iters_median", digits: 0) iterations at $m_0 = -0.2$.

_Row 8._ Every solve stops at $||r|| \/ ||b|| < 10^(-8)$. The PCG solutions differ from
CG's by at most #num("lp.transport.max_x_rel_err", sci: true) and the pseudofermion
action by #num("lp.transport.max_spf_rel_err", sci: true);; both CNNs stay within
#num("lp.cnn_fixed.max_x_rel_err", sci: true). These gaps are the solver tolerance
amplified by the condition number, of the same size for all three models. The other half
of the claim, an ensemble from dynamical-fermion HMC with and without $M$, is in
@sec-schwinger.

_Wall time._ On four CPU threads at $L = 32$ one preconditioned step costs
#num("lp.cpu.L32.step_cost") CG steps, with $M$ applied in single precision, so at
$m_0 = -0.2$ the #num("lp.cpu.L32.m-0.20.iter_gain") times fewer iterations make the solve
#num("lp.cpu.L32.m-0.20.time_gain") times faster, and #num("lp.cpu.L32.m+0.20.time_gain") times at $m_0 = 0.2$. In the first run a step cost about fifteen CG
steps; gathering each hop once instead of scattering it edge by edge halved that, single
precision cut it again (`benchmarks/profile_step.py`), and narrower layers paid for the
extra depth.

#wide-figure(
  image("../plots/learned_preconditioner.pdf", width: 100%),
  caption: [The learned preconditioner on held-out configurations. (a) Median iterations,
    CG dashed and PCG solid. (b) Gain over CG at $m_0 = -0.2$ in the gauge each model was
    trained in (solid) and after a random gauge rotation (hatched), mean and standard error
    over ten configurations. (c) The equivariant model's gain against volume, trained at
    $L = 8$. `benchmarks/learned_preconditioner.py`, #num("lp.train_seconds", digits: 0) s
    of training per model.],
) <fig-lp>

#wide-figure(
  kind: table,
  supplement: [Table],
  table(
    columns: (auto, 1.25fr, 1.45fr, 2.3fr, auto),
    align: (center, left, left, left, left),
    stroke: (x, y) => if y <= 1 { (top: 0.6pt) } else { none },
    inset: (x: 5pt, y: 3.5pt),
    table.header([Row], [Claim], [Holds if (4 Dec)], [Measured (9 Dec)], [Verdict]),
    [5], [$M$ cuts the iterations], [fewer at every $m_0$, more so toward $m_c$],
      [#num("lp.L32.m-0.20.transport.gain") to #num("lp.L32.m+0.20.transport.gain")×
      fewer at $L = 32$; smallest at $m_c$], [in part],
    [6], [equivariance makes it generalize], [equivariant gain unchanged, CNN's drops],
      [same counts after rotation; axial-gauge CNN
      #num("lp.L32.m+0.20.cnn_fixed.gain") → #num("lp.L32.m+0.20.rot.cnn_fixed.gain")],
      [holds],
    [7], [it transfers across volume], [the gain persists at $L = 32$],
      [#num("lp.L8.m+0.20.transport.gain") at $L = 8$, #num("lp.L32.m+0.20.transport.gain")
      at 32, #num("lp.L64.m+0.20.transport.gain") at 64 ($m_0 = 0.2$)], [holds],
    [8], [the ensemble is unchanged], [agreement to solver tolerance],
      [$x$ to #num("lp.transport.max_x_rel_err", sci: true);; dynamical HMC with and
      without $M$: same accept decisions, plaquettes within
      #num("sw.twin.max_plaquette_diff", sci: true) (@sec-schwinger)],
      [holds],
    [–], [it saves time], [added after the run],
      [#num("lp.cpu.L32.m-0.20.time_gain")× faster than plain CG at $L = 32$,
      $m_0 = -0.2$ (CPU); slower than even–odd CG], [in part],
    table.hline(stroke: 0.6pt),
  ),
  caption: [The claims, each with the condition fixed before the run, and what was
    measured. Rows 1–4 are the validations of @sec-graph–@sec-cost.],
) <tab-plan>

= Why the gain shrinks near the critical mass <sec-diagnosis>

This section studies the first run's network (four layers of eight channels, Gaussian
training vectors); its low-mode result below is one of the two changes that led to the
network of @sec-results, whose gain still halves from $m_0 = 0.2$ to $-0.2$.
The network does not fail near $m_c$; it improves the spectrum equally everywhere, and a
few isolated modes of topological origin, with a band of low modes behind them, set the
cost there. A dense eigensolve of $A = D^dagger D$ and of $K^dagger A K$, which has the
spectrum of $M A$, gives the condition number with and without $M$
(`benchmarks/critical_spectrum.py`). $M$ divides it by
#num("dg.spec.L32.m+0.20.kappa_ratio", digits: 0) at $m_0 = 0.2$ and
#num("dg.spec.L32.m-0.20.kappa_ratio", digits: 0) at $m_0 = -0.2$ on the same $L = 32$
configuration, and by 43 to 45 at both masses and all three volumes. But at $m_0 = -0.2$ the
condition number left over is #num("dg.spec.L32.m-0.20.kappa_MA", digits: 0), against
#num("dg.spec.L32.m+0.20.kappa_MA", digits: 1) at $m_0 = 0.2$. Two eigenvalues carry most
of it: removing them takes it to #num("dg.spec.L32.m-0.20.kappa_MA_defl2", digits: 0), and
removing 64 to #num("dg.spec.L32.m-0.20.kappa_MA_defl64", digits: 1).

The two are the real modes of the Wilson operator of @sec-lgt, a degenerate pair because
the flavours are two (`benchmarks/topology_low_modes.py`). On each configuration the
smallest eigenvalue of $A$ follows $(m_0 - m_c)^2$, with $m_c$ the critical mass of its
nearest real mode: the logarithms correlate at
#num("dg.topo.L8.log_corr", digits: 2) over #num("dg.topo.L8.n_configs", digits: 0)
configurations at $L = 8$ and #num("dg.topo.L16.log_corr", digits: 2) at $L = 16$. The
chirality-weighted count of real modes, with the two-dimensional chirality $i gamma_1
gamma_2$, equals $-2Q$ on #num("dg.topo.L8.index_matches", digits: 0) of
#num("dg.topo.L8.n_configs", digits: 0) configurations at $L = 8$, the misses expected on
rough configurations at $beta = 2$. The per-configuration critical masses spread from
#num("dg.topo.L8.mc_min", digits: 2) to #num("dg.topo.L8.mc_max", digits: 2), so at a fixed
$m_0$ the slow-down depends on where a topological mode sits, global information that a
network reaching a few links cannot see.

The training loss barely sees these modes: on random vectors a mode has weight $1\/(4V)$.
Giving every training vector half of its weight in a random combination of the 16 lowest
eigenvectors of its training configuration (`benchmarks/lowmode_loss.py`) raises the gain at $L = 32$ from
#num("dg.lowmode.L32.m-0.20.f0.0.gain") to #num("dg.lowmode.L32.m-0.20.f0.5.gain") at
$m_0 = -0.2$ and from #num("dg.lowmode.L32.m+0.20.f0.0.gain") to
#num("dg.lowmode.L32.m+0.20.f0.5.gain") at $m_0 = 0.2$; nine tenths of the weight is
worse (#num("dg.lowmode.L32.m-0.20.f0.9.gain")). It helps everywhere and cures nothing.

Exact deflation does (`benchmarks/deflation.py`). Solving on the complement of the $k$
lowest eigenvectors of $A$ and adding their part exactly leaves the solution unchanged, to
#num("dg.defl.max_x_rel_err", sci: true). At $m_0 = -0.2$ and $L = 16$, deflating
$k = 32$ modes alone gains #num("dg.defl.L16.k32.cg.gain") and $M$ alone
#num("dg.defl.L16.k0.transport.gain");; together they gain
#num("dg.defl.L16.k32.transport.gain"), more than the product, because $M$ takes the bulk
of the spectrum and deflation its bottom. At $L = 32$
(#num("dg.defl.L32.n_configs", digits: 0) configurations) the pair gains
#num("dg.defl.L32.k32.transport.gain"). The two topological modes alone gain only
#num("dg.defl.L32.k2.cg.gain"): CG spends its iterations on the band, whose size grows with
the volume. The eigensolve is not counted, and in HMC it would follow every update; a
coarse grid @lehner2023 is the scalable way to give $K$ the same reach.

= Toward four dimensions: quenched SU(3) <sec-su3>

The physics case for learned preconditioners is four-dimensional QCD @lehner2023, and
nothing in the construction is two-dimensional: a site has eight hops instead of four, the
links are $3 times 3$ matrices, and the transport convolution of @eq-ptc takes both as they
come. A pilot (`benchmarks/su3_preconditioner.py`) trains the network of @sec-precond,
unchanged apart from its eight hop directions, on #num("su3.n_train", digits: 0) quenched
SU(3) configurations of a $4^4$ lattice at $beta = 6.0$, and tests it on
#num("su3.n_test", digits: 0) configurations of $8^4$, sixteen times the volume. The
sampler reproduces the plaquette at this coupling, #num("su3.plaquette.L8") against the
literature value 0.5937.

At $m_0 =$ #num("su3.light.m0", digits: 2), the lightest mass tested and the closest to
the critical mass, CG needs #num("su3.light.cg_iters", digits: 0) iterations and the
preconditioner cuts them #num("su3.light.gain")-fold; at $m_0 =$
#num("su3.heavy.m0", digits: 2) the gain is #num("su3.heavy.gain"). Unlike in two
dimensions the gain does not shrink toward the critical mass, but this mass is still far
from it: CG's cost has grown only from #num("su3.heavy.cg_iters", digits: 0) to
#num("su3.light.cg_iters", digits: 0) iterations. After a random SU(3)
rotation of every link and of the source the gain is #num("su3.light.rot.gain"), and the
same layers on identity links reach #num("su3.light.cnn.gain"). On four CPU threads the
learned solve at the lightest mass takes #num("su3.light.time_ratio") of CG's time. Every
solution agrees with CG's to #num("su3.max_x_rel_err", sci: true), and $K$ violates SU(3)
equivariance by #num("su3.equivariance_violation", sci: true). This is a pilot: one
coupling, one small test volume, no dynamical quarks, and a network chosen in two
dimensions.

= Dynamical quarks: the two-flavour Schwinger model <sec-schwinger>

Everything above is quenched: the configurations never feel the quarks, and the
preconditioner only solves on them. With dynamical quarks the solve moves inside the
sampler, which needs $(D^dagger D)^(-1)$ on a pseudofermion field at every step of every
trajectory, twelve solves per trajectory here. `src/schwinger.py` adds two degenerate
flavours of Wilson quarks to 2D U(1) and samples the full theory, the two-flavour
Schwinger model, at $beta =$ #num("sw.beta", digits: 0) on a $16 times 16$ lattice, at
#num("sw.n_masses", digits: 0) bare masses from $m_0 =$ #num("sw.m0.max", digits: 2) down
to #num("sw.m0.min", digits: 2), with #num("sw.n_configs", digits: 0) configurations each.

_Is it the right theory?_ On a $6 times 6$ lattice the determinant can be computed exactly,
so a quenched ensemble reweighted by $det D^dagger D$ is an independent prediction of the
dynamical one. At $m_0 =$ #num("sw.rw.m0", digits: 2) the dynamical plaquette is
#num("sw.rw.dynamical") and the reweighted quenched one #num("sw.rw.reweighted"), a pull
of #num("sw.rw.pull", digits: 1), while the quenched value #num("sw.rw.quenched") lies
#num("sw.rw.fermion_effect_sigma", digits: 0) standard deviations away: the test sees the
quarks, and the sampler gets their effect right.

_Is the ensemble unchanged by the preconditioner?_ This is the half of row 8 of
@tab-plan left open. At every mass two chains start from the same configuration and draw
the same momenta, pseudofermion noise and accept/reject random numbers for
#num("sw.twin.n_traj", digits: 0) trajectories; one solves with CG, the other with the
learned $M$, both to a relative residual of $10^(-10)$. They take the same accept/reject
decision at every trajectory, at all #num("sw.twin.n_same_accepts", digits: 0) masses, and
their plaquettes agree to $10^(-10)$ at the two lightest masses and to
#num("sw.twin.max_plaquette_diff", sci: true) at worst: molecular dynamics is chaotic, so a
difference at solver tolerance grows along a trajectory, yet each chain stays exact because
its accept step uses its own action (@fig-schwinger(a)). Inside HMC the learned $M$ cuts the
CG iterations #num("sw.twin.iteration_gain.min", digits: 1)- to
#num("sw.twin.iteration_gain.max", digits: 1)-fold (@fig-schwinger(b)) and the wall time
#num("sw.twin.time_gain.min", digits: 2)- to #num("sw.twin.time_gain.max", digits: 1)-fold;
the smallest time gain was measured while other runs loaded the machine, which the
iteration count does not feel.

_Physics._ As the quark gets lighter the pion follows it down, from
#num("sw.m+0.00.m_pi") at $m_0 = 0$ to #num("sw.m-0.15.m_pi") at $m_0 = -0.15$, while the
PCAC mass of @sec-qcd falls from #num("sw.m+0.00.m_pcac") to #num("sw.m-0.15.m_pcac"). In
the two-flavour Schwinger model the pion is not a Goldstone boson, and its mass grows as
$m_pi = A m^(2\/3) e^(1\/3)$, with $e = g a = 1 \/ sqrt(beta)$ the coupling of @sec-lgt in
lattice units, not as $m^(1\/2)$; the coefficient
$A$ is 2.008 to 2.163 depending on the approximation @albandea2025 @gattringer1999. A fit of
$m_pi = A' m_"PCAC"^p$ through the #num("sw.power_law.n", digits: 0) masses gives
$p =$ #num("sw.exponent") ($chi^2 =$ #num("sw.power_law.chi2", digits: 1) for
#num("sw.power_law.dof", digits: 0)), #num("sw.exponent_pull", digits: 1) standard
deviations from $2\/3$, and with $p = 2\/3$ fixed, $A =$ #num("sw.coefficient")
(@fig-schwinger(c)), inside the theoretical range. Both agree with the theory, but the test
is not yet sharp: the exponent is also only about one standard deviation from the $1\/2$
of a Goldstone pion, and the PCAC mass carries a renormalisation factor of order one at
this coupling, which loosens the test of $A$. Telling $2\/3$ from $1\/2$ needs lighter
masses and more statistics. The lightest pion has
$m_pi L approx 3.7$, where finite-volume effects are not yet negligible.

#wide-figure(
  image("../plots/schwinger.pdf", width: 100%),
  caption: [The dynamical two-flavour Schwinger model, $16 times 16$, $beta = 2$. (a) The
    plaquette of the twin chains at $m_0 = -0.15$, with CG (grey) and the learned $M$
    (orange), the same chain to $10^(-10)$. (b) CG iterations per trajectory against the bare
    mass. (c) The pion mass against the PCAC quark mass, with the fit (dashed) and the
    theory band for $p = 2\/3$. `benchmarks/schwinger_dynamical.py`.],
) <fig-schwinger>

= Training and testing harder <sec-harder>

The results of @sec-results compare against plain CG, use one training recipe and test
on configurations like the training ones. This section changes each of the three
(`benchmarks/even_odd.py`, `training_variants.py`, `mass_conditioned.py`,
`finetune_deflated.py`, `out_of_distribution.py`), and asks how firm a single gain is
(`evaluation_checks.py`, `many_rhs.py`).

_A stronger baseline._ Production codes first apply even–odd preconditioning: they solve
the Schur complement on the odd sites, half the size and better conditioned. It cuts CG's
iterations #num("eo.summary.L32.m-0.20.eo_over_cg", digits: 1)-fold at every mass. The
learned network still helps on top: restricted to the odd sites without retraining it cuts
even–odd CG's iterations #num("eo.summary.L32.m-0.20.eo_transfer_over_eo") times at
$L = 32$ and $m_0 = -0.2$, and trained on the Schur operator
#num("eo.claim.eo_learned_over_eo") times, #num("eo.summary.L32.m+0.20.eo_learned_over_eo")
at $m_0 = 0.2$, nearly unchanged at $L = 64$. On the clock it loses: even–odd CG is the
fastest solver at every mass, #num("eo.summary.L32.m-0.20.eo.seconds", digits: 2) s at
$L = 32$ and $m_0 = -0.2$ against #num("eo.summary.L32.m-0.20.eo_learned.seconds",
digits: 2) s with the learned $M$, whose steps cost more than the iterations they save.
Against the method a practitioner would use, the network wins on iterations and not yet on
time.

_What to train on._ Training on the solver's own residual after ten steps, differentiated
through them, is the obvious alternative to the loss of @sec-precond. It fails near the
critical mass: at $m_0 = -0.2$ it learns an $M$ that wins those ten steps and stalls after
them, and PCG then needs more iterations than CG (gain
#num("tv.scores.L32.m-0.20.unrolled_final")). Added to the standard loss with weight 0.1
it helps instead: #num("tv.scores.L32.m-0.20.mixed_final") against
#num("tv.scores.L32.m-0.20.standard_final") at $m_0 = -0.2$ and
#num("tv.scores.L32.m+0.20.mixed_final") against
#num("tv.scores.L32.m+0.20.standard_final") at $m_0 = 0.2$, both at $L = 32$. Keeping the
checkpoint with the fewest iterations on held-out configurations, instead of the last,
changes nothing.

_One network for every mass._ A single network whose layers are shared and rescaled by a
learned function of $m_0$ (@sec-methods) replaces the five per-mass ones. Trained for as
long as one of them, it is slightly worse
(#num("mc.scores.L32.m-0.20.conditioned") against
#num("mc.scores.L32.m-0.20.per_mass") at $m_0 = -0.2$, $L = 32$); trained for as long as
all five together it is better at every mass but the heaviest,
#num("mc.scores.L32.m-0.20.conditioned_long") at $m_0 = -0.2$ and
#num("mc.scores.L32.m+0.00.conditioned_long") against
#num("mc.scores.L32.m+0.00.per_mass") at $m_0 = 0$. Masses share what $K$ has to learn.

_Training where it is used._ Fine-tuning the $L = 8$ networks for 300 steps on $L = 16$
configurations, with low modes from a Lanczos eigensolver, raises the gain at $L = 32$ from
#num("ft.t3.L32.m-0.20.base") to #num("ft.t3.L32.m-0.20.finetuned") at $m_0 = -0.2$ and
from #num("ft.t3.L32.m+0.20.base") to #num("ft.t3.L32.m+0.20.finetuned") at $m_0 = 0.2$. A
network meant to run with exact deflation can be trained for it, on the complement of the
lowest modes only: with 32 modes deflated at $L = 16$ it gains
#num("ft.t4.trained_deflated") over CG, against #num("ft.t4.current") for the network of
@sec-results with the same deflation and #num("ft.t4.deflation_only") for deflation alone.

_How firm is one number?_ Five networks trained with different seeds and scored on the same
$L = 32$ configurations spread by #num("ev.e2.m-0.20.seed_spread", digits: 2) at
$m_0 = -0.2$, less than the error over configurations,
#num("ev.e2.m-0.20.config_err", digits: 2). At $m_0 = 0.2$ they spread by
#num("ev.e2.m+0.20.seed_spread", digits: 2), four times that error: two seeds land near 11.7
and three near 12.8, and the network of @sec-results is one of the lower two. Away from the
critical mass the error quoted for one network understates how much its gain depends on
training. The gain also depends on the tolerance: at $m_0 = -0.2$ it falls from
#num("ev.e4.m-0.20.1e-06.gain") at a residual of $10^(-6)$ to
#num("ev.e4.m-0.20.1e-10.gain") at $10^(-10)$, and on the hardest configuration from
#num("ev.e4.m-0.20.1e-06.smallest_gain", digits: 1) to
#num("ev.e4.m-0.20.1e-10.smallest_gain", digits: 1), because the last digits come from the
lowest modes, where the network helps least (@sec-diagnosis); at $m_0 = 0.2$ it does not
move. Training costs #num("ev.e3.L32.m-0.20.train_seconds", digits: 0) s; at $L = 32$ and
$m_0 = -0.2$ each solve saves #num("ev.e3.L32.m-0.20.seconds_saved_per_solve", digits: 2) s,
so the network pays for itself after #num("ev.e3.L32.m-0.20.break_even_solves", digits: 0)
solves, #num("ev.e3.L32.m-0.20.break_even_trajectories", digits: 0) HMC trajectories, and
after #num("ev.e3.L16.m+0.20.break_even_trajectories", digits: 0) at $L = 16$ and
$m_0 = 0.2$, the least favourable case (`benchmarks/evaluation_checks.py`).

_A whole propagator._ A pion correlator needs one solve per colour and spin of a point
source, twelve in 4D SU(3), all on one configuration, so whatever $M$ costs to set up is
shared (`benchmarks/many_rhs.py`). On $8^4$ at $m_0 = -0.7$ the twelve solves take
#num("rhs.su3.cg_iterations", digits: 0) CG iterations and
#num("rhs.su3.pcg_iterations", digits: 0) preconditioned ones, but
#num("rhs.su3.cg_seconds", digits: 0) s against #num("rhs.su3.pcg_seconds", digits: 0) s:
the propagator is #num("rhs.su3.amortised_gain", digits: 2) times faster, and
#num("rhs.u1.amortised_gain", digits: 2) times for the four solves of 2D U(1) at $L = 32$.
Setting $M$ up takes #num("rhs.su3.setup_seconds", sci: true) s, nothing next to the
solves: what limits the gain is the cost of each preconditioned step, not the setup.

_Unlike the training data._ At couplings it was not trained on, $beta = 1.5$ and $3$, the
gain at $m_0 = -0.2$ and $L = 32$ is #num("ood.coupling.b1.5.m-0.20.gain") and
#num("ood.coupling.b3.0.m-0.20.gain"), against #num("ood.coupling.b2.0.m-0.20.gain") at the
training coupling, and at $m_0 = 0.2$ it is unchanged. On the dynamical configurations of
@sec-schwinger, which no quenched training saw, it is within ten per cent of the quenched
gain at the same mass, #num("ood.dynamical.m-0.15.dynamical.gain") against
#num("ood.dynamical.m-0.15.quenched.gain") at $m_0 = -0.15$. In four dimensions, at
$m_0 = -0.75$ and $-0.8$, closer to the critical mass than the pilot of @sec-su3, networks
trained the same way gain #num("ood.su3.m-0.75.gain") and #num("ood.su3.m-0.80.gain") on
$8^4$, where CG needs up to #num("ood.su3.m-0.80.max_cg", digits: 0) iterations.

= How hard are the tests? <sec-evidence>

Agreement with theory is evidence only if a wrong simulation would have disagreed, and only
if the error bars are honest. The checks of this summary are of four kinds
(@tab-evidence), and they are not equally strong.

_Exact by construction._ Gauge equivariance, identical iteration counts after a gauge
rotation, and preconditioned CG reproducing CG hold to rounding error whenever the code is
right. They test the implementation, not the physics, and agreement to $10^(-15)$ is simply
what they must show.

_Consistency._ The area law against the Creutz ratio compares estimators on one ensemble.
It is a weak test: in two dimensions $W = chevron.l P chevron.r^A$ holds at every coupling,
so a sampler at the wrong $beta$ passes it.

_External exact values._ The plaquette against the exact solutions of 2D U(1) and SU(3),
the free-quark pion and PCAC mass, and the 4D plaquette against the literature. These can
fail, and the negative controls show that they do. On $8 times 8$ SU(3) lattices the
sampler was broken on purpose (@sec-methods). Without the accept/reject step the plaquette
moves #num("sc.no_metropolis.pull", digits: 1) standard deviations from its exact value,
#num("sc.no_metropolis_2eps.pull", digits: 0) at twice the step size; run at
$beta =$ #num("sc.wrong_beta", digits: 1) while assuming $beta = 6$, it moves
#num("sc.wrong_beta.pull", digits: 1). Each failure is caught by the test sensitive to it
and only by that one. The area-law test passes the wrong coupling
(#num("sc.wrong_beta.area_law_pull", digits: 1)$sigma$). Creutz's equality
$chevron.l e^(-Delta H) chevron.r = 1$, which an exact integrator of the right action obeys,
fails without the accept step (#num("sc.no_metropolis.exp_minus_dh")) and holds for the
correct chain (#num("sc.reference.exp_minus_dh")) and for the wrong coupling, which is a
correct sampler of the wrong theory. For the preconditioner the negative control is the
plain CNN: the same layers without the links gain nothing, or make CG slower
(@sec-results).

_Honest errors._ Across #num("sc.n_betas", digits: 0) couplings from
$beta =$ #num("sc.beta_min", digits: 0) to #num("sc.beta_max", digits: 0) the pulls against
the exact SU(3) plaquette have $chi^2 =$ #num("sc.scan_chi2", digits: 1) for
#num("sc.n_betas", digits: 0) values, the largest #num("sc.max_abs_pull", digits: 1): they
scatter like a unit Gaussian, misses of one and two standard deviations included. At $beta = 6$, #num("sc.replica.n", digits: 0) independent chains scatter by only
#num("sc.replica.spread_over_error", digits: 2) of the error each one quotes
($chi^2 =$ #num("sc.replica.chi2", digits: 1) for #num("sc.replica.n", digits: 0)): the
jackknife with its autocorrelation inflation errs on the side of too large. No agreement
here comes from errors that are too small.

_A test that failed._ The first analysis of the pion found a straight line through
$m_pi^2$ and a critical mass with a 1% error. Fitting it properly showed the line to be
rejected and the critical mass to be wrong by #num("qcd.shift_sigma", digits: 0) of its
errors (@sec-qcd).

#wide-figure(
  kind: table,
  supplement: [Table],
  {
  set par(justify: false)
  table(
    columns: (1.6fr, auto, 2.2fr),
    align: (left, left, left),
    stroke: (x, y) => if y <= 1 { (top: 0.6pt) } else { none },
    inset: (x: 5pt, y: 3.5pt),
    table.header([Check], [Kind], [Result]),
    [$K$ is gauge equivariant], [construction],
      [violation #num("lp.equivariance_violation.transport", sci: true)],
    [PCG solves what CG solves], [construction],
      [$x$ to #num("lp.transport.max_x_rel_err", sci: true)],
    [area law, Creutz ratio], [consistency],
      [agree; also at the wrong $beta$],
    [2D U(1) plaquette, $beta in [0.25, 3]$], [exact],
      [$chi^2 =$ #num("plaq.u1.chi2", digits: 1) for #num("plaq.u1.n_betas", digits: 0)],
    [2D SU(3) plaquette, $beta in [1, 10]$], [exact],
      [$chi^2 =$ #num("sc.scan_chi2", digits: 1) for #num("sc.n_betas", digits: 0)],
    [free pion, free $m_"PCAC"$], [exact], [to 2% and $10^(-3)$],
    [4D SU(3) plaquette, $beta = 6$], [literature],
      [#num("su3.plaquette.L8") vs 0.5937],
    [no accept/reject step], [control],
      [caught, #num("sc.no_metropolis.pull", digits: 1)$sigma$],
    [wrong coupling], [control],
      [caught, #num("sc.wrong_beta.pull", digits: 1)$sigma$],
    [preconditioner without links], [control],
      [gain #num("lp.L32.m+0.20.cnn.gain") vs #num("lp.L32.m+0.20.transport.gain")],
    [dynamical vs reweighted quenched], [exact],
      [pull #num("sw.rw.pull", digits: 1);; quarks a
      #num("sw.rw.fermion_effect_sigma", digits: 0)$sigma$ effect],
    [HMC with and without $M$], [construction],
      [same decisions at every trajectory],
    [independent replicas], [errors],
      [spread #num("sc.replica.spread_over_error", digits: 2) of quoted error],
    table.hline(stroke: 0.6pt),
  )
  },
  caption: [What each check can detect. Construction checks hold whenever the code is
    right; consistency checks cannot see a wrong coupling; exact and literature values can
    fail, and the controls, broken on purpose, show that they do.
    `benchmarks/sampler_checks.py`.],
) <tab-evidence>

= Conclusions and limits <sec-conclusions>

Three results carry the summary, each backed by a test that could have failed. The
sampler is exact: it reproduces the exact plaquette of 2D U(1) and SU(3) with pulls that
scatter as honest errors should, and the same tests catch it at once when it is broken on
purpose. The preconditioner cannot bias the simulation: it changes how conjugate gradient
converges, never what it converges to, and every solution agrees with CG's to solver
tolerance. And its gain is real and comes from the symmetry: on configurations it never
saw, from $L = 8$ to $L = 64$, it cuts the iterations five- to twelvefold, identically in
any gauge, and at $L = 32$ it saves wall time against plain CG, while the same layers
without the links gain nothing and a gauge-fixed network loses its gain to a rotation;
unchanged, it does the same in four-dimensional SU(3), #num("su3.light.gain",
digits: 0)-fold on $8^4$. Inside a dynamical two-flavour simulation a chain with it and a
chain without it take the same accept/reject decisions trajectory by trajectory, their
plaquettes apart only by the growth of solver-tolerance differences under chaotic
molecular dynamics, and it cuts the solver's work sevenfold or more. The same tools measure
physics: confinement with the exact string tension, and the critical mass twice, from the
pion and from the axial Ward identity, in agreement.

Three results limit the claim. The gain is smallest near the critical mass, where the
solve is most expensive, because a local $K$ cannot reach modes that span the lattice:
topological real modes of the Wilson operator and a band of low modes behind them, which
exact deflation removes (@sec-diagnosis); and the network was re-chosen after the first
run, so its advantage over the pre-registered one rests on a sweep at one mass, checked on
fresh configurations. And against even–odd preconditioning, the baseline of production
codes, the network still cuts the iterations threefold or more but not yet the wall time
(@sec-harder). Coarse-grid layers @lehner2023 are the scalable way to the reach that
deflation buys here. Apart from the pilot of @sec-su3 the study is 2D, while 4D SU(3) is
where learned preconditioners pay in practice @lehner2023; the electroweak transport with a
Wilson term is not an exactly gauge-invariant chiral theory @nielsen1981, so quantitative
claims rest on the vector-like sectors; flow-based samplers @kanwar2020 were set aside
because they lack an exactness guarantee without reweighting and their scaling to large
volumes is unresolved @abbott2022scaling.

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

_Training._ The preconditioner ensembles are HMC configurations at $beta = 2$: 30 at
$L = 8$ (20 for training, 10 held out) and 10 each at $L = 16, 32, 64$. One model per mass is
trained with Adam @kingma2015 on $||M D^dagger D v - v||^2 \/ ||v||^2$, which needs no
solves: 1500 steps of four configurations, learning rate $3 times 10^(-3)$ on a cosine
schedule, starting from $K = 1 \/ (2 + m_0)$. Each vector $v$ is half Gaussian noise and
half a random combination of the 16 lowest eigenvectors of $D^dagger D$ on its training
configuration, which noise alone almost never probes (@sec-diagnosis). Training runs in
single precision, and so does $M$ inside the solves, whose residuals and stopping test stay
in double precision; the solutions are therefore those of double-precision CG. The axial
gauge transformation is rebuilt from the links along a maximal tree and projected back onto
U(1), since single-precision links drift from unit modulus and would otherwise make it
non-unitary.

_Architecture sweep._ On 9 December, after the first run (four layers of eight channels,
Gaussian training vectors), 22 networks of 2 to 8 channels and 2 to 8 layers, each with
and without low-mode vectors, were trained at $m_0 = -0.2$ and scored at $L = 32$
(`benchmarks/architecture_sweep.py`). Iterations fell with depth and barely with width,
and wall time was lowest from four to eight layers of four channels; the deepest of them
was kept. Since the sweep scored on the first run's $L = 32$ test configurations, the
results of @sec-results use fresh $L = 16$ and $32$ ones, sampled with new seeds; the
$L = 8$ test configurations were not used by the sweep and are kept.

_Confinement and the pion._ The 2D SU(3) ensemble is #num("qcd.n_configs", digits: 0)
HMC configurations of a $16 times 16$ periodic lattice at $beta = 6$, ten trajectories apart
after 200 of warm-up (acceptance #num("qcd.acceptance", digits: 2)). Wilson loops are
averaged over every position and both orientations. Each pion correlator takes twelve CG
solves of the normal equation to $10^(-10)$, on the same configurations at every mass,
and gives both the pseudoscalar and the axial correlator. The effective masses are
averaged over $t = 3$ to $7$, and over $t = 2$ or $4$ to $7$ for the systematic. Since every
mass uses the same configurations, the fits of $m_pi^2$ and $m_"PCAC"$ against $m_0$
minimise the correlated $chi^2 = r^T C^(-1) r$, with $C$ the jackknife covariance of the
points, and $m_c$ is refitted on every jackknife subsample. The exact plaquette is
$partial_beta ln z$ of the one-link integral
$z = sum_q det[I_(q + j - i)(beta\/3)]_(i,j=1)^3$ @gross1980, checked in the test suite
against its strong-coupling limit and a direct Monte Carlo average over the group.

_Sampler checks._ On $8 times 8$ lattices, each chain is 300 trajectories of step-size
tuning and #num("sc.n_traj", digits: 0) of measurement, with the plaquette measured after
every trajectory. The broken samplers start from the tuned chain and then accept every
trajectory, at the tuned step size or at twice it, or run at $beta = $
#num("sc.wrong_beta", digits: 1) while the test assumes $beta = 6$
(`benchmarks/sampler_checks.py`).

_Four dimensions._ The SU(3) ensembles of @sec-su3 are HMC configurations of periodic
$4^4$ and $8^4$ lattices at $beta = 6.0$, twenty trajectories apart after 1000 of warm-up
from a cold start; with 200, the plaquette had not yet come down to equilibrium.
Training, low-mode vectors and solves follow the 2D ones, with $K$ starting from
$1 \/ (4 + m_0)$, the inverse of the diagonal of $D$ in four dimensions.

_Dynamical quarks._ The 4-component Wilson operator of 2D is two copies of the 2-component
one; the projector $P = (1 + i gamma_3 gamma_4)\/2$ commutes with $D$ and $gamma_5$ and
selects one copy, so pseudofermions $phi = gamma_5 D gamma_5 P eta$ with Gaussian $eta$ give
$det D^dagger D$ of one copy, two flavours, where all four spin components would give four.
The pseudofermion action $phi^dagger (D^dagger D)^(-1) phi$ is solved by CG to $10^(-10)$
in double precision from a zero start, and its force by automatic differentiation of
$-||D x||^2$ with the solution $x$ held fixed. HMC uses ten leapfrog steps of $0.1$,
#num("sw.n_traj", digits: 0) trajectories after 200 of warm-up, measuring every tenth, from
a thermalised quenched start: a cold start at $m_0 = 0$ sits on the free Wilson zero mode.
The test suite checks the two-flavour count, the force against finite differences and
reversibility. The pion and PCAC masses use the correlators of @sec-qcd with
$gamma_5$, which here is the triplet pion, connected diagrams only.

_Training variants._ The mass-conditioned network multiplies the output of every layer
by $exp(a + b m_0 + c m_0^2)$, one real factor per layer and channel, and $K$ by
$1 \/ (2 + m_0)$; a real diagonal is its own adjoint, so $M = K K^dagger$ stays Hermitian
positive definite at every mass, which the test suite checks. Each of its training steps
draws a mass at random per vector. The fine-tuning runs 300 steps at learning rate
$10^(-3)$ on eight new $L = 16$ configurations, with the 16 lowest modes from 200 Lanczos
steps with full reorthogonalisation, checked against a dense eigensolve. The deflated
network is trained at $L = 8$ on $P A P$, with $P$ the projector off the 8 lowest
eigenvectors and its low-mode vectors drawn from the next 16.

_Software and compute._ PyTorch @paszke2019 and PyTorch Geometric @fey2019. Everything
runs on four CPU threads of a laptop.

#bibliography("refs.bib", title: [References], style: "american-physics-society")
