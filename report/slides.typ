// The 12-slide talk (~12 min). Theme: ~/projects/tfim/presentation/presentation_conf.typ.
// Build from the repository root: typst compile --root . report/slides.typ
#import "slides_conf.typ": *
#import "common.typ": num, claim
#import "diagrams.typ": lattice-diagram, hmc-flow-diagram, stencil-diagram

#show: bamboo-theme.with(
  title: [Gauge-Equivariant Message Passing for Lattice Gauge Theory],
  author: [Lorenzo Liuzzo],
  date: [AI Models for Physics · 12 January 2027],
)

#title-slide(subtitle: [an exact sampler, and a learned solver that cannot bias it])

== Message passing along links is parallel transport

#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [
    - sites = nodes, links = edges carrying $U_e in G$
    - gauge transformation: $U_e -> G_"dst" U_e G_"src"^dagger$, $psi_x -> G_x psi_x$
    - a message $U_e psi_"src"$ transforms like the field it arrives at
    - Wilson action and Wilson–Dirac operator are each *one round of message passing*
  ],
  [
    #align(center, lattice-diagram(unit: 2.0))
    #claim(1)[Every operator is gauge-equivariant by construction; the test suite checks it
    under random transformations.]
    #text(size: 0.8em, fill: muted)[Same algebra, learned observables: Rayat, Li & Chern 2026.
    Here it implements exact operators.]
  ],
)

== The sampler is exact, and the graph carries the SM groups

#table(columns: (2.2fr, 1fr, 1fr),
  [check], [HMC], [exact / expected],
  [2D U(1) plaquette, $beta = 1$], [#num("quoted.u1_plaquette_b1")],
    [#num("quoted.u1_plaquette_b1_exact", digits: 4)],
  [3D SU(2) plaquette, $beta = 0.5$], [#num("quoted.su2_plaquette_b05")], [$beta\/4 = 0.125$],
  [electroweak $rho$], [#num("quoted.ew_rho")], [1],
  [$M_W \/ M_Z$ vs $cos theta_W$], [#num("quoted.ew_mw_over_mz", digits: 4)],
    [#num("quoted.ew_cos_theta_w", digits: 4)],
  [2D SU(3) plaquette, #num("sc.n_betas", digits: 0) couplings],
    [$chi^2 =$ #num("sc.scan_chi2", digits: 1)], [exact (Gross–Witten)],
)
#v(0.3em)
- *broken on purpose, caught:* no accept/reject step
  #num("sc.no_metropolis.pull", digits: 1)$sigma$, wrong $beta$
  #num("sc.wrong_beta.pull", digits: 1)$sigma$ from the exact plaquette
- *errors honest:* independent replicas scatter by
  #num("sc.replica.spread_over_error", digits: 2) of the quoted error
#align(center, text(size: 0.8em, fill: muted)[HMC on the group manifold, Metropolis
  accept/reject, jackknife errors inflated by $tau_"int"$.])

== Toward criticality the Dirac solve becomes the bottleneck

#figure(image("../plots/cg_cost_slide.pdf", height: 68%))
#align(center)[CG iterations grow #num("cg.L32.growth", digits: 1)× at $L = 32$
  between $m_0 = 0.5$ and $-0.2$; at $L = 8$ they barely move.]

== A learned preconditioner that cannot bias the sampler

#grid(columns: (1.1fr, 1fr), gutter: 1.2em,
  [
    $ (K psi)(x) = sum_p W_p U_p (x) psi(x + p) $
    - parallel-transport convolutions over one-link hops; 8 layers of 4 channels see 8 sites
    - $M = K K^dagger$: Hermitian positive definite for any weights
    - trained so that $M D^dagger D approx 1$
    #align(center, stencil-diagram(unit: 1.3))
  ],
  [
    #align(center, hmc-flow-diagram(size: 0.85em))
    #block(inset: (x: 0.8em, y: 0.6em), stroke: (left: 2pt + accent),
      fill: rgb("#F7F1EC"))[$M$ changes *how fast* CG converges, never *what* it
      converges to: the HMC ensemble stays exact.]
    #text(size: 0.8em, fill: muted)[Setting of Calì et al. 2023 (2D Schwinger model);
    layers after Lehner & Wettig 2023.]
  ],
)

== A gauge-equivariant network cuts the iterations

#figure(image("../plots/learned_preconditioner_slide.pdf", height: 66%))
#grid(columns: (1fr, 1fr, 1fr), gutter: 1em,
  text(size: 0.8em)[(a) at $L = 32$, $m_0 = -0.2$:
    #num("lp.L32.m-0.20.cg.iters_median", digits: 0) →
    #num("lp.L32.m-0.20.transport.iters_median", digits: 0) iterations],
  text(size: 0.8em)[(b) solid: training gauge; hatched: after a random rotation],
  text(size: 0.8em)[(c) trained at $L = 8$ only, applied unchanged up to $L = 32$],
)

== Equivariance is what makes it generalize

#table(columns: (2.2fr, 1fr, 1fr),
  [gain over CG, $L = 32$, $m_0 = 0.2$], [training gauge], [rotated],
  [transport network], [#num("lp.L32.m+0.20.transport.gain")],
    [#num("lp.L32.m+0.20.rot.transport.gain")],
  [plain CNN], [#num("lp.L32.m+0.20.cnn.gain")], [#num("lp.L32.m+0.20.rot.cnn.gain")],
  [CNN in the axial gauge], [#num("lp.L32.m+0.20.cnn_fixed.gain")],
    [#num("lp.L32.m+0.20.rot.cnn_fixed.gain")],
)
#v(0.4em)
- the transport network's iteration counts are identical, configuration by configuration
- HMC leaves configurations in random gauges: to a plain CNN the links are noise
- fixing the gauge buys a gauge-blind network a gain that a rotation takes away
#claim(6)[Holds: the equivariant gain is unchanged, the CNN's drops below 1.]

== Trained at L = 8, it transfers to larger lattices

#table(columns: (1.6fr, 1fr, 1fr, 1fr),
  [gain over CG], [$L = 8$], [$L = 16$], [$L = 32$],
  [$m_0 = 0.2$], [#num("lp.L8.m+0.20.transport.gain")],
    [#num("lp.L16.m+0.20.transport.gain")], [#num("lp.L32.m+0.20.transport.gain")],
  [$m_0 = -0.2$], [#num("lp.L8.m-0.20.transport.gain")],
    [#num("lp.L16.m-0.20.transport.gain")], [#num("lp.L32.m-0.20.transport.gain")],
)
#v(0.4em)
- the same #num("lp.n_params", digits: 0) weights on lattices 16 times larger, no retraining
- the gain *shrinks* toward the critical mass: the slow modes span the lattice, $K$ sees
  8 sites
#claim(7)[Holds. Row 5 holds in part: fewer iterations at every $m_0$, but least near
$m_c$.]

== Exactness is untouched, and time is saved

#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [
    *Exactness* (all solves, all models)
    - every solve: $||r|| \/ ||b|| < 10^(-8)$
    - solution vs CG: within #num("lp.transport.max_x_rel_err", sci: true)
    - pseudofermion action: within #num("lp.transport.max_spf_rel_err", sci: true)
    - equivariance of $K$: violated by
      #num("lp.equivariance_violation.transport", sci: true)
    #claim(8)[Holds: the solver here, the HMC chain on the next slide.]
  ],
  [
    *Wall time* (CPU, $L = 32$, $m_0 = -0.2$)
    - one PCG step = #num("lp.cpu.L32.step_cost") CG steps
    - #num("lp.cpu.L32.m-0.20.iter_gain")× fewer iterations
    - so #num("lp.cpu.L32.m-0.20.time_gain")× *faster* on the clock
      (#num("lp.cpu.L32.m+0.20.time_gain")× at $m_0 = 0.2$)
    #text(size: 0.8em, fill: muted)[$M$ in single precision inside a double-precision
    solve; the network was re-chosen on 9 Dec by a depth–width sweep and tested on fresh
    configurations. The first run's 8 × 4 network was slower than CG.]
  ],
)

== Inside dynamical HMC, the chain does not change

#figure(image("../plots/schwinger_slide.pdf", height: 62%))
#grid(columns: (1fr, 1fr, 1fr), gutter: 1em,
  text(size: 0.8em)[(a) two-flavour Schwinger model, $16^2$: HMC with CG and with $M$,
    same random numbers. Same accept/reject at every trajectory, plaquette to $10^(-10)$],
  text(size: 0.8em)[(b) #num("sw.twin.iteration_gain.min", digits: 1)–#num(
    "sw.twin.iteration_gain.max", digits: 1)× fewer CG iterations per trajectory;
    the sampler itself checked against exact reweighting
    (pull #num("sw.rw.pull", digits: 1))],
  text(size: 0.8em)[(c) $m_pi prop m_"PCAC"^p$: $p =$ #num("sw.exponent"), theory $2\/3$;
    $1\/2$ not yet excluded with five masses],
)

== Harder tests: a real baseline, new data, many seeds

#table(columns: (2.3fr, 1.3fr, 2fr),
  [test ($L = 32$, $m_0 = -0.2$ unless noted)], [gain over baseline], [verdict],
  [vs even–odd CG, the production baseline], [#num("eo.claim.eo_learned_over_eo")× iterations],
    [time: even–odd faster, #num("eo.summary.L32.m-0.20.eo.seconds", digits: 2) s vs
    #num("eo.summary.L32.m-0.20.eo_learned.seconds", digits: 2) s],
  [4D SU(3), $8^4$, $m_0 = -0.8$], [#num("ood.su3.m-0.80.gain")×], [holds near $m_c$],
  [unseen couplings, $beta = 1.5$ / $3$], [#num("ood.coupling.b1.5.m-0.20.gain") /
    #num("ood.coupling.b3.0.m-0.20.gain")], [vs #num("ood.coupling.b2.0.m-0.20.gain") at
    $beta = 2$],
  [dynamical configurations, $L = 16$, $m_0 = -0.15$],
    [#num("ood.dynamical.m-0.15.dynamical.gain")], [vs
    #num("ood.dynamical.m-0.15.quenched.gain") quenched],
  [five training seeds], [spread #num("ev.e2.m-0.20.seed_spread", digits: 2)],
    [$m_0 = +0.2$: spread #num("ev.e2.m+0.20.seed_spread", digits: 2), above the error],
  [training cost paid back after], [#num("ev.e3.L32.m-0.20.break_even_trajectories",
    digits: 0) trajectories], [17 s of training],
  [one network for all masses], [#num("mc.scores.L32.m-0.20.conditioned_long")×],
    [vs #num("mc.scores.L32.m-0.20.per_mass")× per-mass],
)

== What it shows, and what it does not

- *Shown:* lattice gauge theory as gauge-equivariant message passing; an exact sampler,
  validated by tests that catch it when broken; a learned preconditioner that cuts CG
  iterations #num("lp.L32.m-0.20.transport.gain")–#num("lp.L32.m+0.20.transport.gain")×
  at $L = 32$, in any gauge, in less wall time than CG, and leaves a dynamical HMC chain
  unchanged trajectory by trajectory; #num("su3.light.gain", digits: 0)× in 4D SU(3).
- *Not shown:* a gain that grows toward criticality; a wall-time win over even–odd CG.
- *Limits:* mostly 2D, 4D quenched only; the chiral electroweak transport with a Wilson term is not exactly
  gauge invariant; flows set aside (no accept/reject, unresolved volume scaling).
