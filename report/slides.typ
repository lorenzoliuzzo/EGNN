// The talk: title + 9 slides (~10 min), then one backup slide that maps the talk onto
// the code for the code discussion. Speaker notes are hidden in the PDF; show them on a
// second screen with touying's show-notes-on-second-screen, or export to pdfpc.
// Theme: ~/projects/tfim/presentation/presentation_conf.typ.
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

#speaker-note[Gauge symmetry rotates the frame at every site, so fields at different
sites can only be compared after transport by the link. A GNN message carried by the link
is exactly that. Consequence: the Wilson action and the Dirac operator are message-passing
layers with fixed weights. ~1.5 min.]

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

#speaker-note[Exact = HMC with accept/reject: detailed balance for any step size. The
evidence is exact solutions, and the negative controls: the same tests flag a sampler
broken on purpose. ~1 min.]

#table(columns: (2.2fr, 1fr, 1fr),
  [check], [HMC], [exact / expected],
  [2D U(1) plaquette, #num("plaq.u1.n_betas", digits: 0) couplings],
    [$chi^2 =$ #num("plaq.u1.chi2", digits: 1)], [exact ($I_n (beta)$)],
  [3D SU(2) plaquette, $beta = 0.5$], [#num("plaq.su2.b0.50")], [$I_2 \/ I_1 (beta) = 0.124$],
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

#speaker-note[Quarks leave det D^dag D, a pseudofermion, and a solve at every HMC step.
CG needs ~sqrt(kappa) iterations; kappa ~ 1/(m0 - mc)^2 toward the critical mass, and the
larger the lattice the more low modes. ~1 min.]

#figure(image("../plots/cg_cost_slide.pdf", height: 68%))
#align(center)[CG iterations grow #num("cg.L32.growth", digits: 1)× at $L = 32$
  between $m_0 = 0.5$ and $-0.2$; at $L = 8$ they barely move.]

== A learned preconditioner that cannot bias the sampler

#speaker-note[The key argument of the talk. K is a learned, truncated hopping expansion:
a sum over paths of up to eight links with learned spin weights. M = K K^dag is HPD for any
weights, and any HPD M gives the same solution: only the path changes. So training can
make it slow, never wrong. ~1.5 min.]

#grid(columns: (1.1fr, 1fr), gutter: 1.2em,
  [
    $ (K psi)(x) = sum_p W_p U_p (x) psi(x + p) $
    - parallel-transport convolutions over one-link hops; 8 layers of 4 channels reach 8 links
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

#speaker-note[Trained at L = 8 only, tested on held-out configurations. Panel a: the gap
between dashed and solid. Panel b is the ablation, panel c the volume transfer; both on the
next slide. ~1 min.]

#figure(image("../plots/learned_preconditioner_slide.pdf", height: 66%))
#grid(columns: (1fr, 1fr, 1fr), gutter: 1em,
  text(size: 0.8em)[(a) at $L = 32$, $m_0 = -0.2$:
    #num("lp.L32.m-0.20.cg.iters_median", digits: 0) →
    #num("lp.L32.m-0.20.transport.iters_median", digits: 0) iterations],
  text(size: 0.8em)[(b) solid: training gauge; hatched: after a random rotation],
  text(size: 0.8em)[(c) trained at $L = 8$ only, applied unchanged up to $L = 64$],
)

== Equivariance is what makes it generalize

#speaker-note[The control is the same network with the links replaced by one. In random
gauges it is worse than no preconditioner; gauge-fixed it learns, and a rotation takes the
gain away. The transport network does not notice the rotation. Then volume: local weights
apply to any lattice. ~1.5 min.]

#text(size: 0.86em, grid(columns: (1.2fr, 1fr), gutter: 1.2em,
  [
    #table(columns: (1.6fr, 1fr, 1fr),
      [gain, $L = 32$, $m_0 = 0.2$], [trained gauge], [rotated],
      [transport network], [#num("lp.L32.m+0.20.transport.gain")],
        [#num("lp.L32.m+0.20.rot.transport.gain")],
      [plain CNN], [#num("lp.L32.m+0.20.cnn.gain")], [#num("lp.L32.m+0.20.rot.cnn.gain")],
      [CNN, axial gauge], [#num("lp.L32.m+0.20.cnn_fixed.gain")],
        [#num("lp.L32.m+0.20.rot.cnn_fixed.gain")],
    )
    #v(0.3em)
    - to a plain CNN, HMC's random gauges make the links noise: no gain, and *worse than
      no $M$* near $m_c$ (#num("lp.L32.m-0.20.cnn.gain") at $m_0 = -0.2$)
    - fixing the gauge buys a gain that a rotation takes away
    #claim(6)[Holds: equivariant gain unchanged, iteration counts identical solve by solve.]
  ],
  [
    #table(columns: (1fr, 1fr, 1fr),
      [tested at], [$m_0 = 0.2$], [$m_0 = -0.2$],
      [$L = 8$], [#num("lp.L8.m+0.20.transport.gain")], [#num("lp.L8.m-0.20.transport.gain")],
      [$L = 32$], [#num("lp.L32.m+0.20.transport.gain")],
        [#num("lp.L32.m-0.20.transport.gain")],
      [$L = 64$], [#num("lp.L64.m+0.20.transport.gain")],
        [#num("lp.L64.m-0.20.transport.gain")],
    )
    #v(0.3em)
    - the same #num("lp.n_params", digits: 0) weights on a lattice 64× larger
    - the gain *shrinks* toward $m_c$: slow modes span the lattice, $K$ reaches 8 links
    #claim(7)[Holds. Row 5 in part: least gain near $m_c$.]
  ],
))

== Inside dynamical HMC, the chain makes the same decisions

#speaker-note[Twin chains: same start, same random numbers, CG vs learned M. Same
decision at every trajectory; the plaquettes agree to 1e-10 at this mass and drift at
heavier masses only because MD is chaotic. The sampler itself is checked against exact
reweighting on 6x6. ~1.5 min.]

#figure(image("../plots/schwinger_slide.pdf", height: 62%))
#grid(columns: (1fr, 1fr, 1fr), gutter: 1em,
  text(size: 0.8em)[(a) two-flavour Schwinger model, $16^2$: HMC with CG and with $M$,
    same random numbers. Same accept/reject at every trajectory; plaquettes within
    $10^(-10)$ here ($m_0 = -0.15$), #num("sw.twin.max_plaquette_diff", sci: true) at worst
    (chaotic MD)],
  text(size: 0.8em)[(b) #num("sw.twin.iteration_gain.min", digits: 1)–#num(
    "sw.twin.iteration_gain.max", digits: 1)× fewer CG iterations per trajectory;
    the sampler itself checked against exact reweighting
    (pull #num("sw.rw.pull", digits: 1))],
  text(size: 0.8em)[(c) $m_pi prop m_"PCAC"^p$: $p =$ #num("sw.exponent"), theory $2\/3$;
    $1\/2$ not yet excluded with five masses],
)

== Exact, and what it costs: harder tests

#speaker-note[First row is the exactness claim at the level of single solves. Then the
honest part: against plain CG it saves time, against even–odd CG, what a production code
would use, it saves iterations but not time. Then out-of-distribution and seeds. ~1.5 min.]

#table(columns: (2.3fr, 1.4fr, 2fr),
  [test ($L = 32$, $m_0 = -0.2$ unless noted)], [result], [verdict],
  [solution vs CG, every solve], [within #num("lp.transport.max_x_rel_err", sci: true)],
    [tolerance: residual $< 10^(-8)$, amplified by $kappa$],
  [wall time vs plain CG (CPU)], [#num("lp.cpu.L32.m-0.20.time_gain")× faster],
    [one step = #num("lp.cpu.L32.step_cost", digits: 1) CG steps],
  [vs even–odd CG, the production baseline], [#num("eo.claim.eo_learned_over_eo")× fewer
    iterations], [*slower*: #num("eo.summary.L32.m-0.20.eo_learned.seconds", digits: 2) s vs
    #num("eo.summary.L32.m-0.20.eo.seconds", digits: 2) s for even–odd],
  [4D SU(3), $8^4$, $m_0 = -0.8$], [#num("ood.su3.m-0.80.gain")×], [holds near $m_c$],
  [dynamical configurations, $L = 16$, $m_0 = -0.15$],
    [#num("ood.dynamical.m-0.15.dynamical.gain")×], [vs
    #num("ood.dynamical.m-0.15.quenched.gain") quenched],
  [five training seeds], [spread #num("ev.e2.m-0.20.seed_spread", digits: 2)],
    [$m_0 = +0.2$: #num("ev.e2.m+0.20.seed_spread", digits: 2), above the error],
  [training cost paid back after], [#num("ev.e3.L32.m-0.20.break_even_trajectories",
    digits: 0) trajectories], [#num("ev.e3.L32.m-0.20.train_seconds", digits: 0) s of
    training],
)

== What it shows, and what it does not

#speaker-note[Close on the limits: the gain is smallest near m_c, where it matters; even-
odd wins on the clock; mostly 2D. The way forward is a coarse grid (multigrid) for reach.
Then: the code. ~1 min.]

- *Shown:* lattice gauge theory as gauge-equivariant message passing; an exact sampler,
  validated by tests that catch it when broken; a learned preconditioner that cuts CG
  iterations #num("lp.L32.m-0.20.transport.gain")–#num("lp.L32.m+0.20.transport.gain")×
  at $L = 32$, in any gauge, in less wall time than plain CG, with the same accept/reject
  decisions in dynamical HMC; #num("su3.light.gain", digits: 0)× in 4D SU(3).
- *Not shown:* a gain that grows toward criticality; a wall-time win over even–odd CG.
- *Limits:* mostly 2D, 4D quenched only; the chiral electroweak transport with a Wilson term is not exactly
  gauge invariant; flows set aside (no accept/reject, unresolved volume scaling).

== Backup — the code, slide by slide

#speaker-note[Hand-off to the code discussion: open notebooks/code_tour.ipynb, which runs
each slide's claim on a laptop CPU in about a minute.]

#text(size: 0.82em)[
#table(columns: (1.5fr, 2fr, 1.6fr),
  [slide], [code], [checked by],
  [message passing = transport], [`src/lattice.py`, `src/dirac.py` `WilsonDiracOperator`],
    [`tests/test_dirac.py`],
  [exact sampler], [`src/hmc.py`, `benchmarks/sampler_checks.py`], [`tests/test_hmc.py`],
  [cost of the solve], [`src/dirac.py` `pcg`, `benchmarks/cg_cost.py`],
    [`tests/test_pcg.py`],
  [$M = K K^dagger$], [`src/preconditioner.py` `TransportConv`, `LearnedPreconditioner`],
    [`tests/test_preconditioner.py`],
  [results, ablation, volume], [`src/experiment.py` (the fixed protocol),
    `benchmarks/learned_preconditioner.py`], [`tests/test_experiment.py`],
  [dynamical HMC], [`src/schwinger.py`, `benchmarks/schwinger_dynamical.py`],
    [`tests/test_schwinger.py`],
  [even–odd baseline], [`src/evenodd.py`, `benchmarks/even_odd.py`], [`tests/test_evenodd.py`],
)
]
#align(center)[Every number on these slides is read from `results/numbers.json`
(`benchmarks/exam_pipeline.py`). Live tour: `notebooks/code_tour.ipynb`.]
