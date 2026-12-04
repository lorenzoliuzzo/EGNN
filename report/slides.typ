// The 10-slide talk (~10 min). Theme: ~/projects/tfim/presentation/presentation_conf.typ.
// Build from the repository root: typst compile --root . report/slides.typ
#import "slides_conf.typ": *
#import "common.typ": num, claim
#import "diagrams.typ": lattice-diagram, hmc-flow-diagram, stencil-diagram

#show: bamboo-theme.with(
  title: [Gauge-Equivariant Message Passing for Lattice Gauge Theory],
  author: [Lorenzo Liuzzo],
  date: [AI Models for Physics · 12 January 2027],
)

#let pending(when) = align(center + horizon, text(fill: muted, size: 0.9em)[
  _Measured on #when — this slide is a placeholder._])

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
)
#v(0.4em)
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
    - parallel-transport convolutions, paths of length $<= 2$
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
#pending[21 Dec]

== Equivariance is what makes it generalize
#pending[21 Dec]

== Trained at L = 8, it transfers to larger lattices
#pending[22 Dec]

== Exactness is untouched
#pending[22 Dec]

== What it shows, and what it does not

- *Shown so far:* lattice gauge theory as gauge-equivariant message passing; an exact,
  validated sampler; the Dirac solve as the cost to attack.
- *To be shown:* rows 5–8.
- *Limits:* 2D only; the chiral electroweak transport with a Wilson term is not exactly
  gauge invariant; flows set aside (no accept/reject, unresolved volume scaling).
