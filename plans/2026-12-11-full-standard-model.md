# Toward the lattice Standard Model: SU(3)×SU(2)×U(1) with the Higgs

Status: approved 2026-12-11 (author); A–D being implemented on branch `sm/stages`, kept
off `exam/ai4p` so the exam material stays frozen.

## Why, and what is already there

The goal is the Standard Model on the lattice: SU(3)×SU(2)×U(1) gauge fields, the Higgs
doublet, quarks and leptons, sampled exactly. The exact sampler the exam work runs on,
`StandardModelHMC` (`src/hmc.py`), already has the three gauge groups with their Wilson
actions, the Higgs doublet gauged by SU(2)×U(1), and quark pseudofermions on the SU(3)
links with a mass m0 + y|φ|; `tests/test_hmc.py` runs all of it together on 4×4. The July
code in `src/sm/` went further with the wrong tools (a biased Langevin sampler, a chiral
electroweak transport that a Wilson term breaks, flows without reweighting): its
species-and-charges layout is reused below, its samplers are not.

Three things stand between that and the Standard Model:

1. engineering: fermions that carry all three charges, the doublet Yukawa coupling, 4D at
   volumes that matter (the learned preconditioner's purpose);
2. chirality: the Standard Model is chiral, and no exact, gauge-invariant lattice
   formulation of a non-abelian chiral gauge theory is known (Nielsen–Ninomiya; Lüscher's
   construction covers the abelian case); the fermion determinant would also be complex;
3. scales: the quark, W, Higgs and QCD scales cannot all be resolved on one lattice.

So the plan takes the sectors one at a time, every stage exact (HMC with accept/reject)
and checked against something that could fail. Stage E, the chiral theory, is research
and is stated as such, not attempted.

## Stages

### A — the bosonic electroweak sector in 4D

SU(2)×U(1) gauge fields with the Higgs doublet, HMC, on 4D lattices.

- Higgs observables: ⟨φ†φ⟩, the gauge-invariant link ⟨Re φ†(x) U_μ(x) φ(x+μ)⟩, their
  susceptibilities and the Binder cumulant of φ†φ; a scan across the Higgs-phase/
  confinement-phase crossover (`benchmarks/electroweak_transition.py`), replacing the July
  cooling benchmark `higgs_phase_transition.py`, which minimised the action instead of
  sampling it.
- Validation: gauge invariance under random SU(2)×U(1) transformations; the free Higgs
  field (frozen unit links, no quartic term), whose ⟨φ†φ⟩ is a known lattice sum; Creutz's
  ⟨e^{−ΔH}⟩ = 1 and reversibility in 4D.

### B — QCD in 4D with dynamical quarks

Two degenerate Wilson flavours, det D†D, SU(3) in 4D, and the learned preconditioner of
the 4D pilot inside the solves.

- One general dynamical-fermion HMC (`src/dynamical.py`) for any gauge group and
  dimension; the 2D Schwinger model becomes its 2D U(1) case (its taste projector stays
  there: in 2D the 4-spinor is two flavours, in 4D it is one).
- Validation: dense det D†D on a 2^4 lattice, so a quenched ensemble reweighted by it
  predicts the dynamical plaquette; twin chains with and without M take the same
  decisions; force against finite differences.

### C — quarks and leptons with all three charges, vector-like

Every species of one generation as a Dirac fermion transported by
U_3 ⊗ U_2 ⊗ U_1^q on each link: Q (3, 2, q = 1), u (3, 1, 4), d (3, 1, −2), L (1, 2, −3),
e (1, 1, −6), with q = 6Y so that every U(1) charge is an integer, the condition for exact
gauge invariance on compact U(1).

- Vector-like: both chiralities carry the same charges. This is gauge invariant exactly
  and has the Standard Model's charge spectrum, but it is not the chiral Standard Model
  (that is stage E).
- Pseudofermions per species on det D†D, so each species comes as a degenerate pair;
  a single flavour would need rational HMC (not in scope).
- Validation: invariance of every species' operator under random SU(3)×SU(2)×U(1)
  transformations; γ5-hermiticity; dense-determinant reweighting on 2^4; HMC exactness.

### D — the Higgs–Yukawa sector with exact chiral symmetry

The SU(2) Higgs–Yukawa model with overlap fermions (Lüscher; Gerhold and Jansen), the
established route to the Yukawa sector: a top–bottom doublet coupled to the Higgs field by
M = D_ov + P_+ φ† Y P̂_+ + P_− Y φ P̂_−, with γ̂5 = γ5(1 − D_ov/ρ), on small 4D lattices
without gauge fields (the global SU(2)_L × SU(2)_R of the Standard Model's Higgs sector).

- The overlap operator by an exact dense sign function on the free Wilson kernel, fine on
  the small lattices of this stage.
- Validation: the Ginsparg–Wilson relation; the free overlap spectrum on its circle;
  invariance of the action under SU(2)_L × SU(2)_R with Lüscher's chiral rotation;
  tree-level fermion masses m_t = y_t v; HMC exactness.

### E — the chiral theory (research, not scheduled)

Gauging SU(2)_L in stage D's construction is the open problem of chiral lattice gauge
theory. Out of scope; recorded so that no stage claims more than it does.

## Order and decisions

- A, B, C, D in order; each stage lands with its tests and one benchmark, then commits.
- All on the CPU and on small lattices; numbers enter plans only from runs.
- Not in scope: rational HMC (single flavours), the chiral gauging of E, physical scales.
