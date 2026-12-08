# 2026-12-08 — quantum link models, and what quantum computing could take from this repo

Status: open, literature only. **Nothing here was run.** Builds on
`research/2026-08-03-quantum-computing-scoping.md` (verdict: no speedup for
anything the repo does; the value is the regimes Euclidean HMC cannot enter, i.e.
real time, theta-term, finite density). That brief is not repeated here. This one
adds the quantum-link-model (QLM) line, the experiments since 2016, and the
ML-quantum connections that touch the gauge-equivariant layers and the learned
preconditioner (`src/preconditioner.py`). It is outlook material: none of it is in
scope for the AI4P exam (`plans/2026-12-03-ai4p-exam-plan.md`).

Every paper below was checked at least at its arXiv abstract page (metadata
pulled from the arXiv API on 2026-12-08). Numbers are quoted from abstracts.
Anything not checked is marked *unverified*.

## The question

How could quantum computing use the ideas and code of this repo? Start from
quantum link models, then cover Hamiltonian formulations and qubit encodings,
experiments to date, what transfers from the code, the ML-quantum connections
(gauge-invariant ansätze, equivariant QNNs, symmetry-based error mitigation,
classical shadows, gauge-equivariant neural quantum states), and a ranked list of
small projects a student with a laptop GPU and simulators can do.

## Summary

1. A quantum link model replaces Wilson's c-number parallel transporter `U_xy` with an operator on a finite Hilbert space (U(1): `U = S^+`, `E = S^3`). Gauss's law stays exact for any spin S. Wiese (2021) puts it as: "in contrast to Wilson's parallel transporters, quantum links are intrinsically quantum degrees of freedom."
2. The spin-1/2 U(1) QLM, with one qubit per link, is what the experiments actually realise: 71-site cold atoms, Rydberg chains, trapped ions, and IBM devices with up to 112 qubits. The current frontier is 2+1D string dynamics: Google Z2, a 2026 IBM U(1) QLM, a 2026 Quantinuum U(1) QLM with a plaquette term.
3. The repo's gauge convention `U'_e = G_dst U_e G_src^dag` is the classical shadow of the Hamiltonian Gauss law. The habit of testing invariance under random gauge transformations carries over unchanged to `[H, G_x] = 0` and to `G_x|psi> = 0` on circuits.
4. The edge layout and the plaquette indexing (`src/lattice.py`) are a qubit-register map and a plaquette-term list. The code that does not transfer is the dynamics, meaning HMC and the action-as-objective.
5. Gauss-law checks are also the cheapest error mitigation available: post-selection, symmetry verification, gauge protection and randomised gauge twirling are all established.
6. The closest ML counterpart of our layers on the quantum side is gauge-equivariant neural quantum states (Luo et al. 2021 onward; SU(2) in 2+1D and 3+1D in 2025). They are a classical solver that also serves as ground truth and as an error-mitigation prior for quantum runs.
7. The learned preconditioner has no direct quantum use; HHL-type solvers stay rejected, as in the August brief. Its *pattern* (train at small L, transfer to large L, exact by construction) is the one SC-ADAPT-VQE uses to put the Schwinger vacuum on 100+ qubits.
8. Euclidean HMC has one real job in quantum workflows: scale setting and coupling matching, via Euclidean data on anisotropic lattices (Carena et al.; Crippa et al. for 2+1D U(1)). The repo lacks anisotropy.
9. Best next steps: (i) an exact-diagonalization Gauss-law test kit for the 1+1D spin-1/2 U(1) QLM and Schwinger model; (ii) a gauge-invariant HVA on it, reusing the TFIM ansatz code; (iii) a gauge-equivariant NQS built from our transport layers, validated against (i).
10. None of this gives a quantum advantage on a laptop. MPS/ED beat hardware at these sizes; the deliverable is correctness tooling and a validated benchmark, not speed.

## Quantum link models

**Origin and definition.** Chandrasekharan & Wiese (1997) construct lattice gauge
theories "in which the elements of the link matrices are represented by
non-commuting operators acting in a Hilbert space", explicitly for U(1) and SU(2).
They call QLMs "related to ordinary lattice gauge theories in the same way as
quantum spin models are related to ordinary classical spin systems". With a fifth
Euclidean dimension, dimensional reduction recovers ordinary 4D field theory
("D-theory"). Brower, Chandrasekharan & Wiese (1999) do QCD this way, with
domain-wall quarks and a rishon (fermionic constituent) representation of the
links. Wiese's later reviews (2013 Annalen der Physik; 2014 "Towards quantum
simulating QCD"; 2021 Phil. Trans. "From quantum link models to D-theory") pitch
QLMs as a resource-efficient framework for analog and digital quantum simulation.

**The U(1) QLM in one paragraph** (standard construction from the papers above; my
summary, not a quote). Put a spin S on each link. Take `U_xy = S^+_xy` and
`E_xy = S^3_xy`. Then `[E, U] = U` holds as in Wilson's theory, but
`[U, U^dag] = 2E != 0`, so the link is quantum. The generator
`G_x = sum_i (E_{x,x+i} - E_{x-i,x}) - (charge at x)` commutes with the
Hamiltonian, so U(1) gauge invariance is exact at any S. The truncation breaks
nothing local; it changes only the dynamics. In 2+1D the pure-gauge Hamiltonian is
a plaquette (ring-exchange) term `-J sum_plaq (U_plaq + U_plaq^dag)`, optionally
with a Rokhsar-Kivelson term. In 1+1D with staggered fermions the hopping term is
`psi^dag_x U_xy psi_y + h.c.`, which is the same operator our message passing
applies with a c-number U.

**Physics results worth knowing.**
- The (2+1)D spin-1/2 U(1) QLM stays linearly confining. Its transition only
  mimics deconfined criticality; deconfinement sets in only at high temperature
  (Banerjee, Jiang, Widmer, Wiese 2013).
- The ground-state phase diagram of 2+1D quantum link electrodynamics with matter
  has been mapped with MPS (Hashizume, Halimeh, Hauke, Banerjee 2022).
- *Scars.* On two-leg ladders the U(1) QLM has exponentially many mid-spectrum
  zero modes. Some combinations survive as quantum many-body scars, shown on
  ladders up to 56 spins (Banerjee & Sen 2021). The Schwinger model also shows
  weak ergodicity breaking (Desaules et al. 2023). The Rydberg "PXP" slow
  dynamics of Bernien et al. (2017) maps exactly onto a U(1) LGT, where it is a
  string-inversion mechanism (Surace et al. 2020).
- *Atomic proposals.* Banerjee et al. (2012) proposed the U(1) QLM with staggered
  fermions in a Fermi-Bose mixture, for string breaking and quench dynamics, and
  (2013) U(N)/SU(N) QLMs with alkaline-earth atoms, motivated by chiral dynamics
  at finite density without a sign problem. Marcos, Rabl, Rico, Zoller (2013)
  proposed superconducting circuits for the 1D U(1) QLM.
- *Larger spins.* 2+1D QLM QED with spin-1 links (Cao et al. 2026, tensor
  networks) studies strings and glueballs beyond the lowest truncation, which the
  authors say limits conclusions about the field-theory limit.

## Hamiltonian formulations and encodings

**Kogut-Susskind vs. QLM.** Kogut & Susskind (1975) keep the full link Hilbert
space (L^2 of the group), which must be truncated for a computer. The QLM is a
truncation chosen to keep the algebra and Gauss's law exactly. Wiese's reviews
argue the continuum limit comes back through D-theory rather than through larger
spin. The truncation choice is where the physics error lives, as the August brief
already said. The options, each verified at the abstract level:

| scheme | group | idea | source |
|---|---|---|---|
| electric-basis cutoff `\|E\| <= Lambda` | U(1) | `ceil(log2(2 Lambda+1))` qubits/link; gate cost of Schwinger Trotter `O~(N^{3/2} T^{3/2} sqrt(x) Lambda)` | Shaw, Lougovski, Stryker, Wiebe 2020 |
| spin-S quantum link | U(1), SU(N) | 2S+1 states/link; S = 1/2 gives one qubit per link | Chandrasekharan-Wiese 1997; Mathis et al. 2020 (resource count, Wilson fermions + QLM, arbitrary dimension) |
| coupling-adaptive basis | U(1) | exponential convergence in states/site at all couplings; electric at strong coupling, magnetic-peaked at weak | Bauer & Grabowska 2021 (preprint at check) |
| eliminate redundant links + efficient truncation | U(1) 2D QED | fewer qubits, VQE protocols for trapped ions | Haase et al. 2021; Paulson et al. 2021 |
| qudits | U(1) 2D QED | one ion = one truncated link; truncation set by qudit dimension | Meth et al., Nat. Phys. 2025 |
| total-angular-momentum registers, loop-string-hadron | SU(2) | Gauss law solved analytically, smaller unphysical space | Klco, Stryker, Savage 2020; Raychowdhury & Stryker 2020; Davoudi, Raychowdhury, Shaw 2021 |
| local multiplet basis | SU(3) | trailhead for Yang-Mills | Ciavarella, Klco, Savage 2021 |
| large-N_c + Krylov truncation | SU(N_c) | 1/N_c Hamiltonian, local Krylov subspaces | Ciavarella & Bauer 2024; Ciavarella, Burbano, Bauer 2025 |
| discrete subgroup | SU(3) | S(1080), modified action needed to reach scaling window | Alexandru et al. 2019; Hackett et al. 2019 (Monte Carlo of digitized fields) |
| q-deformation | SU(2)_k | quantum-group regularisation preserving symmetry | Zache, González-Cuadra, Zoller 2023 |

**Gauge elimination in 1+1D.** With open boundaries Gauss's law fixes every link
from the charges, leaving a spin chain with long-range Coulomb interactions. The
first digital LGT experiment did exactly this on a few-qubit ion trap (Martinez et
al. 2016). It trades local gauge qubits for all-to-all gates, which suits ions and
hurts nearest-neighbour superconducting chips.

**Resource scale.** For 1+1D U(1) the Shaw et al. bound above is the rigorous
reference. Beyond that, the August brief's "1,000-10,000 logical qubits" for
lower-dimensional gauge theories and the SU(3) estimates still stand; nothing
found today changes them.

**Euclidean ↔ Hamiltonian bridge (new, important for us).** Carena, Lamm, Li, Liu
(2021) show that Trotterized time evolution is the analytic continuation of the
Euclidean transfer matrix on an **anisotropic** lattice, so Trotterization
renormalises both lattice spacings. They propose setting the Minkowski spacings
with *Euclidean* Monte Carlo data. Carena et al. (2022) give the perturbative
bare-to-renormalised relations at any anisotropy for U(N)/SU(N). Clemente, Crippa,
Jansen (2022) and Crippa et al. (2024) carry this out for 2+1D compact U(1):
Monte Carlo sets the lattice spacing; VQE reaches small bare coupling; the
plaquette expectation value is the matching observable. This is the one place
where an exact Euclidean sampler like ours is an input to a quantum workflow
rather than a competitor.

## Experiments to date (selected, by platform)

| platform | what | size quoted | source |
|---|---|---|---|
| trapped ions, digital | Schwinger pair creation, gauge field eliminated | few qubits | Martinez et al., Nature 2016 |
| trapped ions, analog-variational | lattice Schwinger VQE, self-verifying via energy variance | up to 20 qubits | Kokail et al., Nature 2019 |
| trapped ions, digital | Schwinger Trotter dynamics, symmetry protection | up to 6 qubits | Nguyen et al., PRX Quantum 2022 |
| trapped ions, analog | string breaking in 1+1D Z2 LGT | — | De et al., arXiv 2024 (preprint at check) |
| trapped-ion qudits | building block of 2D QED with matter, VQE | — | Meth et al., Nat. Phys. 2025 |
| trapped ions (Quantinuum H2) | U(1) QLM, 2+1D, tunable plaquette term; string breaking | 5x4 matter sites, 51 qubits, ≤1540 entangling gates | Joshi et al., arXiv:2604.07436 (2026) |
| cold atoms (Bose-Hubbard) | first quantified Gauss-law violation, U(1) QLM | 71 sites | Yang et al., Nature 2020 |
| cold atoms | thermalization of the U(1) QLM | — | Zhou et al., Science 2022 |
| cold atoms | tunable topological theta-angle, confinement | — | Zhang et al., arXiv 2023 (published venue unverified) |
| cold atoms | scarring in a Bose-Hubbard gauge simulator | — | Su et al., PRR 2023 |
| cold atomic mixtures | scalable U(1) building block | — | Mil et al., Science 2020 |
| cold atoms, Floquet | Z2 LGT | — | Schweizer et al., Nat. Phys. 2019 |
| Rydberg chain | slow dynamics = U(1) LGT string inversion | 51 atoms | Bernien et al. 2017; Surace et al. PRX 2020 |
| Rydberg, Kagome | string breaking in (2+1)D, U(1) from blockade | — | González-Cuadra et al., Nature 2025 |
| superconducting (IBM) | Schwinger dynamics, hybrid | — | Klco et al., PRA 2018 |
| superconducting (IBM) | SU(2) hadrons with gauge + matter | — | Atas et al., Nat. Commun. 2021 |
| superconducting (IBM) | Z2 and U(1) plaquette QLM real time, error mitigation via Mitiq | small | Huffman, García Vera, Banerjee, PRD 2022 |
| superconducting (IBM) | Schwinger vacuum via SC-ADAPT-VQE | 100 qubits | Farrell et al., PRX Quantum 2024 |
| superconducting (IBM) | hadron wavepackets, 13,858 two-qubit gates | 112 qubits | Farrell et al., PRD 2024 |
| superconducting (IBM) | Schwinger theta-term first-order transition, Wilson + staggered | — | Angelides et al., npj QI (DOI in refs) |
| superconducting (Google) | Z2 LGT in (2+1)D, charges and strings imaged | 2D grid | Cochran et al., Nature 2025 |
| superconducting (IBM heavy-hex) | Z2-Higgs, (2+1)D string modes | up to 144 qubits, 192 two-qubit layers | Cobos et al., arXiv 2025 |
| superconducting (IBM heavy-hex) | U(1) QLM (2+1)D string dynamics, dual height variables | up to 112 qubits | Gandon et al., arXiv:2606.19601 (2026) |
| superconducting (IBM) | Z2 string breaking VQE | 19 qubits | Alexandrou et al., arXiv 2025 |

Caveat from the theory side: Tian et al. (2025) argue that 2+1D string dynamics is
*genuinely* 2+1D only with a plaquette term. Without it, minimal-length strings
behave effectively 1+1D. Joshi et al. (2026) confirm this experimentally. When
reading 2D claims, check for the plaquette term.

**Gauge-invariance protection.**
- Gauss-law violation from imperfect engineering grows only perturbatively at
  short times, and an energy penalty can suppress it (Halimeh & Hauke 2020;
  review 2022).
- Single-body penalty terms are enough for U(1) (Halimeh et al. 2021).
- Symmetry protection, i.e. interleaving gauge transformations between Trotter
  steps, makes their errors interfere destructively (Tran et al. 2021). Nguyen et
  al. (2022) used it on hardware.
- Pseudorandom gauge transformations suppress coherent gauge drift in
  non-Abelian theories (Lamm, Lawrence, Yamauchi 2020, preprint at check).
- Oracles projectively flag unphysical states via local Gauss laws (Stryker 2019).
- Generic symmetry verification as low-cost mitigation (Bonet-Monroig et al.
  2018).

## What transfers from this repo

| repo piece | quantum role | how directly |
|---|---|---|
| `create_lattice` (`src/lattice.py:19`): edges in (direction, orientation) blocks, `partner_map` | qubit-register map: one register per *forward* link; the backward edge is the adjoint operator, not a second register | direct; dimension-generic (`dims = len(shape)`) |
| `find_rectangular_loops` / `get_plaquette_indices` (`src/lattice.py:55`, `:124`) | the term list of the magnetic/plaquette Hamiltonian `U_plaq + U_plaq^dag`, in the same path order as `WilsonAction.forward` (`src/actions.py:13`) | direct |
| `gauge_transform` (`src/preconditioner.py:130`), `gauge_transform_links` (`tests/helpers.py:17`) and the random-transform tests (`tests/test_actions.py:26`, `tests/test_preconditioner.py:69`) | the classical form of `V(alpha) = exp(i sum_x alpha_x G_x)`; the test pattern becomes "build `G_x` as sparse operators, assert `[H, G_x] = 0` and `G_x \|psi> = 0` for random `alpha`" | the *pattern* transfers; the operators are new code |
| `axial_gauge` (`src/preconditioner.py:113`) | maximal-tree gauge fixing, the same idea as eliminating links by Gauss's law in 1+1D OBC (Martinez et al.) and the redundant-link elimination of Haase et al. | conceptual |
| `TransportConv` / `Background` (`src/preconditioner.py:46`, `:9`) | parallel transport of matter features = the hopping term `psi^dag U psi` with c-number U; the building block of gauge-equivariant NQS | architecture transfers; the object (wavefunction over link configurations) is new |
| `WilsonDiracOperator` (`src/dirac.py:100`), 2D U(1) two-flavour setting | Wilson-fermion Hamiltonians are used on hardware (Angelides et al.; Mathis et al.); the Euclidean quenched spectrum at `m0` near criticality gives a classical cross-check on the critical mass | partial: Euclidean, 4-spin gammas (`src/dirac.py:8`); the Hamiltonian needs 2-component staggered or Wilson fermions |
| `HMC` / `StandardModelHMC` (`src/hmc.py:112`, `:197`), `benchmarks/hmc_plaquette_scan.py` (2D U(1) vs exact I1/I0) | exact Euclidean reference data for Carena-style scale setting; 3D U(1) runs would match the Crippa et al. 2+1D plaquette program | needs an anisotropic Wilson action (current `WilsonAction` has one `beta`) |
| `measure.py`: Wilson loops (`:136`), Polyakov loop (`:448`), string tension (`:237`), condensate (`:186`) | the same observables on the Hamiltonian side (string tension, condensate in the Schwinger model) | definitions transfer; estimators differ |
| CPU-only, identity-based test rule (`CLAUDE.md`) | ED on 8-14 qubits is CPU- and CI-sized | direct |

**Two honest caveats.** (1) The 2D Euclidean U(1) pure-gauge benchmark, our best
validated result, corresponds to 1+1D pure gauge on the Hamiltonian side. There is
no plaquette term there, and with PBC the gauge sector reduces to a global flux
(standard; my reading). As a quantum benchmark it is trivial; the non-trivial 1+1D
benchmark needs matter (Schwinger), and the pure-gauge one needs 2+1D. (2) The
August brief's coupling-matching caveat now has a literature answer (Carena et al.
2021, 2022), but it needs anisotropic HMC, which we do not have.

The Schwinger model's own exact or near-exact classical references, which a
quantum run should be validated against, are MPS spectra (Bañuls et al. 2013) and
the classical critical point of the theta = pi transition, `m/e ≈ 0.3335`. Thompson &
Siopsis (arXiv 2021) quote that value and get `m/e ≈ 0.32` on IBM hardware after error
mitigation.

## ML ↔ quantum connections

**Gauge-invariant ansätze are equivariant QNNs with a local group.**
- General theory of equivariant QNNs: Nguyen et al. 2024; Meyer et al. 2023;
  Larocca et al. 2022. Their selling point is better trainability and
  generalization through inductive bias, which is the same argument our CNN vs.
  transport-network ablation makes classically.
- LGT-specific results:
  - Gauge-invariant circuits for U(1) and Yang-Mills (Mathis, Mazzola, Tavernelli 2020).
  - Symmetry-adapted Schwinger VQE with fewer parameters (Funcke et al. 2022).
  - A Z2 LGT VQE reaches the gauge-invariant ground state without penalty terms
    and is barren-plateau free. Fixing the Gauss-law sector at initialization is
    part of why (Azad et al., arXiv 2025, now in PRD).
  - A spin-network SU(2) ansatz alleviates barren plateaus (Liegener et al. 2026).
- The TFIM project's result that a Hamiltonian Variational Ansatz beats a
  hardware-efficient ansatz (`~/projects/tfim/README.md`; `src/ansatz/vqe_hva.py`
  there) is the same lesson on a model with only a global symmetry.

**Size transfer is the shared trick.** Our preconditioner is trained at L = 8 and
used at L = 32. SC-ADAPT-VQE (Farrell et al. 2024) determines circuits "using
classical computers" on small lattices and scales them to 100+ qubits, which works
because correlations decay in a gapped vacuum. Gauge and translation equivariance
is what makes parameters meaningful across sizes in both cases.

**Gauge-equivariant neural quantum states.**
- Z_d LGTs, exact local constraints, Z2 confinement transition (Luo, Carleo,
  Clark, Stokes, PRL 2021).
- Autoregressive Transformer/RNN states that zero every Gauss-law-violating
  amplitude, applied to the U(1) QLM in 1+1D for ground states and real-time
  dynamics (Luo et al., PRR 2023).
- Continuous U(1) in 2+1D Hamiltonian form (Luo, Yuan, Stokes, Clark 2022,
  preprint at check).
- Z_N in 2+1D (Apte et al., PRB 2024).
- SU(2) in 2+1D and 3+1D with SU(2)-equivariant networks, without group
  discretization (Spriggs, Greplova, Carrasquilla, Nys 2025, preprint at check).
- Rayat, Li, Chern (2026; our brief of 2026-08-02) apply gauge-equivariant GNNs
  to semiclassical QLM dynamics.

These are the classical solvers a quantum run is compared against. They are also
where our layer algebra (parallel-transported features, loop products) would plug in.

**Neural networks as error-mitigation priors.** Neural error mitigation trains an
NQS on noisy VQE output and improves energies and observables, including for the
lattice Schwinger model, at no extra quantum cost (Bennewitz et al., Nat. Mach.
Intell. 2022). A gauge-invariant NQS as that prior would enforce Gauss's law in
the post-processing. That combination was not found in the search; treat it as an
idea, not prior art.

**Measurement.**
- Symmetry-conscious randomized measurements, including symmetry-based error
  mitigation (Bringewatt, Kunjummen, Mueller, Quantum 2024).
- Gauge-invariant classical shadows with exponential sample-complexity gains
  for Z2, at higher circuit depth (Bringewatt, Froland, Elben, Mueller, Quantum
  2026).
- The TFIM project already has a classical-shadow implementation
  (`~/projects/tfim/src/physics/classical_shadow.py`).

**Flows and the preconditioner.**
- Flows target Euclidean weights (Kanwar et al. 2020; fermionic Schwinger, Albergo
  et al. 2021). They cannot reach the theta-term or real-time regimes that
  motivate quantum simulation. As "classical surrogates" for quantum workflows
  they add nothing found in the literature.
- The learned preconditioner's quantum relevance is indirect only. It cheapens
  the classical Euclidean half of a hybrid workflow once that half has dynamical
  fermions (scale setting, matching). Its known weakness, low modes near the
  critical mass, is the same regime where Hamiltonian state preparation gaps close.
- No paper was found using learned or neural preconditioners inside quantum
  linear-system or VQE pipelines for LGT. Absence from a search is not proof; mark
  as unverified.

## Ranked project ideas

Ranked by value per effort for this author. Sizes are ED on CPU (state vector of
dimension 2^n, n ≤ ~16; my estimate, not measured). None of them touches the exam
scope or the QC course project's approved plan. They are post-exam options, or an
appendix only if that plan's owner agrees.

1. **Gauss-law test kit + ED benchmark for the 1+1D spin-1/2 U(1) QLM / Schwinger
   model.** *Shows:*
   - the repo's invariance-testing discipline in Hamiltonian form, i.e. `[H, G_x] = 0`
     and `G_x|psi> = 0` under random `alpha`;
   - reproduction of string breaking after a quench (Banerjee et al. 2012) and
     the theta = pi transition point against `m/e ≈ 0.3335`.

   *Reuses:*
   - the `create_lattice` register map and `partner_map`;
   - the test style of `tests/test_actions.py`;
   - the TFIM project's ED, entanglement and Jordan-Wigner code (read-only, copy
     patterns).

   *Needs:* sparse ED with scipy, about 300 lines, CPU-only tests. *Effort:* 2-3
   days. *Value:* the ground truth every later item needs.
2. **Gauge-invariant HVA vs. hardware-efficient ansatz on that model, with Gauss-law
   post-selection under a noise model, and small-to-large parameter transfer.**
   *Shows:*
   - whether the TFIM HVA lesson survives a local symmetry;
   - how much post-selection on `G_x` recovers under depolarizing noise;
   - whether parameters trained at N = 6-8 transfer to N = 12-14 (the
     SC-ADAPT-VQE idea, and our preconditioner's L = 8 → 32 story).

   *Reuses:* item 1 as ground truth; `~/projects/tfim/src/ansatz/{vqe_hva.py,
   trainability.py}`. *Needs:* PennyLane or Qiskit Aer (as available, no installs
   decided here). *Effort:* about 1 week. *Value:* high; it is the direct quantum
   counterpart of the repo's thesis.
3. **Gauge-equivariant neural quantum state for the same model, built from
   transport layers.** *Shows:*
   - that our layer algebra (features transported along links, loop products)
     produces a valid Gauss-law-respecting variational wavefunction;
   - a comparison of equivariant and plain NQS energies against item 1. This
     mirrors the `test_plain_cnn_is_not_gauge_equivariant` ablation.

   Optional: use it as the prior for neural error mitigation of item 2's noisy
   output.

   *Reuses:* the `TransportConv` design (`src/preconditioner.py:46`) conceptually.
   The NQS itself (amplitudes over link spins and occupations, VMC sampling) is
   new code. *Needs:* VMC loop, laptop GPU after `nvidia-smi`. *Effort:* 1-2
   weeks. *Value:* high and the most original, but the riskiest.
4. **Euclidean-Hamiltonian bridge for 2+1D U(1).** Add an anisotropic Wilson
   action, run 3D U(1) HMC, and match the plaquette against a few-plaquette
   truncated Hamiltonian, following the Carena et al. and Crippa et al. program.
   *Shows:* our exact sampler as an input to a quantum workflow. *Reuses:* HMC,
   the plaquette benchmark, `create_lattice` with `dims = 3`. *Needs:* an
   anisotropy parameter in `WilsonAction` (touches an action the gauge tests pin),
   and careful matching. *Effort:* 2-3 weeks. *Value:* scientifically the most
   meaningful link, but expensive.
5. **Gauge-invariant classical shadows on item 1/2 states.** Extend the TFIM shadow
   code with Gauss-law-aware estimators (Bringewatt et al.). *Effort:* about 1 week.
   *Value:* medium.
6. **One free-cloud hardware run** of a 4-8 qubit Schwinger/QLM quench with
   post-selection. Current free-tier access and quotas on IBM, IonQ and others
   are *unverified*. *Value:* demonstration only, as the August brief already
   warned; do it last, if at all.

Not recommended: quantum linear solvers for the Dirac CG (rejected in August, still
rejected); flows as quantum surrogates; anything SU(3).

## Open questions

- Is there a clean equivariant-QNN statement for *local* gauge groups, i.e. a
  dynamical-Lie-algebra bound that explains why Azad et al.'s Z2 VQE is
  barren-plateau free? They note that a small DLA may imply classical simulability.
- Does Gauss-law post-selection bias observables when noise is
  gauge-*preserving*? Post-selection only removes the gauge-violating part.
- Can a gauge-invariant NQS prior in neural error mitigation beat plain
  post-selection at fixed shots? Not found in the literature.
- What anisotropy and Trotter step would make a 3D U(1) HMC run from this repo
  usable for scale setting of a 2+1D quantum run? See Carena et al. 2022 for the
  perturbative relations, which were not read beyond the abstract.
- Spin-1/2 QLM vs. Kogut-Susskind truncation at equal qubit count: which is closer
  to the continuum U(1) at the couplings a laptop ED reaches? Cao et al. (2026)
  suggest spin-1/2 is too restrictive for string physics in 2+1D.

## References

All checked at the arXiv abstract page (via arXiv API, 2026-12-08) unless noted.
"Preprint at check" means no journal reference was listed on arXiv at the time.

Quantum link models and reviews
- Kogut, Susskind, "Hamiltonian formulation of Wilson's lattice gauge theories", PRD 11, 395 (1975), doi:10.1103/PhysRevD.11.395 (bibliographic record checked; no arXiv).
- Chandrasekharan, Wiese, "Quantum link models: A discrete approach to gauge theories", Nucl. Phys. B 492, 455 (1997), arXiv:hep-lat/9609042.
- Brower, Chandrasekharan, Wiese, "QCD as a quantum link model", PRD 60, 094502 (1999), arXiv:hep-th/9704106.
- Wiese, "Ultracold quantum gases and lattice systems: quantum simulation of lattice gauge theories", Ann. Phys. (Berlin) 525, 777 (2013), doi:10.1002/andp.201300104, arXiv:1305.1602.
- Wiese, "Towards quantum simulating QCD", Nucl. Phys. A 931 (2014), doi:10.1016/j.nuclphysa.2014.09.102, arXiv:1409.7414.
- Wiese, "From quantum link models to D-theory", Phil. Trans. R. Soc. A, doi:10.1098/rsta.2021.0068, arXiv:2107.09335.
- Banerjee, Dalmonte, Müller, Rico, Stebler, Wiese, Zoller, "Atomic quantum simulation of dynamical gauge fields coupled to fermionic matter", PRL 109, 175302 (2012), arXiv:1205.6366.
- Banerjee, Bögli, Dalmonte, Rico, Stebler, Wiese, Zoller, "Atomic quantum simulation of U(N) and SU(N) non-Abelian lattice gauge theories", PRL 110, 125303 (2013), arXiv:1211.2242.
- Banerjee, Jiang, Widmer, Wiese, "The (2+1)-d U(1) quantum link model masquerading as deconfined criticality", J. Stat. Mech. (2013) P12010, arXiv:1303.6858.
- Hashizume, Halimeh, Hauke, Banerjee, "Ground-state phase diagram of quantum link electrodynamics in (2+1)-d", SciPost Phys. 13, 017 (2022), arXiv:2112.00756.
- Banerjee, Sen, "Quantum scars from zero modes in an Abelian lattice gauge theory on ladders", PRL 126, 220601 (2021), arXiv:2012.08540.
- Desaules et al., "Weak ergodicity breaking in the Schwinger model", PRB 107, L201105 (2023), arXiv:2203.08830.
- Cao, Joshi, Tian, Srivatsa, Halimeh, "String breaking and glueball dynamics in 2+1D quantum link electrodynamics", arXiv:2601.16166 (2026), preprint at check.
- Tian et al., "Role of plaquette term in genuine 2+1D string dynamics on quantum simulators", arXiv:2508.05736 (2025), preprint at check.
- Marcos, Rabl, Rico, Zoller, "Superconducting circuits for quantum simulation of dynamical gauge fields", PRL 111, 110504 (2013), arXiv:1306.1674.
- Zohar, Cirac, Reznik, "Quantum simulations of lattice gauge theories using ultracold atoms in optical lattices", Rep. Prog. Phys. 79, 014401 (2016), arXiv:1503.02312.
- Bañuls et al., "Simulating lattice gauge theories within quantum technologies", EPJD (2020), doi:10.1140/epjd/e2020-100571-8, arXiv:1911.00003.
- Aidelsburger et al., "Cold atoms meet lattice gauge theory", Phil. Trans. R. Soc. A 380, 20210064 (2021), arXiv:2106.03063.
- Zohar, "Quantum simulation of lattice gauge theories in more than one space dimension", Phil. Trans. R. Soc. A, doi:10.1098/rsta.2021.0069, arXiv:2106.04609.
- Halimeh, Hauke, "Stabilizing gauge theories in quantum simulators: a brief review", arXiv:2204.13709 (2022).
- Bauer et al., "Quantum simulation for high-energy physics", PRX Quantum 4, 027001 (2023), arXiv:2204.03381.
- Funcke, Hartung, Jansen, Kühn, "Review on quantum computing for lattice field theory", PoS LATTICE2022, 228 (2023), arXiv:2302.00467.
- Di Meglio et al., "Quantum computing for high-energy physics: state of the art and challenges", PRX Quantum 5, 037001 (2024), arXiv:2307.03236.
- Halimeh, Aidelsburger, Grusdt, Hauke, Yang, "Cold-atom quantum simulators of gauge theories", arXiv:2310.12201 (2023); published venue unverified.
- Halimeh, Mueller, Knolle, Papić, Davoudi, "Quantum simulation of out-of-equilibrium dynamics in gauge theories", arXiv:2509.03586 (2025).
- Davoudi, "Quantum simulation of gauge theories for particle and nuclear physics", arXiv:2605.20417 (2026).
- Barata, "Quantum computing for high energy nuclear physics", arXiv:2611.05491 (2026).

Formulations, truncations, resources
- Byrnes, Yamamoto, "Simulating lattice gauge theories on a quantum computer", PRA 73, 022328 (2006), arXiv:quant-ph/0510027.
- Shaw, Lougovski, Stryker, Wiebe, "Quantum algorithms for simulating the lattice Schwinger model", Quantum 4, 306 (2020), arXiv:2002.11146.
- Mathis, Mazzola, Tavernelli, "Toward scalable simulations of lattice gauge theories on quantum computers", PRD 102, 094501 (2020), arXiv:2005.10271.
- Bauer, Grabowska, "Efficient representation for simulating U(1) gauge theories on digital quantum computers at all values of the coupling", arXiv:2111.08015 (2021), preprint at check.
- Haase et al., "A resource efficient approach for quantum and classical simulations of gauge theories in particle physics", Quantum 5, 393 (2021), arXiv:2006.14160.
- Paulson et al., "Towards simulating 2D effects in lattice gauge theories on a quantum computer", PRX Quantum 2, 030334 (2021), arXiv:2008.09252.
- Klco, Stryker, Savage, "SU(2) non-Abelian gauge field theory in one dimension on digital quantum computers", PRD 101, 074512 (2020), arXiv:1908.06935.
- Raychowdhury, Stryker, "Loop, string, and hadron dynamics in SU(2) Hamiltonian lattice gauge theories", PRD 101, 114502 (2020), arXiv:1912.06133.
- Davoudi, Raychowdhury, Shaw, "Search for efficient formulations for Hamiltonian simulation of non-Abelian lattice gauge theories", PRD 104, 074505 (2021), arXiv:2009.11802.
- Ciavarella, Klco, Savage, "A trailhead for quantum simulation of SU(3) Yang-Mills lattice gauge theory in the local multiplet basis", PRD 103, 094501 (2021), arXiv:2101.10227.
- Ciavarella, Bauer, "Quantum simulation of SU(3) lattice Yang-Mills theory at leading order in large N", PRL 133, 111901 (2024), arXiv:2402.10265.
- Ciavarella, Burbano, Bauer, "Efficient truncations of SU(N_c) lattice gauge theory for quantum simulation", arXiv:2503.11888 (2025).
- Alexandru et al., "Gluon field digitization for quantum computers", PRD 100, 114501 (2019), arXiv:1906.11213.
- Hackett et al., "Digitizing gauge fields: lattice Monte Carlo results for future quantum computers", PRA 99, 062341 (2019), arXiv:1811.03629.
- Zache, González-Cuadra, Zoller, "Quantum and classical spin network algorithms for q-deformed Kogut-Susskind gauge theories", PRL 131, 171902 (2023), arXiv:2304.02527.
- Carena, Lamm, Li, Liu, "Lattice renormalization of quantum simulations", PRD 104, 094519 (2021), arXiv:2107.01166.
- Carena, Gustafson, Lamm, Li, Liu, "Gauge theory couplings on anisotropic lattices", PRD 106, 114504 (2022), arXiv:2208.10417.
- Clemente, Crippa, Jansen, "Strategies for the determination of the running coupling of (2+1)-dimensional QED with quantum computing", PRD 106, 114511 (2022), arXiv:2206.12454.
- Crippa et al., "Towards determining the (2+1)-dimensional QED running coupling with Monte Carlo and quantum computing methods", arXiv:2404.17545 (2024); Commun. Phys. publication per search result, unverified.
- Bañuls, Cichy, Jansen, Cirac, "The mass spectrum of the Schwinger model with matrix product states", JHEP 11 (2013) 158, arXiv:1305.3765.

Experiments
- Martinez et al., "Real-time dynamics of lattice gauge theories with a few-qubit quantum computer", Nature 534, 516 (2016), arXiv:1605.04570.
- Bernien et al., "Probing many-body dynamics on a 51-atom quantum simulator", Nature 551, 579 (2017), arXiv:1707.04344.
- Surace et al., "Lattice gauge theories and string dynamics in Rydberg atom quantum simulators", PRX 10, 021041 (2020), arXiv:1902.09551.
- Celi et al., "Emerging two-dimensional gauge theories in Rydberg configurable arrays", PRX 10, 021057 (2020), arXiv:1907.03311.
- Klco et al., "Quantum-classical computation of Schwinger model dynamics using quantum computers", PRA 98, 032331 (2018), arXiv:1803.03326.
- Kokail et al., "Self-verifying variational quantum simulation of the lattice Schwinger model", Nature 569, 355 (2019), arXiv:1810.03421.
- Schweizer et al., "Floquet approach to Z2 lattice gauge theories with ultracold atoms in optical lattices", Nat. Phys. 15, 1168 (2019), arXiv:1901.07103.
- Mil et al., "Realizing a scalable building block of a U(1) gauge theory with cold atomic mixtures", Science, doi:10.1126/science.aaz5312, arXiv:1909.07641.
- Yang et al., "Observation of gauge invariance in a 71-site Bose-Hubbard quantum simulator", Nature (2020), doi:10.1038/s41586-020-2910-8, arXiv:2003.08945.
- Atas et al., "SU(2) hadrons on a quantum computer", Nat. Commun. 12, 6499 (2021), arXiv:2102.08920.
- Zhou et al., "Thermalization dynamics of a gauge theory on a quantum simulator", Science 377, 311 (2022), arXiv:2107.13563.
- Nguyen et al., "Digital quantum simulation of the Schwinger model and symmetry protection with trapped ions", PRX Quantum 3, 020324 (2022), arXiv:2112.14262.
- Huffman, García Vera, Banerjee, "Towards the real-time evolution of gauge-invariant Z2 and U(1) quantum link models on NISQ hardware with error-mitigation", PRD 106, 094502 (2022), arXiv:2109.15065.
- Thompson, Siopsis, "Quantum computation of phase transition in the massive Schwinger model", Quantum Sci. Technol., doi:10.1088/2058-9565/ac5f5a, arXiv:2110.13046.
- Su et al., "Observation of many-body scarring in a Bose-Hubbard quantum simulator", PRR 5, 023010 (2023), arXiv:2201.00821.
- Zhang et al., "Observation of microscopic confinement dynamics by a tunable topological theta-angle", arXiv:2306.11794 (2023); published venue unverified.
- Meth et al., "Simulating 2D lattice gauge theories on a qudit quantum computer", Nat. Phys. 21, 570 (2025), arXiv:2310.12110.
- Farrell, Illa, Ciavarella, Savage, "Scalable circuits for preparing ground states on digital quantum computers: the Schwinger model vacuum on 100 qubits", PRX Quantum 5, 020315 (2024), arXiv:2308.04481.
- Farrell, Illa, Ciavarella, Savage, "Quantum simulations of hadron dynamics in the Schwinger model using 112 qubits", PRD 109, 114510 (2024), arXiv:2401.08044.
- Angelides et al., "First-order phase transition of the Schwinger model with a quantum computer", npj Quantum Inf., doi:10.1038/s41534-024-00950-6, arXiv:2312.12831.
- Cochran et al., "Visualizing dynamics of charges and strings in (2+1)D lattice gauge theories", Nature 642, 315 (2025), arXiv:2409.17142.
- De et al., "Observation of string-breaking dynamics in a quantum simulator", arXiv:2410.13815 (2024), preprint at check.
- González-Cuadra et al., "Observation of string breaking on a (2+1)D Rydberg quantum simulator", Nature 642, 321 (2025), arXiv:2410.16558.
- Mildenberger, Mruczkiewicz, Halimeh, Jiang, Hauke, "Probing confinement in a Z2 lattice gauge theory on a quantum computer", Nat. Phys. 21, 312 (2025), arXiv:2203.08905.
- Alexandrou, Athenodorou, Blekos, Polykratis, Kühn, "Realizing string breaking dynamics in a Z2 lattice gauge theory on quantum hardware", arXiv:2504.13760 (2025).
- Cobos et al., "Real-time dynamics in a (2+1)-D gauge theory: the stringy nature on a superconducting quantum simulator", arXiv:2507.08088 (2025).
- Osborne, McCulloch, Yang, Hauke, Halimeh, "Large-scale 2+1D U(1) gauge theory with dynamical matter in a cold-atom quantum simulator", Commun. Phys. 8, 273 (2025), arXiv:2211.01380 (a proposal, not an experiment).
- Joshi et al., "Observation of genuine 2+1D string dynamics in a U(1) lattice gauge theory with a tunable plaquette term on a trapped-ion quantum computer", arXiv:2604.07436 (2026).
- Gandon et al., "String dynamics of a (2+1)D U(1) quantum link model on a digital quantum computer", arXiv:2606.19601 (2026).

Gauge protection and error mitigation
- Stryker, "Oracles for Gauss's law on digital quantum computers", PRA 99, 042301 (2019), arXiv:1812.01617.
- Bonet-Monroig, Sagastizabal, Singh, O'Brien, "Low-cost error mitigation by symmetry verification", PRA 98, 062339 (2018), arXiv:1807.10050.
- Halimeh, Hauke, "Reliability of lattice gauge theories", PRL 125, 030503 (2020), arXiv:2001.00024.
- Halimeh, Lang, Mildenberger, Jiang, Hauke, "Gauge-symmetry protection using single-body terms", PRX Quantum 2, 040311 (2021), arXiv:2007.00668.
- Tran, Su, Carney, Taylor, "Faster digital quantum simulation by symmetry protection", PRX Quantum 2, 010323 (2021), arXiv:2006.16248.
- Lamm, Lawrence, Yamauchi, "Suppressing coherent gauge drift in quantum simulations", arXiv:2005.12688 (2020), preprint at check.
- Huang, Kueng, Preskill, "Predicting many properties of a quantum system from very few measurements", Nat. Phys. 16, 1050 (2020), arXiv:2002.08953.
- Bringewatt, Kunjummen, Mueller, "Randomized measurement protocols for lattice gauge theories", Quantum 8, 1300 (2024), arXiv:2303.15519.
- Bringewatt, Froland, Elben, Mueller, "Classical shadows for sample-efficient measurements of gauge-invariant observables", Quantum 10, 2127 (2026), arXiv:2511.02904.

Variational, equivariant QML, neural states
- Funcke et al., "Exploring the phase structure of the multi-flavor Schwinger model with quantum computing", arXiv:2211.13020 (2022).
- Guo, Angelides, Jansen, Kühn, "Concurrent VQE for simulating excited states of the Schwinger model", arXiv:2407.15629 (2024).
- Xie et al., "Variational thermal quantum simulation of the lattice Schwinger model", PRD 106, 054509 (2022), arXiv:2205.12767.
- Azad, Inajetovic, Kühn, Pappa, "Barren-plateau free variational quantum simulation of Z2 lattice gauge theories", PRD, doi:10.1103/rvrq-1scy, arXiv:2507.19203.
- Liegener et al., "Enhancing variational quantum eigensolvers for SU(2) lattice gauge theory via systematic state preparation", arXiv:2603.03799 (2026).
- Larocca et al., "Group-invariant quantum machine learning", PRX Quantum 3, 030341 (2022), arXiv:2205.02261.
- Meyer et al., "Exploiting symmetry in variational quantum machine learning", PRX Quantum 4, 010328 (2023), arXiv:2205.06217.
- Nguyen et al., "Theory for equivariant quantum neural networks", PRX Quantum 5, 020328 (2024), arXiv:2210.08566.
- Luo, Carleo, Clark, Stokes, "Gauge equivariant neural networks for quantum lattice gauge theories", PRL 127, 276402 (2021), arXiv:2012.05232.
- Luo et al., "Gauge-invariant and anyonic-symmetric autoregressive neural network for quantum lattice models", PRR 5, 013216 (2023), arXiv:2101.07243.
- Luo, Yuan, Stokes, Clark, "Gauge equivariant neural networks for 2+1D U(1) gauge theory simulations in Hamiltonian formulation", arXiv:2211.03198 (2022), preprint at check.
- Apte, Ashmore, Cordova, Huang, "Deep learning lattice gauge theories", PRB 110, 165133 (2024), arXiv:2405.14830.
- Spriggs, Greplova, Carrasquilla, Nys, "Accurate ground states of SU(2) lattice gauge theory in 2+1D and 3+1D", arXiv:2509.12323 (2025); PRL publication per search result, unverified.
- Bennewitz, Hopfmueller, Kulchytskyy, Carrasquilla, Ronagh, "Neural error mitigation of near-term quantum simulations", Nat. Mach. Intell. 4, 618 (2022), arXiv:2105.08086.

Classical ML for LGT (context for this repo)
- Kanwar et al., "Equivariant flow-based sampling for lattice gauge theory", PRL 125, 121601 (2020), arXiv:2003.06413.
- Albergo et al., "Flow-based sampling for fermionic lattice field theories", PRD 104, 114507 (2021), arXiv:2106.05934.
- Favoni, Ipp, Müller, Schuh, "Lattice gauge equivariant convolutional neural networks", PRL 128, 032003 (2022), arXiv:2012.12901.
- Calì, Hackett, Lin, Shanahan, Xiao, "Neural-network preconditioners for solving the Dirac equation in lattice gauge theory", PRD 107, 034508 (2023), arXiv:2208.02728.
- Lehner, Wettig, "Gauge-equivariant neural networks as preconditioners in lattice QCD", arXiv:2302.05419 (2023).
- Rayat, Li, Chern, "Gauge-equivariant graph neural networks for lattice gauge theories", arXiv:2604.20797 (2026).
