# EGNN — gauge-equivariant message passing for lattice gauge theory

Lattice gauge theory puts matter fields on the sites of a grid and the gauge field on its
links, as group elements that carry a field from one site to the next. A graph neural
network puts features on nodes and passes messages along edges. When each message is
carried by the link it travels along, the two are the same thing: every operator of the
theory (Wilson action, Wilson–Dirac operator) is a gauge-equivariant message-passing
layer, and so is any network built from the same transports.

The project asks one question: **can a gauge-equivariant network make an exact lattice
simulation cheaper without changing what it samples?** The answer it builds:

1. an exact Hybrid Monte Carlo sampler on the lattice graph, validated against exact
   results in 2D U(1) and SU(3), strong coupling in 3D SU(2) and the literature in 4D
   SU(3), with negative controls that show
   the tests catch a broken sampler;
2. the cost of a simulation with quarks is the Dirac solve, which slows down toward the
   critical quark mass;
3. a learned preconditioner `M = K K^dag`, with `K` a stack of parallel-transport
   convolutions, cuts the conjugate-gradient iterations 5–12× on lattices up to 64×64 it
   was never trained on, in any gauge, and cannot bias the sampler: any Hermitian
   positive-definite `M` gives the same solution. On the clock it beats plain CG but not
   yet even–odd CG, the classical baseline, and its gain is smallest near the critical
   mass;
4. inside dynamical two-flavour HMC (the Schwinger model) it leaves the accept/reject
   decisions unchanged and cuts the solver's iterations seven- to tenfold.

For the examiners: the two-page summary `report/exam-summary.pdf`, the talk
`report/slides.pdf`, and the code tour `notebooks/code_tour.ipynb` (stored with its
outputs; it reruns on a laptop CPU in about a minute). The full write-up, with every
method, check and negative control, is `report/summary.pdf` (two columns:
`report/summary-2col.pdf`).

## From the theory to the code

| Theory | Equation (summary) | Code | Pinned by |
|---|---|---|---|
| Lattice as a graph, links on directed edges | Sec. III | `src/lattice.py` `create_lattice` | `tests/test_lattice.py` |
| Gauge transformation `U_e -> G_dst U_e G_src^dag` | Eq. (7) | `src/preconditioner.py` `gauge_transform` | `tests/test_actions.py`, `tests/test_preconditioner.py` |
| Plaquette, Wilson action | Eq. (3), Sec. II | `src/actions.py` `WilsonAction`, `src/measure.py` `average_plaquette` | `tests/test_actions.py` |
| Wilson–Dirac operator, `D^dag = g5 D g5` | Eq. (8) | `src/dirac.py` `WilsonDiracOperator` | `tests/test_dirac.py`, `tests/test_pcg.py` |
| Pseudofermions, `det D^dag D` | Eq. (5) | `src/actions.py` `PseudofermionAction`, `src/schwinger.py` | `tests/test_sampling.py`, `tests/test_schwinger.py` |
| Hybrid Monte Carlo | Eq. (10) | `src/hmc.py` `StandardModelHMC`, `src/schwinger.py` `SchwingerHMC` | `tests/test_hmc.py`, `tests/test_sampler_checks.py` |
| Conjugate gradient and its convergence | Eq. (11) | `src/dirac.py` `pcg` | `tests/test_pcg.py` |
| Even–odd (Schur complement) preconditioning | Sec. XII | `src/evenodd.py` `EvenOddWilson` | `tests/test_evenodd.py` |
| Parallel-transport convolution | Eq. (12) | `src/preconditioner.py` `TransportConv` | `tests/test_preconditioner.py` |
| Hopping expansion, `M = K K^dag` | Eq. (13) | `src/preconditioner.py` `LearnedPreconditioner` | `tests/test_preconditioner.py` |
| Wilson loops, pion and PCAC mass | Sec. V | `src/measure.py` | `tests/test_qcd_observables.py` |
| Topological charge and real modes | Sec. IX | `src/measure.py` `topological_charge`, `benchmarks/topology_low_modes.py` | `tests/test_topology.py` |
| Exact deflation of the low modes | Sec. IX | `src/spectra.py` `deflated_solve` | `tests/test_spectra.py` |

## Reproducing the numbers

Every number in the summary and the slides is read from `results/numbers.json`, which
`benchmarks/exam_pipeline.py` writes from the cached results of the benchmark scripts.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m pytest -q                              # the physics identities, CPU only, ~1 min
python benchmarks/exam_pipeline.py --figures     # numbers.json, every figure, plots/contact_sheet.png
python benchmarks/cg_cost.py                     # one measurement: CG cost vs mass, ~45 s

typst compile --root . report/exam-summary.typ
typst compile --root . report/summary.typ
typst compile --root . --input columns=2 report/summary.typ report/summary-2col.pdf
typst compile --root . report/slides.typ
```

Each benchmark writes `results/<name>.json` (and `.npz`) with its parameters, the git
commit and the wall time. Run them on the CPU (`CUDA_VISIBLE_DEVICES=`): the iteration
counts are hardware-free, the wall times are four CPU threads of a laptop.

| Result | Script |
|---|---|
| Plaquette against exact 2D U(1) and 3D SU(2) strong coupling | `benchmarks/hmc_plaquette_scan.py` |
| CG cost toward the critical mass | `benchmarks/cg_cost.py` |
| Learned preconditioner: gain, gauge rotation, volume transfer, exactness | `benchmarks/learned_preconditioner.py` |
| Architecture sweep | `benchmarks/architecture_sweep.py` |
| Why the gain shrinks near `m_c`: spectra, topology, low modes, deflation | `critical_spectrum.py`, `topology_low_modes.py`, `lowmode_loss.py`, `deflation.py` |
| Even–odd baseline | `benchmarks/even_odd.py` |
| Training variants, seeds, tolerances, break-even, out of distribution | `training_variants.py`, `mass_conditioned.py`, `finetune_deflated.py`, `evaluation_checks.py`, `out_of_distribution.py`, `many_rhs.py` |
| Confinement and the pion in 2D SU(3) | `benchmarks/qcd_observables.py` |
| Sampler checks and broken-sampler controls | `benchmarks/sampler_checks.py` |
| Dynamical two-flavour Schwinger model | `benchmarks/schwinger_dynamical.py` |
| 4D quenched SU(3) pilot | `benchmarks/su3_preconditioner.py` |

## Layout

- `src/` — the physics core and the learned preconditioner:
  `lattice`, `groups`, `dirac`, `actions`, `hmc`, `measure` (the exact simulation),
  `evenodd`, `preconditioner`, `schwinger`, `spectra` (the solver, its spectrum and its use
  inside HMC), `plotting`.
- `src/experiment.py` — the pre-registered protocol every preconditioner benchmark shares:
  constants fixed before the first run, cached ensembles, training, timing and scoring;
  `src/experiment_su3.py` for the 4D pilot.
- `src/sm/` — the July Standard-Model code, which the exam work does not use (the
  heterogeneous SU(3)×SU(2)×U(1) GNN, vacuum finders and the retired flow pipeline), with
  `benchmarks/electroweak_masses.py`, `higgs_phase_transition.py`, `sm_thermalization.py`.
- `benchmarks/` — one script per measurement, importing only from `src/`;
  `exam_pipeline.py` collects them.
- `notebooks/code_tour.ipynb` — the theory next to the code, cell by cell, CPU only.
- `report/` — Typst summary, slides and diagrams; `video/` — the narrated ManimCE explainer.
- `plans/` dated roadmaps, `research/` dated briefs; `tests/` pytest.

## Workflow

Work moves research → plan → actions: investigations land as dated briefs in `research/`,
roadmaps as dated checkbox plans in `plans/` (only measured numbers), and every figure or
number cited anywhere is reproducible by a script in `benchmarks/`. See `CLAUDE.md` for the
layout contracts and conventions.
