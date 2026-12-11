# EGNN — lattice gauge theory as message passing, agent instructions

Gauge-equivariant GNN simulations of lattice field theory. The exam project
(AI Models for Physics, `plans/2026-12-03-ai4p-exam-plan.md`) is an exact HMC
sampler on the lattice graph plus a learned, gauge-equivariant preconditioner
for the Wilson-Dirac solve. The July Standard-Model code (SU(3)xSU(2)xU(1)
links, Higgs, vacuum finders, the retired flow pipeline) is still in `src/` but
the exam work does not use it.

## The hard constraints

1. **Gauge invariance is the grading criterion of this codebase.** Every action
   term must be invariant under `U'_e = G_dst U_e G_src^dag` with `phi' = G phi`
   (the message-passing transport convention). `tests/test_actions.py` and
   `tests/test_electroweak.py` pin this; they must stay green.
2. **The Dirac operator must satisfy `D^dag = g5 D g5`** and `D^dag D` must be
   positive — otherwise the CG pseudofermion action is meaningless. Pinned by
   `tests/test_dirac.py` and `tests/test_sampling.py`.
3. **Layout contracts are load-bearing.** `create_lattice` orders edges in
   (direction, orientation) blocks (`find_rectangular_loops` indexes into it
   arithmetically); `get_pbc_edge_index` interleaves links with even indices
   forward (the on-disk datasets store gauge links in that order). Pinned by
   `tests/test_lattice.py`. Never change an ordering without migrating both.

## Layout

- `src/lattice.py` — lattice graphs, Wilson-loop and plaquette indexing.
- `src/groups.py` — group projections (`get_gate`), generators, Kronecker gates.
- `src/dirac.py` — gamma matrices (single convention: chiral, `g5 = diag(I,-I)`),
  Wilson-Dirac operators (standalone and message-passing), `normal_operator`
  (`D^dag D`) and `pcg`, the solver every benchmark uses. `pcg` stops on the
  relative residual and raises `SolverNotConverged` at `max_iter` unless
  `allow_unconverged=True`: a capped count must never be read as an iteration count.
- `src/evenodd.py` — even-odd (Schur complement) Wilson operator, the classical
  baseline. Hops are precomputed gathers in one batched product per parity.
- `src/preconditioner.py` — the exam's learned component: `TransportConv`
  (parallel-transport convolution), `LearnedPreconditioner` (`M = K K^dag`, HPD
  for any weights), `MassConditionedPreconditioner`, `gauge_transform`,
  `axial_gauge`. Equivariance and the explicit adjoint are pinned by
  `tests/test_preconditioner.py`.
- `src/schwinger.py` — dynamical two-flavour Schwinger model HMC (one taste
  block of the 4-spin 2D operator), optionally with the learned `M` in its solves.
- `src/actions.py` — Wilson, Higgs, and pseudofermion actions/losses.
- `src/hmc.py` — manifold HMC: Lie-algebra momenta, autograd forces (note the
  torch complex-grad convention documented there), leapfrog + Metropolis.
  `StandardModelHMC` covers pure gauge, gauge+Higgs, and the full system.
- `src/experiment.py` — the pre-registered protocol of the 2D U(1) study, shared
  by every benchmark that trains or scores a learned `M`: the constants fixed
  before the first run (`BETA`, `CHANNELS`, `LAYERS`, `RTOL`, ...), the cached
  ensembles (`ensemble`), `normal_op`, `train`, `single_precision_m`, timing,
  `load_model` and `score`. Change a constant here and every result it fed is
  stale. `src/experiment_su3.py` is the same for the 4D SU(3) pilot.
- `src/spectra.py` — dense matrices, Lanczos low modes, exact deflation.
- `src/measure.py` — observables: plaquettes and their exact values, topological
  charge, pion and PCAC correlators, Wilson loops, boson masses, jackknife and
  autocorrelation.
- `src/plotting.py` — every exam figure, in one visual grammar documented in its
  docstring (CG dashed and hollow, learned `M` solid accent, colour = L via
  `color_for_l`, opacity = mass via `shade_for_mass`), modelled on TFIM's
  `src/core/plotting.py`. Figures read `results/` only; draw new ones with
  `figure(kind)` and `save_fig`, and register them in `EXAM_FIGURES` so
  `exam_pipeline.py --figures` and `tests/test_plotting.py` pick them up.
  `plots/contact_sheet.png` shows them side by side. `video/style.py` copies the
  palette; the test fails if the copy drifts. The July figures are in
  `src/sm/plotting.py`.
- `src/sm/` — the July Standard-Model code, unused by the exam work:
  `standard_model.py` (the heterogeneous SM GNN and its Langevin sampler; its
  chirality-split electroweak transport plus a Wilson term is not an exactly
  gauge-invariant chiral lattice theory, Nielsen-Ninomiya, so quantitative claims
  rest on the vector-like sectors), `vacuum.py` (vacuum finders; the Langevin
  sampler is unadjusted and biased, HMC is the exact sampler), `models.py`
  (flow-pipeline layers, `SM_HeteroGNN`), `main.py` (`python -m src.sm.main`),
  `make_dataset.py` (`python -m src.sm.make_dataset`), `configs.py`.
- `benchmarks/` — the scripts every plotted/cited number comes from. If a plan
  or the report cites a measurement, a script here must reproduce it. Each
  writes `results/<name>.json`; `benchmarks/exam_pipeline.py --figures`
  rebuilds `results/numbers.json` and the exam figures from `results/` only,
  and the Typst documents read every number from `numbers.json` (`num(key)`).
  Benchmarks import from `src/` only, never from each other: code two scripts
  share goes into `src/` (only `exam_pipeline.py` runs other scripts).
- `notebooks/code_tour.ipynb` — the theory-to-code tour for the oral exam's code
  discussion; CPU only, small lattices, every cell fast (about a minute in all).
  Keep it running, and commit it with its outputs so it reads without a kernel.
- `video/` — the ManimCE explainer; `video/script.md` holds the narration.
- `plans/` — dated roadmaps, `YYYY-MM-DD-slug.md`. Update checkboxes and the
  `Status:` line of the active plan as work lands rather than rewriting history.
  Numbers in a plan must come from a run or benchmark we actually did.
- `research/` — dated briefs recording investigations and their evidence.
- `report/` — Typst sources. Don't edit unless asked. `exam-summary.typ` is the
  two-page summary for the examiners (hard limit: only two pages are read);
  `summary.typ` is the full write-up it is cut from; both share `article.typ`.
  `slides.typ` is the talk, at most 10 slides (title included) plus one backup.
  `tests/test_report_numbers.py` checks every `num(key)` against `numbers.json`.
- `tests/` — pytest.

`src/` is a namespace package: imports are `from src.lattice import ...`;
`pyproject.toml` puts the repo root on `sys.path` for pytest. Benchmarks are
standalone scripts and add the root themselves.

## Conventions

- Python 3.12+. Type hints on every function signature, tests included.
- `pathlib` over `os.path`.
- Comment *why*, never *what*. No docstrings unless they state a physics
  convention the signature cannot.
- Lint and format with `ruff`; leave `ruff check .` clean.
- Tests are `pytest`, plain `def test_*() -> None:` functions, no classes.

## Testing without a GPU or datasets

`data/`, `sm_dataset/`, and `.venv/` are gitignored and absent in CI, so **no
test may read them or require CUDA**. Test physics on small CPU lattices
(4x4-ish) with random fields; identities (gauge invariance, g5-hermiticity,
S_pf = |eta|^2) beat golden values. A test that needs a GPU or a dataset is the
wrong test.

Run: `python -m pytest -q`
