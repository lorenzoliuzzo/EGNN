# AI Models for Physics exam project — plan

**Status:** D0 done except sending the form (examiner addresses missing) · spike says go:
CG cost grows ~11× toward criticality at L = 32 · D2–D4 measured early (gain 3.9–7.4×,
transfers to L = 32, exact; wall time still 3.5× worse) · D1 reruns left · **Last updated:** 2026-12-08

Living plan, same method as `~/projects/tfim/PLAN.md`: tick boxes as days finish, move dates
when they slip, log every change of scope or date in the change log at the bottom. Numbers in
this file come from runs we actually did (see `CLAUDE.md`); the ones marked *(spike)* are
from a 30-second timing check on 2026-12-03 and get re-measured on D0.

- **Course:** AI Models for Physics. Individual project + oral. Calendar placement is owned by
  the study-plan session (`~/plans/study/`); this file names the blocks, it does not edit them.
- **Deadlines:** proposal form **accepted** ≥ 3 weeks before the oral → by **22 Dec** (send it
  early, acceptance takes time); 2-page English summary + code by **9 Jan**; oral **12 Jan**
  (fallbacks 29 Jan, 16 Feb). Talk: ≤ 10 slides, ~10 min, then code discussion and lab
  questions; whiteboard on 1–2 of the 10 course topics.
- **Working title:** *Gauge-equivariant message passing for lattice gauge theory: an exact
  sampler, and a learned solver that cannot bias it.*

## The guiding question

*Can a gauge-equivariant network make an exact lattice simulation cheaper without touching what
it samples?* The physics core (links on edges, parallel transport = message passing, manifold
HMC, validated observables) already exists and is the "physics model" half. The AI half the
course grades is missing: Phase 4 chose "physics-first", where nothing is trained. The research
briefs of 2–3 Aug (`research/2026-08-0*.md`) point at the one learned component with a clean
correctness story: **a learned preconditioner for the Wilson-Dirac CG solve.** A preconditioner
changes how fast CG converges, never what it converges to, so the HMC ensemble stays exact.

Why this and not the alternatives:
- *Flows* (`src/main.py`): the flow brief recommends retiring them as a training target (no
  accept/reject, wrong variable, unvalidated AMP+complex numerics). Not revived for the exam.
- *L-CNN-style regression of Wilson loops*: cheap and on-topic (CNN vs equivariant CNN), but it
  learns something we compute exactly. Kept only as an **extra** ablation row if time is left.
- *4D SU(3)*: Rayat et al. (arXiv:2604.20797) are already there; out of budget anyway.

Prior art this sits on (verified 2026-12-03 by search, abstracts only):
- Calì, Hackett, Lin, Shanahan, Xiao, *Neural-network preconditioners for solving the Dirac
  equation in lattice gauge theory*, PRD 107, 034508 (2023), arXiv:2208.02728. **2D U(1)
  two-flavour Schwinger model near criticality**; beats unpreconditioned, even-odd and
  incomplete-Cholesky CG; networks trained on small volumes transfer to much larger ones.
  This is the setting we reproduce, at our scale, with our gauge-equivariant layers.
- Lehner & Wettig, *Gauge-equivariant neural networks as preconditioners in lattice QCD*,
  PRD 108, 034503 (2023), arXiv:2302.05419: gauge-equivariant multigrid-style preconditioners;
  little retraining across configurations. The brief's "gain of 40" figure was **not**
  confirmed from the abstract: check the paper before quoting it.
- Follow-ups to cite, not reproduce: Lehner & Wettig pooling layers (arXiv:2304.10438); Sun,
  Eswar, Lin, matrix-free neural preconditioner (arXiv:2509.10378); Pfahler, Knüttel, Lehner,
  Wettig (arXiv:2602.23840, Lattice 2025).

## The model (what D2 builds)

- **Physics:** 2D U(1), Wilson gauge action, Wilson-Dirac operator `D(m0)`. The repo's 4-spin
  chiral gammas with only `gamma_1, gamma_2` active are a reducible representation: two
  degenerate 2-component Dirac fermions, i.e. the two-flavour Schwinger model, with
  `D^dag = g5 D g5` intact (g5 anticommutes with both). Solve the normal equation
  `A x = b`, `A = D^dag D` (HPD), as the pseudofermion force does.
- **Network K:** gauge-equivariant linear layers on the lattice graph, the parallel-transport
  convolution of Lehner & Wettig: `(K psi)(x) = sum_p W_p U_p(x) psi(x + p)` over paths `p` of
  length ≤ 2, `W_p` learned 4×4 spin matrices, `U_p` the transported link product. Linear in
  `psi`, so it is a valid preconditioner; equivariant by construction (the test pins it).
- **Preconditioner:** `M = K K^dag`, HPD by construction, so plain PCG applies.
- **Loss:** `|| K K^dag A v - v ||^2` over random `v` (cheap, unsupervised). D0 reading task:
  check which loss Calì et al. use (they may weight low modes) and switch if theirs is better.
- **Ablation (the course's "inductive bias" point):** the same layer count with `U_p` replaced by
  the identity (a plain CNN on the field components). Trained on the same configurations, it
  is not equivariant; evaluate both on gauge-transformed test configurations.

## Compute budget: measure with as little compute as possible

| item | cost | rule |
|---|---|---|
| pure-gauge U(1) HMC | 3–5 ms/trajectory at 8², 16² on 4 CPU threads *(spike)* | generate each ensemble once, cache to `results/ensembles/`, never regenerate in a figure run |
| CG solve | to be measured on D0 | primary metric is **iteration count** (hardware-free, deterministic for fixed seeds); wall time only in the cost-accounting row |
| training K | target ≤ 5 min CPU per model | train at L = 8 only; transfer to 16², 32² without retraining |
| test suite | 63 tests, 18 s *(2026-12-04, with `test_pcg.py`)* | stays under 30 s; every new module gets CPU tests on 4×4 |

- Everything on CPU (`CUDA_VISIBLE_DEVICES=`). The GPU is shared (user trains CNNs); use it only
  if a training run blows the 5-minute budget, after `nvidia-smi`.
- Each experiment writes `results/<name>.npz` + JSON sidecar (params, git commit, wall time);
  figures read only `results/`. `benchmarks/run_all.py --compute | --figures`, as in TFIM, so
  restyling never recomputes.
- Every number in the summary and slides comes from `results/numbers.json`; Typst reads it with
  `json(...)`.
- Sizes: train on ~20 configurations at L = 8, test on 10 held-out configurations per volume,
  3–5 masses near criticality. Errors: jackknife over test configurations.

## How the summary and slides are built

Written alongside the code, not after the freeze. Each storyboard row = one claim, one figure,
one summary sentence, one slide. Every code day ends with a 20-minute write-up: the caption
and the result sentence go into `report/summary.typ`, the figure onto its slide.

Rules (checked on D8): each figure makes one claim and its title says it; every number from
`numbers.json`; every number has an error bar or a reason it has none; background only if a
later row uses it; the 2-page limit is hard (only the first two pages are read).

## Storyboard

| # | Claim (slide title / caption opener) | Figure | Source | Day | |
|---|---|---|---|---|---|
| 1 | On a lattice graph, message passing along links is parallel transport, so every operator is gauge-equivariant by construction | lattice/graph diagram + gauge-violation error ~1e-6 under random transforms | existing tests (`test_actions.py`) | D1 | core |
| 2 | The sampler is exact: 2D U(1) plaquette matches I1/I0 across β | ⟨P⟩(β) vs exact, residuals in σ | `benchmarks/hmc_plaquette_scan.py` → cache | D1 | core |
| 3 | The same graph carries the electroweak sector: massless photon, ρ = 1.0026(26), M_W/M_Z = cos θ_W | one table, no new figure | roadmap numbers, re-run into cache | D1 | core |
| 4 | With fermions, the CG solve is the bottleneck and it diverges as m0 approaches criticality | CG iterations vs m0, L = 8/16/32 | new `benchmarks/cg_cost.py` | D0 | core |
| 5 | A gauge-equivariant network learns a preconditioner that cuts the iterations by X× | iterations vs m0: CG, even-odd (if cheap), learned PCG | new `benchmarks/learned_preconditioner.py` | D3 | core |
| 6 | Equivariance is what makes it generalize: the plain CNN loses its gain on gauge-rotated configurations; ours cannot | iterations on original vs gauge-transformed test sets, both models | same | D3 | core |
| 7 | Trained at L = 8, it transfers to L = 16, 32 without retraining | gain vs L | same | D4 | core |
| 8 | Exactness is untouched: solutions and pseudofermion action agree to solver tolerance; ensemble observables unchanged | residual table (+ ⟨P⟩, condensate with/without M if dynamical HMC is affordable) | `test_` + benchmark | D4 | core (table) / extra (HMC) |
| 9 | Honest cost: training pays off after N solves | wall-time break-even | cost accounting | D5 | extra |
| 10 | (Ablation) L-CNN-style regression of Wilson loops: equivariant vs CNN | test error vs gauge rotation | new | — | cut |

Slides (10): title · 1 · 2+3 (one slide) · 4 · model (how K and M are built) · 5 · 6 · 7 · 8
(+9 if done) · conclusion/outlook. Backups: Rayat et al. delta, flow-retirement reasoning,
Nielsen-Ninomiya caveat of the electroweak transport.

2-page summary outline: title + 3-line abstract · Setup (rows 1–3, one paragraph) · Problem
(row 4) · Method (K, M, loss, ablation) · Results (one 2-panel figure for rows 5–6, one for
row 7, table for row 8) · Conclusion + repo link.

## Days

Calendar blocks are the study plan's (`~/plans/study/2026-12.toml`, `2027-01.toml`): 26.5 h of
project blocks in all. D0 is extra, see the note under it.

- [ ] **D0 — rescue, decide, form, feasibility spike** (Fri 4 Dec, 2.5 h)
  4 Dec is already full (DIP 09:00 3 h, QC D2 12:00 1 h + 14:30 3.5 h = 7.5 of the 8 h budget). Either an
  evening slot or take it from QC D2's figure-pipeline block; ask the plan session to place it.
  - [x] *Rescue (30 min).* Done 2026-12-04 in `538854e` on `exam/ai4p` (worktree
    `.claude/worktrees/exam-ai4p`, cut from `origin/main` at `f394ea3`). The stale worktree's
    git link points at the repo's old path, so it was compared file by file: its `src/` and
    tests are older than `main` (no #2 tuner, no #3 Polyakov fix) and were not taken; the QC
    scoping brief is already on `main`. Original note: The stale worktree `.claude/worktrees/elastic-clarke-c0f13c` holds the
    only copies of `report/refs.bib` (18 entries), the rewritten `report/report.typ` (new intro,
    Related Work, manifold-HMC section, 2026-08-03) and three briefs
    (`research/2026-08-02-gauge-equivariant-gnn-prior-art.md`,
    `2026-08-03-lcnn-architecture-line.md`, `2026-08-03-flow-based-sampling-line.md`). Diff it
    against `main`, bring everything wanted onto a branch `exam/ai4p`, commit. Also look at
    `happy-austin` and `kind-jemison` (`2026-08-03-quantum-computing-scoping.md`) before any
    worktree is pruned.
  - [x] *Decide (15 min).* Taken as proposed on 2026-12-04, when the author asked to start
    this plan; (a) still needs `~/plans/exams/ai-models-for-physics.toml` updated by the plan
    session. (a) EGNN, not TFIM, is the AI4P project: TFIM is the QC project
    (`~/plans/exams/ai-models-for-physics.toml` still lists both). (b) The learned
    preconditioner is the AI component. (c) The flow pipeline is retired for the exam (roadmap
    Phase 4 open item closed).
  - [ ] *Form (45 min).* **Drafted** 2026-12-04: `forms/form_ai_models_for_physics.typ`
    (+ PDF), the TFIM form's layout field for field, objective exactly 3 lines, repo link
    checked public. **Not sent:** the examiners' names and addresses (two TODOs at the top)
    and the course name/year as the official form prints it are missing. Original note:
    Get the official AI4P form; draft it in Typst after
    `~/projects/tfim/forms/form_quantum_computing.typ`: title, objective in 3 lines, method,
    data (self-generated ensembles, no external dataset), expected results (rows 4–7). Send as
    soon as it is filled: the calendar's 15 Dec leaves only 7 days for acceptance.
  - [x] *Spike — go.* Done 2026-12-04: `pcg` and `normal_operator` in `src/dirac.py`,
    `tests/test_pcg.py` (6 tests), `benchmarks/cg_cost.py` → `results/cg_cost.{npz,json}`,
    44.8 s wall on 4 CPU threads, complex128, rtol 1e-8, β = 2.0, 3 configs per volume:

    | m0 | +0.5 | +0.2 | 0.0 | −0.1 | −0.15 | −0.2 |
    |---|---|---|---|---|---|---|
    | CG iters, L = 8 | 51 | 65–69 | 76–79 | 83–86 | 85–89 | 88–91 |
    | CG iters, L = 16 | 61–63 | 96–99 | 147–160 | 192–206 | 213–228 | 232–250 |
    | CG iters, L = 32 | 62–63 | 100–103 | 184–195 | 296–341 | 420–517 | 646–759 |
    | cond(A), L = 16 | 44–47 | 119–133 | 405–515 | 1.2e3–1.9e3 | 3.0e3–6.4e3 | 1.3e4–5.7e4 |

    Reading: the cost grows toward criticality and with volume; m_c lies just below −0.2
    (cond(A) still finite there). L = 8 barely feels it, because finite volume cuts the low
    modes off, which is the case for training at L = 8 and measuring at 16 and 32 (row 7).
    Wall times scatter 2–3× between configurations with equal iteration counts, so
    iterations stay the primary metric. For D3: m0 ∈ {0.0, −0.1, −0.15, −0.2}, and add
    −0.22, −0.25 to bracket m_c (expect exceptional configurations there). Original note: `cg_solve` (`src/dirac.py:33`) stops on an
    **absolute** residual and does not return an iteration count: add a `pcg(apply_A, b,
    apply_M=None, rtol)` that uses a relative residual and returns `(x, n_iter, residuals)`,
    with tests (identity M = plain CG; solution matches a dense solve on 4×4). Then
    `benchmarks/cg_cost.py`: iterations vs m0 on 3 cached configs at L = 8, 16 (β = 2.0),
    find the mass window where iterations blow up. This fixes rows 4–7's parameters and tells
    us whether the gains will be visible at our sizes. **If not, stop and rethink before D2.**
  - [x] *Write-up.* Row 4 caption opener: "Toward the critical mass the Dirac solve becomes
    the bottleneck: CG iterations grow eleven-fold at L = 32 between m0 = 0.5 and −0.2, and
    the growth steepens with volume." (Numbers move to `numbers.json` on D1.) Roadmap Phase 4
    entries: left for D1, with the pipeline.
- [ ] **D1 — pipeline and the validated core, rows 1–3** (Tue 15 Dec, 2 h; the calendar's form
  block, freed if the form went out on D0) — `results/` cache, `numbers.json`,
  `benchmarks/run_all.py`, one palette for figures and slides; re-run the plaquette and
  electroweak benchmarks into the cache; skeletons `report/summary.typ`, `report/slides.typ`.
  **Done early, 2026-12-04, on request:** `benchmarks/run_all.py` (`--compute`/`--figures`),
  flat `results/numbers.json`, TFIM-style palette and `plot_cg_cost` in `src/plotting.py`,
  `report/summary.typ` on the **latest** TFIM report template (TFIM branch `d3-statics`,
  `report/report.typ`, 2026-12-04): physics-article style, New Computer Modern, "I. SECTION"
  heads, "FIG." captions, abstract under the title, one source in two layouts —
  `summary.pdf` (one column, 11 pt, 3 pages: results, conclusions and references on page 3)
  and `summary-2col.pdf` (`--input columns=2`, REVTeX-like, 2 pages with room for rows
  5–8). Figures in Computer Modern (`cmr10`) to match, and `num(…, sci:)`, both from
  `d3-statics`. Which layout is sent is decided on D8; the single column needs cuts to fit
  2 pages. **Keep in step with TFIM:** its template still moves; re-diff `d3-statics`
  (or its successor) before D6 and D8. Also `report/slides.typ`
  (title + 9 slides, so the 10-slide limit holds even if the title counts), with
  `report/slides_conf.typ` and `report/common.typ` copied from TFIM. Rows 1–4 are written;
  rows 5–8 are claim boxes / placeholder slides. **Left for D1:** rerun the plaquette and
  electroweak benchmarks into `results/`, which replaces the `quoted.*` keys (July roadmap
  values) in `run_all.py`; update the roadmap's Phase 4 entries.
  **Style (author's request, 2026-12-04): reuse the other projects' styles, not EGNN's own
  `report/conf.typ`.** All three decks descend from one "bamboo" Touying template; take
  TFIM's, the newest: `presentation/presentation_conf.typ` (theme + palette `ink #1B1F1C`,
  `muted #6E7A70`, `rule #D3DCD5`, `accent #B4552F`) and `report/common.typ` (`num(key)`
  reads `numbers.json` with error-bar rounding, `claim(row)` drafting boxes); matplotlib
  takes the same palette, as TFIM's `src/core/plotting.py` does. Look at the food project's
  `report/slides-theme.typ` (progress strip, header band) for anything worth borrowing.
- [x] **D2 — the model** (Wed 16 Dec, 2 h) — `src/preconditioner.py`: transport-convolution
  layer, `K`, `M = K K^dag`, loss. Tests: K is gauge-equivariant; M is HPD; PCG with M reaches
  the same x as CG to tolerance; the plain-CNN variant is *not* equivariant.
  **Done early, 2026-12-08, on request** (to unblock the video): `TransportConv` over the empty
  path + the 4 one-link hops, stacked 1→8→8→8→1 channels (reach 4 sites, 11,520 complex
  weights), explicit adjoint, `axial_gauge` (maximal tree, projected onto U(1)) for a
  gauge-fixed CNN; `tests/test_preconditioner.py` (8 tests).
- [x] **D3 — train and measure, rows 5–6** (Mon 21 Dec, 3.5 h) — train at L = 8 (≤ 5 min), sweep
  m0, the ablation on gauge-rotated test sets. Write-up rows 5–6.
  **Measured 2026-12-08** (`benchmarks/learned_preconditioner.py`, 2018 s on the laptop GPU,
  solves in complex128; 20 training + 10 test configurations at L = 8, 10 test at 16, 32;
  m0 ∈ {0.2, 0, −0.1, −0.15, −0.2}; one model per mass, 1500 Adam steps, ~43 s each). Row 5:
  gain over CG 3.9–7.4×, e.g. L = 32: 7.43(6)× at m0 = 0.2, 4.34(15)× at −0.2. The gain
  **shrinks** toward m_c (the reach-4 network misses the long-range low modes: the case for
  Lehner–Wettig-style coarse layers). Row 6: the transport network's iteration counts are
  identical on gauge-rotated sets (0 of 150 solves differ); the plain CNN trained on the same
  HMC configurations is *worse* than CG (0.61–0.99×) because HMC leaves them in random
  gauges; a CNN trained in the axial gauge gains 1.1–1.3× there at the heavier masses and drops
  to 0.53–0.86× after a rotation. Equivariance violation of K: 2.5e-15 (CNN 0.07, fixed 0.27).
- [x] **D4 — transfer and exactness, rows 7–8** (Tue 22 Dec, 2.5 h) — L = 16, 32 without
  retraining; the exactness table. Decide whether dynamical-fermion HMC in 2D is affordable
  for the observable check (time 10 trajectories first).
  **Measured 2026-12-08** with D3. Row 7: trained at 8 only; at m0 = 0.2 the gain rises
  6.1 → 7.3 → 7.4× with L, at −0.2 3.9 → 3.9 → 4.3×. Row 8 (solver table): every solve
  reaches |r|/|b| < 1e-8; PCG solutions agree with CG to 3.6e-8, S_pf to 1.1e-10 (all models;
  the transport model's gap shrinks to 6e-15 at rtol 1e-12). Row 9 came for free and is
  **negative**: on the CPU at L = 32 one preconditioned step costs 15.2 CG steps, so the learned
  solve is 3.5× *slower* in wall time at m0 = −0.2 despite 4.4× fewer iterations. The
  dynamical-HMC half of row 8 is still open. Figure: `plots/learned_preconditioner.pdf`.
  The summary/slides (`report/`) still carry the row 5–8 placeholders: not edited.
- [ ] **D5 — cost, freeze** (Sun 27 Dec, 3 h) — row 9 if time; contact sheet of all figures;
  **code freeze**.
- [ ] **D6 — summary draft** (Tue 29 Dec, 3 h) — full 2-page draft from the write-ups.
- [ ] **D7 — code for the examiners** (Thu 31 Dec, 2.5 h) — README "reproduce in N minutes",
  `run_all.py` from an empty `results/` timed end to end, ruff + tests green, merge into `main`
  via PR.
- [ ] **D8 — summary final** (Mon 4 Jan, 4 h) — humanizer pass, numbers check; **send summary +
  repo link on 7 Jan** (2 days of slack before the 9 Jan deadline).
- [ ] **D9 — slides** (Wed 6 Jan, 4 h) — 10 slides + speaker notes; a one-page map of the code
  for the discussion (which file does what, the three layout contracts).
- [ ] **Rehearsals** in the 9–10 Jan mock blocks: talk timed to 10 min, then code questions.

## References (one source of truth: `report/refs.bib`)

Rule: an entry enters `refs.bib` only with a DOI or arXiv id checked against the paper; the
summary cites nothing that is not there. my-brain's `papers.yml` (29 entries, all
`unverified: true`, branch `notes/egnn-path`) is synced from `refs.bib` after D8, not before.

- [x] rescue `refs.bib` (D0)
- [x] add `cali2023` (PRD 107 034508, arXiv:2208.02728) · verified 2026-12-03
- [ ] confirm `lehner2023` = PRD 108 034503, arXiv:2302.05419 · verified 2026-12-03; gain figure unverified
- [ ] add `lehner2023pooling` (arXiv:2304.10438), `sun2025` (arXiv:2509.10378), `pfahler2026` (arXiv:2602.23840): authors/venues to check
- [x] every claim in the summary cited (2026-12-04): 11 entries added — gattringer2010,
  schwinger1962, hestenes1952, saad2003, navas2024 (PDG), anderson1999 (LAPACK), gilmer2017,
  bronstein2021, paszke2019, fey2019, kingma2015 — each DOI checked against Crossref and
  each arXiv id against arXiv; `madras1988` confirmed (the windowing is in that paper)
- [ ] recheck the other 17 rescued entries (DOIs) before D8

## If behind, cut in this order

Row 10 (already cut) → row 9 → the dynamical-HMC half of row 8 (keep the solver table) → L = 32
in row 7 → even-odd baseline in row 5. Rows 1–7 and the exactness table are the floor.

## Open questions

- The official AI4P proposal form: not found on disk on 2026-12-03.
- Does the gain show at L ≤ 32 with our mass window? D0's spike answers it; if not, fall back to
  row 10 (L-CNN regression ablation) as the AI component, which is cheap and certain.
- my-brain EGNN notes: this plan exercises `krylov-methods-and-conjugate-gradient`,
  `learned-solvers-for-lattice-qcd`, `equivariance-and-inductive-bias`,
  `gauge-equivariant-networks`; repoint their `EGNN lab:` verify items at the new benchmarks
  once they exist. Writing the notes is not on this plan's critical path.

## Change log

- 2026-12-03: plan created from the repo state (55 tests green in 9.8 s, ruff clean), the three
  Aug briefs, the study calendar's AI4P blocks, and a search confirming Calì et al. and
  Lehner & Wettig.
- 2026-12-04: D0 run. Rescue, decisions, spike (go) and write-up done; form drafted but not
  sent (examiners unknown). D1's slides and summary switch to TFIM's Typst style on the
  author's request. Spike widened to L = 32 (cheap: 45 s for the whole benchmark).
- 2026-12-04: on request, the summary (two columns) and slides built in TFIM's style and
  filled through row 4; most of D1 is done, only the July benchmark reruns remain.
- 2026-12-04: summary on the latest TFIM template (d3-statics). On request: every claim
  cited, methods moved to an appendix, and Sec. VI "Results and next steps" with Table 1
  (rows 5–8: measurement, condition fixed in advance, date) and the dated next steps. The
  two-column build keeps the main text on 2 pages (appendix + references on page 3); the
  single column is 5 pages.
- 2026-12-04: explanatory diagrams in `report/diagrams.typ` (CeTZ/Fletcher, vector, deck
  palette), each placed beside the text it explains: Fig. 1 lattice as a graph (Sec. II),
  Fig. 3 parallel-transport stencil of K and Fig. 4 where the network acts in HMC
  (Sec. V); the same drawings on slides 2 and 5. CG figure shortened to 2.1 in. Table 1
  now floats to the top of page 3 above the appendix; the main text still ends on page 2.
- 2026-12-08: D2–D4 measured early, on request (the video needed results): rows 5–8 as
  recorded under D2–D4, plus a negative row 9 (wall time). Ablation widened with a gauge-fixed
  CNN, because the plain CNN fails on raw HMC configurations before any rotation. A
  first run's gauge-fixed CNN solved a slightly different system (complex64 links made the
  axial-gauge g non-unitary); fixed in `axial_gauge`, pinned by a test, rerun. Video
  rewritten around the measurements (s06–s08). Outlook, not exam scope: quantum link models
  brief `research/2026-12-08-quantum-link-models.md`; follow-up parked until after the exam
  (author's decision).
