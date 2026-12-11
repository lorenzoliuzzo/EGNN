# Cheaper preconditioners, then more physics — plan

**Status:** proposed 2026-12-08; Phase 1 and D mostly done, 2.1 done, 2.2 running, 2.4 pilot
done, Phase 3 added 2026-12-09 · **Parent:** `2026-12-03-ai4p-exam-plan.md`
(this extends its row 9 and its "what comes next") · **Exam-critical:** Phase 1 only

## Why

The learned preconditioner cuts CG iterations 3.9–7.4× but is 3.5× *slower* on the clock
(CPU, L = 32, m0 = −0.2), because one preconditioned step costs 15.2 plain CG steps. To first
order

    time gain ≈ iteration gain / step cost        (measured: 4.35 / 15.2 = 0.29 ≈ 0.28)

so wall time is saved only when the step cost falls below the iteration gain. The step cost
is set by K: one application of M = K K† is about 2 · Σ_layers (c_in · c_out) · 5 paths
· 16 complex multiplies per site = 23,040 for the 1→8→8→8→1 model, against a few hundred
for D†D. There are two levers: make M cheaper per step (Phase 1), or make each step worth
more by reaching the slow modes (Phase 1.5, coarse grid).

## Phase 1 — measure cheaper networks (before code freeze, 27 Dec)

Claim, fixed before the run (row 9 of Table 1):
**a learned M saves wall time** — holds if the best model has a CPU time gain > 1, its
standard error excluding 1, at L = 32 and m0 = −0.2, on held-out configurations. If not,
report the Pareto front and the step cost at which it would break even.

Unchanged from rows 5–8: same ensembles, same train/test split, train at L = 8, rtol 1e-8,
CG in double precision, the gauge-rotation and exactness checks re-run for every model kept.

- [x] **1.0 Profile one step** (½ day). Time A, M (split into K, K†, the hops, the einsum)
  and CG's vector work, on four CPU threads and on the GPU (check `nvidia-smi` first: it is
  shared). Output: seconds and multiply count per site for each part, in
  `results/step_profile.json`. This says which of the following tasks can pay.
  **Done 2026-12-09** (CPU only; `benchmarks/profile_step.py`, `results/profile_step.json`).
  At L = 32: A 0.76 ms, M 8.3 ms, so a step cost 11.5 CG steps. Inside an 8 → 8 layer the
  hops and the einsum took 0.58 of its 1.62 ms; the rest was allocating and zero-filling
  fresh fields (scatter-add hops, the stacked paths), ~40% of the layer.
- [x] **1.1 Same network, faster code** (1 day). **Done 2026-12-09** (`cf3e82f`): hops as
  precomputed gathers (each node has one edge in and out per block), the weight contraction
  as one GEMM. M 8.3 → 3.4 ms, step cost 11.5 → 5.5; outputs match the edge-by-edge
  definition to 1e-12 (new test, U(1) and 2×2 links). M in complex64 inside the
  complex128 CG: step cost 3.2–3.3, iterations 195 vs 194, and the learned solve takes
  0.83–0.88 of CG's wall time with the original network. `torch.compile` not tried.
  Timings vary ~20% on the shared machine. These change no weight and no iteration
  count, so only the time moves:
  fuse the five paths into one gather and one batched matmul; drop the identity-path copy;
  `torch.compile` (part of torch, no new dependency); apply M in single precision inside the
  double-precision CG (the residual stays double, so the answer is unchanged; check the
  iteration count does not grow, else note it and keep double).
  Test: outputs match the current `K` to 1e-12 (double) and the PCG solution is unchanged.
- [ ] **1.2 Architecture sweep** (1–2 days, mostly GPU training at ~45 s per model).
  Grid: channels {2, 4, 8} × layers {1, 2, 3, 4}, plus a restricted spin structure
  (W_p in the span of 1 and γ_μ instead of a full 4×4) at the two best sizes. Train at
  m0 ∈ {0.2, −0.2}: about 30 models, under an hour. Measure the iteration gain at
  L = 8, 16, 32 and the CPU step cost. Output: `benchmarks/preconditioner_sweep.py`,
  `results/preconditioner_sweep.{json,npz}`, and a Pareto figure (time gain against
  multiply count per site).
  **First pass done 2026-12-09** (`benchmarks/architecture_sweep.py`,
  `results/architecture_sweep.json`; m0 = −0.2 only, scored at L = 32 on 10 held-out
  configurations, M in complex64, wall time median of 3, CPU, 4 threads). Training now
  takes 7–14 s per model. Depth, not width, buys iterations; low-mode training vectors
  (f = 0.5) help every architecture by 10–30%. Gain / time vs CG: C8×4 (current) 4.29 /
  0.61, with f = 0.5 5.11 / 0.57; C4×4 f0.5 4.71 / 0.47; C4×6 f0.5 6.05 / 0.48;
  **C4×8 f0.5 6.91 ± 0.22 / 0.51**; C2×6 f0.5 5.24 / 0.50. Wall time is flat at ~half of
  CG's from 4 to 8 layers; iterations keep falling with depth. True residual ≤ 1.0e-8
  everywhere. Still to do: m0 = +0.2 and the other masses, L = 8 and 16, more timing
  repeats, the restricted spin structure, the Pareto figure. Decided 2026-12-09
  (`a640d23`): the swept C4×8 f0.5 network is the headline, scored on fresh L = 16, 32
  test configurations, and the summary (Sec. Results, Methods) states that it was chosen
  after the first run and quotes the pre-registered C8×4's gains beside it.
- [x] **1.3 Even–odd baseline, alone and combined** (1 day). Solve the Schur complement on
  odd sites (half the unknowns, the standard classical trick, promised in row 5). Then train
  the best sweep model on the even–odd operator. This is the honest competitor: a learned M
  that beats plain CG but not even–odd CG is not yet useful.
  Test: even–odd CG reaches the same x as full CG.
- [ ] **1.4 Verdict and write-up** (½ day). Row 9 in Table 1 with its verdict, one figure,
  one paragraph in Sec. VI, one slide; the video's caveat beat updated if the answer
  changes.

**If Phase 1 ends early — 1.5 Coarse grid (optional, else post-exam).** One coarse layer:
restrict to 2×2 blocks with learned, gauge-covariant restriction and prolongation, apply a
small learned operator there, prolong back (the multigrid structure of Lehner & Wettig).
This targets the other failure: the gain shrinking toward m_c. Measure: does the gain at
m0 = −0.2 now grow with L instead of falling?

## Diagnosis of the critical-mass problem (measured 2026-12-08)

`benchmarks/critical_spectrum.py` → `results/critical_spectrum.json`: dense spectra of
A = D†D and of K†AK (same spectrum as MA) on one held-out configuration per volume.

- The learned M shrinks κ by the same **43–45×** at every mass and volume: it fits the
  bulk of the spectrum and nothing specific about its bottom.
- At m0 = −0.2 there are **2 isolated near-zero modes** at every volume (two flavours of
  one mode; topological in origin is the working hypothesis, untested). Taking them out
  drops κ(MA) from 143,539 to 8 at L = 8.
- Behind them a **low-mode band grows with the volume**: the modes to remove to reach
  κ ≈ 5 are 2 (L = 8), 16 (L = 16), 64 (L = 32), about one per 16 sites. The slowest
  modes spread over 36–77% of the sites.
- The loss ‖MAv − v‖² on random v weights every eigenvector equally, so the low modes are
  a fraction 2/(4V) of it: training cannot see them.

What follows, cheapest first:
- [x] **D.1 Low-mode-aware loss.** Train on vectors pushed toward the bottom of the
  spectrum (a few inverse-iteration or CG steps on random v) or weight the loss by A⁻¹.
  Test: does the m0 = −0.2 gain rise, while the bulk ratio stays near 44×?
  **Done 2026-12-08** (`benchmarks/lowmode_loss.py`, `results/lowmode_loss.json`; v mixes
  noise with a random combination of the 16 lowest eigenvectors of A on each training
  configuration, low-mode fraction f; trained on the CPU, same seeds and steps). f = 0.5
  raises the L = 32 gain at every mass: 7.43 → 8.39 (m0 = 0.2), 5.58 → 6.48 (−0.15),
  4.34 → 5.14 (−0.2); f = 0.9 starves the bulk and is worse. It does not cure the
  critical slow-down: the gain still falls 8.4 → 5.1 toward m_c, and at L = 16,
  m0 = −0.2, κ(K†AK) only drops 2308 → 1673 (80 → 59 without the two lowest modes). The
  loss reaches the band, not the topological modes. Adopt f = 0.5 as the default.
- [x] **D.2 Topology check.** Correlate the near-zero modes with each configuration's
  topological charge Q. If they match, the slow-down near m_c is topological.
  **Done 2026-12-08** (`benchmarks/topology_low_modes.py`, `tests/test_topology.py`,
  `results/topology_low_modes.json`): yes. λ₁(A) at m0 = −0.2 tracks (m0 − m_c)², m_c the
  closest real mode of the Wilson operator (log-correlation 0.978 over 30 configurations at
  L = 8, 0.942 over 10 at L = 16); the chirality-weighted count of real modes (2D chirality
  iγ₁γ₂, not γ₅) equals −2Q in 26/30 (L = 8) and 6/10 (L = 16), the misses expected at
  β = 2. Each configuration has its own m_c (−0.14 to −0.43 at L = 8), so the slow-down at
  fixed m0 is set by where a topological mode sits: global information a local K lacks.
  Consequence: the topological modes are few (2|Q|, growing like √V) and isolated, so they
  are the natural target for exact deflation (D.3); the volume-proportional band behind
  them is the coarse grid's (D.4).
- [x] **D.3 Exact deflation + learned M** (deflated PCG stays exact). Baseline for D.4;
  does not scale, since the band grows with V.
  **Done 2026-12-08** (`benchmarks/deflation.py`, `results/deflation.json`; m0 = −0.2,
  k lowest eigenvectors of A from a dense eigensolve, PCG on the complement with P M P).
  Gain over plain CG, L = 16 (10 configurations): deflation alone 1.13 (k = 2), 1.58 (8),
  3.36 (32); with the learned M 4.86, 8.54, **22.99 ± 0.49** (M alone 3.91). L = 8 the
  same pattern, 14.96 at k = 32. L = 32 (5 configurations, finished 2026-12-09 with
  `benchmarks/resume_deflation.sh`; peak memory ~7 GB): M alone 4.42 ± 0.27, k = 32
  deflation alone 3.19, both **20.47 ± 1.04** (plain CG 629–775 iterations, deflated PCG
  31–38). The gain at k = 32 drops from L = 16 to L = 32 because a fixed k covers a
  shrinking share of the band, which grows with V. Solutions agree with CG to 1.6e-8. Findings: deflation and M are super-multiplicative
  (3.36 × 3.91 = 13 < 23): M takes the bulk, deflation the bottom band, so the gain near
  m_c no longer shrinks. The two topological modes alone are cheap for CG (1.13–1.15×):
  the iterations are spent on the volume-proportional band. Not counted: the eigensolve,
  which in HMC must follow every update; a coarse grid (D.4) is the scalable replacement.
- [ ] **D.4 Gauge-covariant coarse grid** (Phase 1.5): two-level M = smoother + coarse
  correction, still Hermitian positive definite. The volume-proportional band is what a
  coarse grid of locally coherent block vectors is for.
- [ ] **D.5 Predicted vs measured iterations** from the spectra (outliers + bulk κ).

## Phase 2 — test more theory and experiment (mostly after the exam)

A ladder, each rung cheaper than the next and checked against a known answer. Every
reference value is looked up and cited before it enters a figure; none is quoted from
memory.

Already in the code (July, author's runs): `benchmarks/qcd_observables.py` measures, on
quenched 2D SU(3) (8×8, β = 6), the Cornell potential with a string-tension fit checked
against the exact 2D area law σ = −ln⟨P⟩, the pion mass from the correlator, the chiral
condensate and a GMOR sweep (m_π² against m_q); figures `plots/qcd_ensemble_observables.png`,
`plots/pion_mass.png`. None of it is in `numbers.json` yet, so none of it is quotable.
2.1 and 2.2 start from it.

- [x] **2.1 String tension** (½ day, can go before the exam). **Done 2026-12-09** for 2D
  SU(3) (`benchmarks/qcd_observables.py`, 16×16, β = 6, 40 configurations): Creutz χ(2,2)
  and an area fit agree with σ = −ln⟨P⟩, and ⟨P⟩ with its exact character-expansion value.
  The pion was redone with the PCAC mass and correlated fits (m_c = −0.364 ± 0.011, the
  straight line rejected). The U(1) Wilson-loop scan was not done. Rerun `qcd_observables.py`
  through the pipeline (seeded, cached ensemble, numbers into `numbers.json`); add the
  same Wilson-loop/Creutz-ratio measurement on the 2D U(1) ensembles across β, where the
  area law gives σ = −ln(I₁(β)/I₀(β)) exactly. It strengthens the sampler validation
  (rows 1–2).
- [ ] **2.2 The two-flavour Schwinger model with dynamical fermions** (2–3 days).
  **Running 2026-12-09** (`src/schwinger.py`, `benchmarks/schwinger_dynamical.py`,
  `39532eb`): pseudofermions in one taste block (two flavours, not four), solves to 1e-10;
  checks against a reweighted quenched 6×6 ensemble, twin chains with and without M from
  one state and seed, and m_π against m_PCAC^(2/3) on five 16×16 ensembles at β = 2. The
  scout put the dynamical m_c near −0.175. Chiral condensate and the singlet meson
  (disconnected diagrams) not done. The pion
  correlator, condensate and GMOR code exist but run quenched; with dynamical fermions they
  need the HMC that row 8 asks for anyway, and the learned M speeds up exactly these runs.
  Observables: pion mass against m0 and the chiral condensate, against the continuum
  predictions for N_f = 2 (references to find and verify). Doing it with and without M
  settles row 8 and measures the preconditioner in its real use. The topology result of
  D.2 matters here: near m_c, HMC with dynamical fermions must tunnel between Q sectors.
- [ ] **2.3 Three dimensions** (2–3 days). 3D U(1): confinement at every β, with a string
  tension that becomes exponentially small (Polyakov). 3D SU(2): string tension from Creutz
  ratios against published values. The plaquette is already validated there.
- [ ] **2.4 Four-dimensional SU(3), quenched QCD** (a week or more). **Pilot done
  2026-12-09** (`benchmarks/su3_preconditioner.py`): 8⁴ plaquette 0.5930(11) against
  0.5937 after 1000 warm-up trajectories; the network trained on 4⁴ cuts CG 12–14× at
  m0 = 0 to −0.7, unchanged by an SU(3) rotation, CNN control 1.0, CPU time 0.61 of CG's.
  Static potential and r₀ not done. Feasibility first: time
  one HMC trajectory at 4⁴ and 8⁴ on the laptop. Then plaquette at β = 6.0, Creutz ratios
  and the static potential (`qcd_observables.py` already fits a Cornell potential in 2D),
  the Sommer scale r₀/a, all against the literature. Last, the learned preconditioner on the
  4D SU(3) Wilson–Dirac operator: the setting where Lehner & Wettig report real speed-ups,
  and where the transport layers carry 3×3 colour matrices (`TransportConv` takes any N_c).
  Dynamical 4D fermions are out of laptop reach.
- Parked separately: quantum link models (`research/2026-12-08-quantum-link-models.md`).

## Phase 3 — train better, evaluate harder (added 2026-12-09)

The gains so far are against plain CG, from one trained model per mass, at one tolerance,
on the mean configuration. An expert's first questions are the standard competitor, the
spread between training runs, and whether training pays for itself. Evaluation first,
because it decides whether the headline survives; then training aimed at the weakness the
report admits (the gain shrinking toward m_c).

Evaluation (each changes no model, only what is reported):
- [x] **E.1 Classical baselines** = 1.3 above, widened. Even–odd (Schur complement on the
  odd sites) CG, and Jacobi/SSOR-type diagonal preconditioning, at L = 8–64 and the five
  masses. Claim: the learned M still gains over even–odd CG, and the two stack.
  Holds if the even–odd + M iteration gain over even–odd CG is > 1 with its error
  excluding 1 at L = 32, m0 = −0.2. Test: every solver reaches CG's x to 1e-7.
  **Done 2026-12-09, holds**: 3.29 ± 0.13 (`benchmarks/even_odd.py`); 3.4–5.9 at every
  mass and volume. Even–odd alone 2.4× over CG. On the clock even–odd CG is fastest
  (L = 32, m0 = −0.2: 0.17 s vs 0.37 s with M). Jacobi is a no-op (the diagonal of D†D is
  constant); SSOR not run.
- [x] **E.2 Training-seed spread.** Five training seeds per mass (C4×8, f = 0.5), each
  scored on the same L = 32 test configurations. Report the seed spread next to the
  configuration spread. Holds (the headline is not one lucky run) if the seed spread of
  the gain is below its quoted configuration error times √2.
  **Done, holds at m0 = −0.2, fails at +0.2**: spread 0.06 vs error 0.27 at −0.2; 0.59 vs
  0.15 at +0.2 (seeds land at 11.7 or 12.8; the reported model is one of the lower).
- [x] **E.3 Break-even.** Training seconds divided by the seconds saved per solve, and per
  HMC trajectory (about twelve solves), at L = 16 and 32 on the CPU.
  **Done**: 17 s of training pays back after 83 solves (7 trajectories) at L = 32,
  m0 = −0.2; 49 trajectories at worst (L = 16, m0 = +0.2).
- [x] **E.4 Tolerance and worst case.** Gains at rtol 1e-6, 1e-8, 1e-10, and the worst of
  the test configurations alongside the mean.
  **Done**: at m0 = −0.2 the gain falls from 7.02 (1e-6) to 6.31 (1e-10), worst
  configuration 5.6 → 4.0; flat at +0.2.
- [x] **E.5 Out of distribution.** Quenched β = 1.5 and 3 (trained at 2); the dynamical
  configurations of 2.2; 4D at m0 = −0.75 and −0.8.
  **Done**: m0 = −0.2 gain 8.6 (β = 1.5), 5.8 (β = 3) vs 6.8 at β = 2; dynamical within
  10% of quenched (7.2 vs 7.7 at −0.15); 4D 14.9 at both masses.
- [x] **E.6 Many right-hand sides.** The twelve propagator solves of a pion correlator
  with M built once per configuration: setup cost amortised as in real use.
  **Done**: 4D 8^4, m0 = −0.7: 5973 → 451 iterations, 88.8 s → 57.7 s (1.54×); 2D L = 32
  four solves 1.74×. Setup 1.3 ms, negligible: the per-step cost limits the gain.

Training (each tested on the fresh L = 16, 32 ensembles, against the current model):
- [x] **T.1 Unrolled-PCG loss.** Minimise the relative residual after k ≈ 10 steps of PCG
  with M (differentiable end to end), alone or added to the current loss. Holds if the
  L = 32 gain at m0 = −0.2 rises beyond E.2's seed spread.
  **Done: alone fails** (0.38, worse than CG: short-horizon bias); **added to the current
  loss (weight 0.1) holds**: 7.28 ± 0.28 vs 6.74 ± 0.24, beyond the 0.06 seed spread;
  13.3 vs 11.8 at +0.2.
- [x] **T.2 One model for all masses.** m0 as an input (per-channel scale and shift), or one
  model trained at the hardest mass; against the per-mass models at every mass.
  **Done**: scale only (a shift would make K affine and M not HPD). With one model's
  budget slightly worse (6.4 vs 6.7 at −0.2); with five models' budget better at every mass
  but +0.2 (8.3 vs 6.7 at −0.2). The hardest-mass model loses at heavy masses (6.6 vs 11.8).
- [x] **T.3 Fine-tune at L = 16** with low modes from a few Lanczos steps instead of the
  dense eigensolve, which stops at L = 16.
  **Done**: L = 32 gain 6.74 → 7.28 at −0.2, 11.8 → 12.8 at +0.2.
- [x] **T.4 Train on the deflated complement** (A with the k lowest modes projected out),
  for use with deflation; against D.3's 23× at L = 16, k = 32.
  **Done**: 31.8 ± 1.1 vs 25.2 ± 0.4 for the current model with the same deflation.
- [x] **T.5 Select by iterations.** Checkpoint and seed chosen by the iteration count on a
  held-out configuration, not by the loss.
  **Done, no gain**: the selected checkpoint is the last or within errors of it.

Order: E.1, E.2, E.3, E.4 (before the code freeze), then T.1, T.5, T.2; T.3, T.4, E.5,
E.6 if time allows.

## Decisions

- 2026-12-10, review: claims aligned with the data. The dynamical twin chains take the same
  accept/reject decisions but their plaquettes differ by up to 7e-4 (chaotic MD), so
  "unchanged trajectory by trajectory" became "same decisions"; the time saving is stated
  against plain CG, with even–odd CG still faster. `pcg` now raises on reaching max_iter;
  the even–odd hops are gathers in one batched product (S^dag S 1.7× faster for U(1)), so
  the stored `eo.*.seconds` understate even–odd's lead until `even_odd.py` is rerun.
- 2026-12-10, exam documents: the summary had grown to 13 pages, so the two-page summary
  for the examiners is now `report/exam-summary.typ`, cut from `summary.typ` (the full
  write-up); both share `report/article.typ`. The deck is title + 9 slides + one backup
  code map, with speaker notes. `notebooks/code_tour.ipynb` is stored with its outputs.
  `hmc_plaquette_scan.py` now writes `results/hmc_plaquette_scan.json` and the July
  `quoted.u1_*`/`su2_*` values are replaced by `plaq.*`; only the electroweak numbers
  are still quoted. Its first rerun was too short: 2000 U(1) trajectories gave χ² 14 for
  6 (largest pull 2.6σ; 8000 with new seeds brought every pull below 1.5σ), and 200 SU(2)
  trajectories after 60 of warm-up put β = 0.5 3σ low (1700 after 200 agree with I₂/I₁
  on three seeds); now 8000 and 1000. `even_odd.py` rerun with the gathered hops: every
  iteration ratio unchanged, even–odd CG 0.10 s against 0.24 s with the learned M at
  L = 32, m₀ = −0.2 (0.17 and 0.37 before).
- 2026-12-11, author approved the restructure found with my-graph (`mythings.graph`) on
  12-10; done. The helpers benchmarks imported from each other are in `src/`:
  `src/experiment.py` (the pre-registered constants, `ensemble`, `normal_op`, `low_modes`,
  one `train` for both former versions, `single_precision_m`, timing, `load_model`,
  `score`, `unrolled_log_residual`), `src/experiment_su3.py` (the 4D pilot's),
  `src/spectra.py` (`dense_matrix`, `lanczos_low_modes`, `deflated_solve`), and
  `src/measure.py` (`topological_charge`, `CHIRALITY_2D`, `exact_u1_plaquette`). The July
  Standard-Model modules are in `src/sm/`. No benchmark imports another
  (`tests/test_layout.py`); only `exam_pipeline.py` runs the others, and
  `test_sampler_checks.py` tests that script's own chain. Behaviour unchanged: the merged
  `train` gives bitwise the same weights as both old versions (checked against the 12-10
  commit), and the code-tour notebook reproduces every output.

- 2026-12-08, author: **Phase 1 before the code freeze**, ahead of D1's reruns.
- 2026-12-08, author: **2.1 and 2.2 before the exam** (2D string tension; the two-flavour
  Schwinger model with dynamical fermions, which also settles row 8). 2.3, 2.4 after
  12 Jan.
- Open: Phase 1.5 (coarse grid) before the exam only if Phase 1 finishes early.
- 2026-12-09, author: Phase 3 added in full, implementation starts now.
