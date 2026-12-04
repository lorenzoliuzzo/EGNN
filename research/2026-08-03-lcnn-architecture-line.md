# 2026-08-03 — prior art: the L-CNN line and its descendants

Status: open. Companion to `2026-08-02-gauge-equivariant-gnn-prior-art.md`. Read
from the arXiv PDFs; all numbers below are the authors'.

Three papers, one lineage: the layer algebra that every gauge-equivariant
architecture since 2020 is a variation on, and the two most applied things built
with it.

## 1. L-CNNs — Favoni, Ipp, Müller, Schuh (PRL 128, 032003; arXiv:2012.12901)

The reference architecture. Worth reading in full; it is six pages and it
defines the vocabulary.

State is a tuple `(U, W)`: non-locally transforming links `U_x,mu -> Omega_x
U_x,mu Omega^dag_x+mu`, and locally transforming matrix-valued channels
`W_x,i in C^{Nc x Nc}` with `W_x,i -> Omega_x W_x,i Omega^dag_x`. The layers:

| layer | operation |
|-------|-----------|
| Plaq | seed `W` with the untraced plaquettes `U_x,munu` |
| Poly | seed `W` with Polyakov loops `L_x,mu = prod_k U_x+k mu, mu` |
| L-Conv | `W_x,i -> sum_{j,mu,k} omega_{i j mu k} U_{x,k mu} W_{x+k mu,j} U^dag_{x,k mu}` |
| L-Bilin | `W_x,i -> sum_{j,k} alpha_{i j k} W_x,j W'_x,k` |
| L-Act | `W_x,i -> g_{x,i}(U,W) W_x,i`, `g` any gauge-invariant scalar |
| L-Exp | `U_x,mu -> E_x,mu U_x,mu`, `E = exp(i sum_i beta_{mu,i} [W_x,i]_ah)` |
| Trace | `T_x,i = Tr[W_x,i]` — the invariant readout |

Two details that are easy to miss and that matter to us:

- **L-Conv transports only along the coordinate axes.** Not because of
  convenience: on a lattice the shortest path between two sites is not unique,
  so an off-axis kernel would be path-dependent and therefore ill-defined. Our
  `GaugeTransportConv` (`src/models.py:79`) is nearest-neighbour along axes, so
  we are inside the safe regime, but this is the reason why, and it is a
  constraint on any future dilated/long-range variant.
- **L-Exp is our HMC link update.** `E = exp(i sum beta [W]_ah)` acting as
  `U -> E U` is structurally identical to `evolve_links`, `U <- exp(i eps pi) U`
  (`src/hmc.py:49`), with the Lie-algebra momentum replaced by a learned
  projection of the features onto the algebra. They introduce the layer and
  explicitly say they did not use it numerically. That gap is a learned
  trivializing-map-style update sitting unexploited, and it is the natural
  interface if we ever want a learned component inside our HMC.

**Universality.** By induction (their Fig. 2): an n-tile Wilson loop is built
from an (n-1)-tile loop plus a boundary path via L-Bilin, and arbitrary
out-and-back paths to a plaquette come from repeated L-Conv after Plaq. So
L-Conv+L-Bilin generates the full contractible Wilson-loop basis; Poly adds the
non-contractible ones; together with the universality of deep CNNs this gives
universal approximation within an equivalence class of gauge connections.

**Experiments.** Supervised regression of `Re Tr[U^(mxn)]/Nc` on SU(2) data from
their own Metropolis code, 1+1D and 3+1D, against gauge-symmetry-breaking CNN
baselines. Trained on 8x8 (1+1D) and 4x8^3 (3+1D) with 1e4 training examples,
tested up to 64x64 and 8x16^3 — no retraining, because the models are also
translation equivariant. 2680 baseline models trained. Test MSE on 8x8:

| loop | CNN baseline | L-CNN |
|------|--------------|-------|
| 1x1 | 1.0e-9 | 2.2e-11 |
| 1x2 | 2.0e-3 | 2.1e-9 |
| 2x2 | 4.0e-3 | 1.1e-8 |
| 4x4 | 4.2e-3 | 1.4e-7 |

At 4x4 the baseline collapses to predicting the training mean. The failure mode
they name is instructive: non-equivariant models particularly cannot predict
negative values, which correspond to large gauge rotations.

**Scope limits they state.** SU(2) only; Poly and L-Exp introduced but not used
numerically.

## 2. Learned preconditioners — Lehner & Wettig (PRD 108, 034503; arXiv:2302.05419)

The most convincingly *applied* result in this whole literature, and the one
that does not need to beat HMC to be useful.

They build models from parallel-transport convolution layers (with global or
local weights, arbitrary paths), plus restriction/prolongation layers
implementing multigrid, and train them to precondition the Wilson-clover Dirac
operator for SU(3) on 8^3 x 16. The metric is *iteration count gain* — outer
FGMRES iterations unpreconditioned divided by preconditioned. The two-level
multigrid model reaches a gain of up to about 40. High-mode and low-mode
components are approximated by separate models, then combined.

Transfer learning works: another gauge configuration at the same or slightly
different beta, or a slightly different quark mass, needs only modest retraining
or none. They also give a communication-avoiding variant where layers do not
cross MPI subvolume boundaries, at only a slight cost in gain.

Their own caveat: 8^3 x 16 is small, and they expect larger gains at realistic
volumes.

## 3. Smearing as a network — Nagai & Tomiya (PRD 111, 074501; arXiv:2103.11965)

The reframing worth knowing: conventional stout smearing and the gradient flow
*are already* neural networks — residual networks and neural ODEs on rank-2
tensors with fixed parameters. Making those parameters trainable is the whole
idea. It is the cheapest possible entry point for a learned component, because
the baseline is a technique lattice practitioners already trust.

## Delta against this repo

**We are downstream of L-CNN's vocabulary without having used its algebra.**
Concretely:

- Their `W` (locally transforming, `Omega_x W Omega^dag_x`) is a *feature type we
  do not have*. Our node features are fundamental-representation matter fields,
  `phi -> g phi`. Rayat et al. (see the companion brief) use L-CNN's `W` as a
  graph node feature — that is the actual content of their "adjoint node
  features", and it means the two papers share a feature space that we do not
  share with either.
- We have no bilinear layer, so we cannot grow loops; we index them by hand
  (`find_rectangular_loops`, `src/lattice.py`). For fixed known observables that
  is correct and cheaper. It is only a limitation if we ever want to *discover*
  the relevant loops.
- **Correction to the companion brief.** I described our `ModReLU`
  (`src/models.py:34`) and Rayat et al.'s scalar gating as convergent design.
  They are not independent inventions: this is L-Act, defined in 2020, with
  `g(U,W) = ReLU(Re Tr[W])` given as the worked example. Ours is the vector
  analogue on `|z|`. The correct claim is that all three implement L-Act; credit
  goes to Favoni et al.

**Their tasks are not our tasks, again.** L-CNN's headline experiment is
supervised regression of a quantity we compute exactly and for free. The claim
"L-CNNs beat CNNs on Wilson loops" is a statement about architectural inductive
bias, not about lattice QCD throughput.

**Where the two lines could actually meet.** Lehner & Wettig is the template
that fits our codebase: keep the sampler exact, learn the inner solve. We
already have a CG whose cost dominates the fermionic HMC force
(`hetero_conjugate_gradient`, `src/standard_model.py:179`), and the open roadmap
item "CG tolerance vs. acceptance study" is exactly the regime where a learned
preconditioner pays. Their gain-of-40 was measured on a lattice comparable to
what we can run. This is the most credible learned component we could add
without giving up exactness — the preconditioner cannot bias the ensemble,
because it only affects how fast the solve converges, not what it converges to.

## Open questions for later

- Does the CG in `src/standard_model.py` dominate our fermionic HMC cost enough
  to make a preconditioner worth it? Not measured — the roadmap item is open.
- If we add L-Exp-style learned link updates, the accept/reject step still makes
  the sampler exact, so the risk is only wasted work. Worth a costed experiment,
  not a rewrite.
