# 2026-08-02 — delta brief: Rayat, Li & Chern, "Gauge-Equivariant Graph Neural Networks for Lattice Gauge Theories"

Status: open. No code change proposed here. This brief fixes what the paper
does, what it does not do, and which of our claims it invalidates.

**Paper:** arXiv:2604.20797, Ali Rayat, Yaohang Li, Gia-Wei Chern (submitted
2026-04-22). Read in full from the arXiv HTML; numbers below are theirs.

## Why it matters to us

Their thesis sentence is ours: gauge-equivariant message passing where
information transport along links *is* parallel transport, extending equivariant
learning from global to local symmetry. Four months old. Any framing of this
repo that leads with "message passing = parallel transport" as the novelty is
now dead, and the report intro needs to cite them rather than assert it.

The good news, established below: **the overlap is architectural, not
scientific.** They learn a map from configurations to observables. We use the
same algebra to *implement exact operators* and then sample from them. Neither
result subsumes the other.

## What they actually do

Supervised regression, in every one of their three experiments. Ground truth
comes from Monte Carlo (pure gauge) or exact diagonalization (matter,
dynamics); the metric is MSE and R^2 against that label.

| task | system | target | result |
|------|--------|--------|--------|
| structure learning | SU(3), 3+1D, Wilson action | total action S, local topological charge density q_i | MSE 8.96 / R^2 0.994; q_i MSE 1.26e-7 / R^2 0.99 |
| structure-property | SU(2), 20x20 2D | ground-state E, local density n_i | E MSE 6.71e-8 / R^2 0.973; n MSE 2.89e-5 / R^2 0.976 |
| structure-property | SU(3), 20x20 2D | same | E MSE 1.62e-8 / R^2 0.994; n MSE 3.26e-5 / R^2 0.953 |
| dynamics | SU(2) quantum link model | covariant force F_ij = -Im Tr[sigma U_ij rho_ij] | MSE 1.57e-4 / R^2 0.97 |

Their gauge-matter Hamiltonian is `H = sum_<ij> psi^dag_i U_ij psi_j + h.c.` —
a hopping model, staggered-free, no Wilson term, no chirality. The dynamics task
is semiclassical evolution of a quantum link model, i.e. the Hamiltonian
formulation, not Euclidean path-integral sampling.

Baselines: exact diagonalization only. They do **not** compare against another
ML architecture — no L-CNN, no flow. So their numbers say "the architecture can
fit these labels", not "it beats X".

## Their architecture, precisely

Node and edge features are both **matrix-valued** and carry different
representations:

- node `V_i -> g_i V_i g_i^dag` (adjoint)
- edge `E_ij -> g_i E_ij g_j^dag` (bi-fundamental, same law as a link)

Node update aggregates three covariant terms — channel mixing `W1[V_i]`, a local
bilinear `W2[V_i V_i]`, and transported neighbours `sum_j W3[E_ij V_j E_ji]`.
Edge update mirrors it with a minimal-coupling term
`W2~[E_ij V_j + V_i E_ij]` and a bilinear dressing `W3~[V_i E_ij V_j]`.

Activation is scalar gating: `V^(l+1) = sigma(Re Tr[Norm(X)] + b) * Norm(X)`,
where Norm is a per-channel Frobenius normalization. An invariant scalar
modulates a covariant matrix — the nonlinearity never touches matrix elements
directly.

Initialization: node features from untraced plaquettes adjacent to the site,
edge features from the links themselves. Invariant readout: an MLP over
`Re Tr[V]`, `Re Tr[E_plaq]`, and `Re Tr[P]` with `P` the Polyakov loop, which is
how global/topological information enters.

## The delta

**Feature content.** Their node features are matrices in the adjoint, seeded
from plaquettes — a repackaging of the gauge field, with no matter field
anywhere in the features. Our node features are physical matter fields:
fundamental-representation vectors `phi -> g phi` (quark, lepton, Higgs), with
per-species hypercharge gates (`QuarkGaugeConv`/`LeptonGaugeConv`/
`HiggsGaugeConv`, `src/standard_model.py:19-95`). Their construction cannot
express a fundamental-rep fermion; ours cannot express an adjoint feature. These
are different function classes, not two versions of one.

**Learned vs. exact.** Their `W` matrices are trained. In our physics-first
direction (Phase 4, decided 2026-07-31) nothing is trained: the message-passing
operator *is* the Wilson-Dirac operator, and the sampled state is the gauge
field. Consequences —

- they have no sampler and no error bars; we have exact HMC with Metropolis and
  autocorrelation-inflated jackknife (`src/hmc.py`, `src/measure.py`);
- they validate against labels, we validate against exact solutions (2D U(1)
  I1/I0 across beta, SU(2) strong-coupling `<P> = 0.1257(30)` vs `beta/4`,
  area-law `sigma = 0.833(140)` vs `0.860`);
- their errors are generalization errors, ours are statistical. Not comparable
  quantities.

**Shared activation, and neither of us invented it.** Their scalar gating is the
same trick as our `ModReLU` (`src/models.py:34-48`): compute an invariant
magnitude, gate the covariant object by it. Ours acts on the norm of a complex
group-vector, theirs on `Re Tr` of a matrix. *Correction to an earlier draft of
this brief:* this is not convergent design. It is L-CNN's L-Act layer,
`W -> g(U,W) W` with `g` gauge-invariant, published in 2020 with
`g = ReLU(Re Tr[W])` as the worked example. Credit goes to Favoni et al. — see
`2026-08-03-lcnn-architecture-line.md`.

**Where they are ahead of us.**

- 3+1D SU(3). We are still 2D/3D; 4D is an open roadmap item.
- Polyakov loops as an explicit topological input channel.
- Hamiltonian/quantum-link formulation and real-time dynamics, which we do not
  touch at all.

**Where we are ahead of them.**

- The gauge group. SU(3)xSU(2)xU(1) with a Higgs doublet and per-species
  hypercharge is not in their paper and, as far as this brief could establish,
  not in the ML-for-lattice literature at all.
- Dynamical fermions with a Wilson term, g5-hermiticity, and pseudofermion CG
  forces inside HMC — as opposed to a hopping Hamiltonian with exact
  diagonalization ground truth on 20x20.
- An exact sampler. This is the whole point of the physics-first direction and
  they have no equivalent.

## Consequences for the roadmap

1. **Reposition, don't retreat.** The claim to defend is not "message passing is
   parallel transport" but "the *entire* SM gauge group in one heterogeneous
   graph, with exact HMC sampling and validated observables". *Done 2026-08-03:*
   `report/report.typ` now has a rewritten introduction, a Related Work section
   covering this paper, the L-CNN line, flow-based sampling and learned
   preconditioners, and a `report/refs.bib` bibliography; the stale SGLD
   sampling section was replaced with the manifold-HMC description.
2. **4D SU(3) moves up in priority.** It is already Phase 4/validation-milestone
   work; their 3+1D result makes staying in 2D harder to defend.
3. **Polyakov loop: we should have one, and currently do not.** Flagged while
   checking this — `calculate_polyakov_loop` (`src/measure.py:447`) averages
   `Re Tr U` over single forward links in direction 1. The layout indexing is
   right; the physics is not. A single link's trace is not gauge invariant under
   `U -> G_dst U G_src^dag`; the Polyakov loop is the ordered product of links
   around the full temporal cycle. Verified on 4x4 2D SU(3) with a random gauge
   transformation:

   | quantity | before | after |
   |----------|--------|-------|
   | `calculate_polyakov_loop` | 0.38212 | 0.12122 |
   | ordered cycle product | -0.0249846056 | -0.0249844883 |

   The function is unreferenced by any benchmark or test, so nothing we have
   published depends on it, but it is wrong as written and must be fixed before
   it is used as an order parameter — which is exactly the role it plays in
   their readout.
4. **Their limitations are ours too, and are worth quoting.** They report that
   trajectory-level errors accumulate in long-time dynamics while statistical
   properties stay accurate, and that topological charge does not come out
   quantized without smoothing. Both are the standard failure mode of learned
   surrogates and both are arguments for the physics-first choice.

## Not resolved here

Whether their bilinear dressing `V_i E_ij V_j` buys expressivity we would want
if we ever reintroduce learned terms (e.g. a trivializing map on top of HMC). It
is the same mechanism L-CNNs use to build arbitrary Wilson loops from local
operations, so if we go there it should be evaluated against the L-CNN
formulation, not this paper.
