# 2026-08-03 — prior art: flow-based sampling, and what it says about `src/main.py`

Status: open. Third companion to `2026-08-02-gauge-equivariant-gnn-prior-art.md`
and `2026-08-03-lcnn-architecture-line.md`. Motivated by the open Phase 4 item
"decide the fate of the flow pipeline".

## The program

The MIT/DeepMind line is the largest sustained applied effort in ML-for-lattice.
Gauge-equivariant normalizing flows were introduced for 2D U(1)
(Kanwar et al., PRL 125, 121601, 2020) and extended to SU(N)
(Boyda et al., PRD 103, 074504, 2021), then to dynamical fermions via
pseudofermions (arXiv:2207.08945), to arbitrary space-time dimension
(arXiv:2305.02402), and to use on production ensembles (arXiv:2404.11674).

The pitch is specific: a flow samples independently, so it does not suffer
critical slowing down or topological freezing the way a Markov chain does. The
exactness argument is also specific — the flow is *not* trusted on its own.
Because `q(phi)` is tractable, the samples are corrected by an
independence Metropolis step or by reweighting with `w = p/q`, which is what
makes the resulting ensemble asymptotically exact regardless of how bad the
model is. Model quality shows up as efficiency, not as bias.

## The scaling verdict (arXiv:2211.07541)

This is the paper to read if we only read one, because it is the field auditing
itself. Its abstract's own summary: demonstrations so far "have been at the
scale of toy models", cost-scaling laws are of limited use for flows, and
"scalability must be assessed experimentally".

The one hard analytic result: for a **fixed local flow transferred to a larger
volume without retraining**, when `L >> xi` the ESS integral factorizes over
decorrelated subvolumes, giving

```
ESS(V) = ESS(V_0)^(V/V_0)
```

i.e. model quality decays *exponentially* in volume. Demonstrated on the
Schwinger model at beta = 2 for volumes 8^2 through 24^2, trained at L = 8 and
volume-transferred, at three fermion masses including the pure-gauge limit
kappa = 0.

They are careful about what this does and does not mean. It bites in the
thermodynamic limit `L/xi -> inf`, not in the continuum limit at fixed `L/xi`,
and production QCD sits at `M_pi L ~ 4-10`, so it is not a barrier in principle.
It applies only to fixed models transferred without retraining. But the
practical reading stands: quality does not come free with volume.

Four other findings worth carrying:

- **There is no "fully trained" model.** Model-quality scaling cannot be
  quantified for an architecture independently of the training protocol; the
  stopping condition is part of the scaling law. Different optimizers and
  initializations give different functional forms for the same architecture.
- **Best scaling is not best performance.** In their Fig. 6, the architecture
  with one of the *worst* ESS scaling behaviours gives the best sampling
  performance, because its low per-sample cost more than compensates. Only
  ESS-per-second at the parameters of interest matters.
- **Brute force saturates.** Increasing model size within a fixed architecture
  class gives diminishing returns under a fixed training protocol.
- **Physics beats parameters.** Their words, on their Fig. 8: the
  physics-informed modification "is far more successful at improving model
  quality than simply increasing the model size".

That last point is, from the outside, the strongest available argument for the
direction this repo already chose.

## Delta against this repo

Our flow pipeline is a different object from theirs and should not be described
as an instance of it.

**Different variable.** They flow the *gauge field* — the sampled state is `U`,
and the flow is a map on the group manifold. We flow the *matter fields* on
fixed gauge ensembles: `src/main.py` loads pre-generated `u_dict` links from
disk and pushes matter fields `z_dict` through `SM_HeteroGNN`
(`src/models.py:100`), with the links held constant. The Wilson terms are
constants w.r.t. the model and are correctly excluded from the backward pass
(`src/main.py:151-153`). So the pipeline could at best learn a conditional
distribution of matter given gauge, not a gauge-field sampler.

**No correction step.** The whole exactness argument above rests on Metropolis
or reweighting with `w = p/q`. There is none anywhere in `src/main.py`. Whatever
the trained flow produces is biased by however far `q` is from `p`, with no
diagnostic that would reveal it.

**The objective needs checking before any run is trusted.** In the reverse-KL
objective the entropy and action terms must carry the same weight; the
minimizer is only the target distribution if they do. In `src/main.py:117` the
entropy term is `loss_flow = -log_det / total_dof` with `total_dof = sum(
species_dims) * V * hidden_dim` — a per-degree-of-freedom mean — while the
action terms (`covariant_kinetic_loss`, `higgs_potential_loss`,
`src/actions.py:109-125`) are `torch.mean(...)` over sites/edges of quantities
already summed over channel and group indices, and are *accumulated over
species* in the loop at `src/main.py:127`. The two are therefore normalized on
different denominators, off by a factor of order `hidden_dim` times the species
count. If that is right, the entropy term is suppressed and the objective is
mode-seeking — a vacuum finder, not a sampler. **Not confirmed by a run**; it is
a code reading and it needs a small numerical check (e.g. train on a toy
Gaussian target where the correct answer is known) before being called a defect.

**Two smaller things in the same block.** `scaler.scale(loss).backward()` sits
*inside* the `with autocast(...)` context (`src/main.py:111-155`); PyTorch's
guidance is that backward passes should run outside autocast. And AMP with
complex tensors is unvalidated, which the roadmap already flags.

## Recommendation for the Phase 4 open item

Retire the flow pipeline as a training target, or demote it to an explicitly
labelled side experiment with the caveats above written down. The reasoning is
not that flows do not work — they demonstrably do, with reweighting, at toy
scale — but that:

1. our version lacks the accept/reject step that is the entire basis of the
   method's correctness;
2. it flows the wrong variable to be a gauge sampler at all;
3. its objective is suspect and its numerics (AMP + complex) are unvalidated;
4. the field's own scaling audit concludes that physics-informed structure beats
   model capacity — and we already have an exact sampler that costs nothing to
   trust.

If we ever want a learned component with a defensible correctness story, the
Lehner-Wettig preconditioner route in the companion brief is a much better bet:
it cannot bias the ensemble by construction.

## Which figures this taints

Checked: `generate_sm_report` (`src/plotting.py:189`) is called from exactly one
place, `src/main.py:195`. Everything it writes is therefore flow-pipeline
output, reproducible only by a training run and not by any `benchmarks/` script:

| plot | source | tainted? |
|------|--------|----------|
| `plots/training_dynamics.png` | flow training history | yes |
| `plots/matter_spatial.png` | flow output `out_dict` | yes |
| `plots/higgs_phase.png` | flow output `out_dict` | yes |
| `plots/gauge_topology.png` | dataset links `u_dict` | no — inputs, not model output |

The `CLAUDE.md` contract is that every plotted number is reproducible by a
script in `benchmarks/`. Three of these are not. They either need a benchmark
driver or they should not be cited.

No number in `plans/` or `report/` traces to a flow run — the roadmap's
validation milestones are all HMC benchmarks, and the report quotes no flow
results.

## Open question

The toy-target check on the objective normalization described above. Small,
cheap, and it either clears `src/main.py` or condemns it.

## Update 2026-12-08: answered, and the pipeline rebuilt

The old `src/main.py` failed the check on four counts, so the pipeline was replaced
rather than patched:

- `EquivariantScalingFlow` returned `2G·Σs` as its log-det although `s` depended on
  the input it scaled. A random 6-site check gave −3.890 where the autograd Jacobian
  gives −5.261, and its own test compared the formula with itself.
- The actions were scored on the output of a Wilson-Dirac layer and ModReLU, which are
  not part of the flow (ModReLU is not invertible), so `q` was unknown for what was scored.
- The means-versus-sums mismatch above, and backward inside `autocast` with complex numbers.
- There was no correction step.

Now each species has a `ConditionalMatterFlow` (`src/models.py`), a stack of affine
couplings on alternating checkerboard colours. The shift is the parallel transport of the
frozen neighbours, and the scale is a function of the shift's gauge-invariant norm, so
the layer is exactly gauge covariant with a triangular Jacobian. `matter_action`
(`src/actions.py`) is a sum over the lattice. `sample_and_score` (`src/main.py`) draws
fresh base samples and minimises the reverse KL `log q + S`. It logs the ESS and
reweighted observables, and runs without AMP. The framing is now explicit: matter
given the stored links, not a joint gauge sampler.

The toy check is `test_reweighting_recovers_an_exact_gaussian_expectation` in
`tests/test_models.py`. On a covariant Gaussian target with `⟨Σ|φ|²⟩ = tr M⁻¹`, an
untrained flow reweights to the exact value within 1σ, and its unweighted samples are
33σ off. On a 4×4 SU(2) toy, 600 training steps took ESS/N from 0.001 to 0.51, and the
reweighted estimate came out 9.305 ± 0.059 against an exact 9.321.

The L=8 4D run is not done: `data/L8_4D` is not generated in this checkout, and nothing
from the flow is cited yet.
