#set text(size: 11pt)
#set page(margin: 1in, numbering: "1")
#set heading(numbering: "1.1")

#align(center)[
  #block(text(weight: "bold", 2em)[Simulation of $"SU"(N)$ Gauge Theories via Equivariant GNNs and Normalizing Flows])
  #v(1em)
  #text(style: "italic")[Updated Mathematical and Physical Technical Report]
]

= Introduction
This report describes a computational framework for lattice gauge theory in which message passing on a graph *is* parallel transport. Lattice sites are nodes, gauge links live on edges, matter fields live on nodes, and every physics operator — the Wilson-Dirac operator, the covariant Laplacian, the Wilson plaquette action — is expressed as a gauge-equivariant graph operation. The gauge group is the full Standard Model structure $G = "SU"(3) times "SU"(2) times U(1)$, with a Higgs doublet and per-species hypercharge assignments.

The organising principle is *physics first*: the message-passing operators are not learned approximations to physics, they are the discretised operators themselves. Nothing in the sampling path is trained. The sampled state is the gauge field, and it is sampled by Hamiltonian (Hybrid) Monte Carlo @duane1987 on the group manifold — Lie-algebra momenta, $U arrow.r exp(i epsilon pi) U$ updates, leapfrog integration and a Metropolis accept/reject step, which makes the ensemble an exact sample of $e^(-S)$. An earlier version of this framework used unadjusted Stochastic Gradient Langevin Dynamics; that sampler carries a finite-step-size bias and has been replaced.

What the framework has been shown to reproduce, on Hamiltonian Monte Carlo ensembles with autocorrelation-corrected jackknife errors @madras1988:

- the exact 2D $U(1)$ average plaquette $I_1(beta)\/I_0(beta)$ across $beta in [0.25, 3]$;
- the 3D $"SU"(2)$ strong-coupling limit, $chevron.l P chevron.r = 0.1257(30)$ against $beta\/4 = 0.125$ at $beta = 0.5$;
- an area-law string tension in 2D $"SU"(3)$, $sigma = 0.833(140)$ against $-ln chevron.l P chevron.r = 0.860$ at $beta = 6$;
- electroweak observables on thermalised $"SU"(2) times U(1)$+Higgs ensembles: a massless photon, $rho = 1.0026(26)$, and $M_W\/M_Z = 0.9141$ against $cos theta_W = 0.9129$.

One caveat is structural rather than numerical. The chirality-split electroweak transport combined with a Wilson term is not an exactly gauge-invariant chiral lattice theory — this is the Nielsen-Ninomiya obstruction @nielsen1981, not an implementation defect. Quantitative claims therefore rest on the vector-like sectors.

= Related Work
Equivariance with respect to a *global* symmetry group is by now standard in machine learning. Local gauge symmetry is a strictly harder setting: the group element is independent at every lattice site, so there is no single global group action to be equivariant under. The construction that resolves this — parallel transport as the elementary operation — was introduced for manifolds by Cohen et al. @cohen2019 and brought to lattice gauge theory by the lines of work below.

== Gauge-equivariant architectures
Lattice gauge equivariant convolutional neural networks (L-CNNs) @favoni2022 are the reference architecture. They carry locally transforming matrix-valued features $W_(x,i) arrow.r Omega_x W_(x,i) Omega_x^dagger$ alongside the links, transport them with an L-Conv layer, $W_(x,i) arrow.r sum_(j,mu,k) omega_(i j mu k) U_(x, k mu) W_(x + k mu, j) U_(x, k mu)^dagger$, and multiply them pairwise in a bilinear layer. Successive L-Conv+L-Bilin blocks grow Wilson loops of arbitrary shape from local operations, which together with Polyakov-loop inputs yields universal approximation within an equivalence class of gauge connections. Their nonlinearity, $W arrow.r g(U, W) W$ with $g$ a gauge-invariant scalar, is the same device as the `ModReLU` used here: an invariant magnitude gates a covariant object. On supervised regression of traced Wilson loops in 1+1D $"SU"(2)$ they beat gauge-symmetry-breaking CNN baselines by six orders of magnitude in MSE at $4 times 4$ loops ($1.4 dot 10^(-7)$ against $4.2 dot 10^(-3)$, where the baseline collapses to predicting the training mean).

A graph-native restatement appeared recently @rayat2026, with matrix-valued node features in the adjoint and edge features in the bi-fundamental, applied to supervised prediction of the action, topological charge density, ground-state energies and covariant forces. Related covariant architectures include gauge-covariant networks that reinterpret smearing and gradient flow as fixed-parameter residual networks @nagai2025.

== Flow-based sampling
The most developed applied program builds gauge-equivariant normalizing flows as a replacement for Markov-chain sampling @kanwar2020 @boyda2021, extended to dynamical fermions via pseudofermions @abbott2022pseudofermions, to arbitrary space-time dimension @abbott2023dimensions, and to production ensembles @abbott2024practical. The motivation is critical slowing down and topological freezing; the outstanding obstacle is volume scaling. For a fixed local flow transferred without retraining, the effective sample size degrades as $"ESS"(V) = "ESS"(V_0)^(V\/V_0)$ @abbott2022scaling, and the authors' own assessment is that scalability cannot be predicted from cost-scaling laws and must be measured. Notably, they report that physics-informed architectural modifications improve model quality far more than simply enlarging the model. The idea has a pre-machine-learning ancestor in trivializing maps @luscher2010.

== Learned components inside a conventional solver
Rather than replacing the sampler, gauge-equivariant networks can accelerate its inner loop. Lehner and Wettig @lehner2023 learn multigrid preconditioners for the Wilson-clover Dirac operator from parallel-transport convolution layers, reducing the outer-solver iteration count by up to a factor of about 40 on $8^3 times 16$ $"SU"(3)$ configurations, with little or no retraining across configurations or nearby quark masses. In the Hamiltonian formulation, gauge-equivariant neural-network quantum states impose the local Gauss-law constraint exactly @luo2021.

== Where this work sits
The parallel-transport primitive is shared with all of the above and is claimed here as neither novel nor exclusive. Two things distinguish this framework. First, the gauge group: the cited work is almost entirely pure $"SU"(N)$, optionally with fermions in a single sector, whereas the construction here carries $"SU"(3) times "SU"(2) times U(1)$ with a Higgs doublet and per-species hypercharge in one heterogeneous graph. Second, the role the network plays: elsewhere the network is trained, and validation is generalisation error against labels; here the operators are exact and validation is a statistical comparison against known solutions of the theory.

= Mathematical Framework

== Gauge Group Generators
The model defines the Lie algebra generators for the three components of the Standard Model. These matrices form the basis for the gauge fields $A_mu$:

- *SU(2) (Weak Interaction):* Represented by the three Pauli matrices $sigma_a$.
- *SU(3) (Strong Interaction):* Represented by the eight Gell-Mann matrices $lambda_a$.
- *U(1) (Electromagnetism/Hypercharge):* Represented by complex phase rotations.

The gauge links $U_(i j)$ are generated via the exponential map from the algebra to the group:
$ U_(i j) = exp(i sum_a alpha_a T^a) $
where $T^a$ are the generators and $alpha_a$ are the learned parameters (gauge potentials).

== Complex Activations
The core linear transformation in the `ComplexLinear` layer has been upgraded from a purely linear to an affine transformation by adding a complex bias $b = b_"re" + i b_"im"$:
$ f(z) = W z + b $
This allows the model to learn global field offsets, which is critical for identifying the specific vacuum state during symmetry breaking.

== Learnable ModReLU Activation
To handle complex-valued matter fields $phi in CC^n$, the code implements the `mod_relu` activation function:
$ "mod_relu"(z) = cases( (|z| + b) z/(|z|) & "if" |z| + b > 0, 0 & "otherwise" ) $
By making the bias $b$ a learnable parameter per channel, the network can dynamically adjust the "dead zone" magnitude where fluctuations are suppressed.


= Physics of the Architecture

== Parallel Transport and Covariant Convolution
In a gauge theory, comparing field values at different points ($phi_i$ and $phi_j$) is physically meaningless without a connection. The `SUN_GaugeConv` layer implements *Parallel Transport*. 

When a message is passed from node $j$ to node $i$, it is multiplied by the gauge link $U_(i j)$:
$ phi'_i = sum_(j in cal(N)(i)) U_(i j) phi_j $
This ensures that the output is *Gauge Equivariant*. If we perform a local gauge transformation $phi_i arrow.r g_i phi_i$, the link transforms as $U_(i j) arrow.r g_i U_(i j) g_j^dagger$, maintaining the consistency of the field interactions.

== The Action (Loss Function)
The training objective is the minimization of the Euclidean Action $S[phi, U]$, consisting of three primary terms:

+ *Potential Term ($S_V$):* Implements the "Mexican Hat" potential for Spontaneous Symmetry Breaking (SSB):
  $ S_V = lambda (sum_i |phi_i|^2 - v^2)^2 $
  This drives the field to a Vacuum Expectation Value (VEV) of $v$.
  
+ *Kinetic Term ($S_K$):* The discrete covariant derivative:
  $ S_K = kappa sum_(chevron.l i,j chevron.r) |phi_i - U_(i j) phi_j|^2 $
  This penalizes sharp variations in the field that are not aligned with the gauge field.

+ *Wilson Plaquette Action ($S_W$):* Represents the pure gauge field energy:
  $ S_W = beta sum_(square) (1 - 1/N "Re" "Tr"[U_1 U_2 U_3 U_4]) $
  where the sum is over all elementary squares (plaquettes) on the lattice.


= Sampling and Optimization

== Hamiltonian Monte Carlo on the group manifold
The sampled state is the set of forward gauge links $U$; backward links are reconstructed as $U^dagger$. Momenta conjugate to a link live in the Lie algebra — Hermitian, and traceless for $"SU"(N)$ — and are drawn as $pi = (A + A^dagger)/sqrt(2)$ with $A tilde cal(C N)(0, 1)$, which has density $exp(-"Tr"(pi^2)/2)$ and so matches the kinetic term $T = "Tr"(pi^2)/2$.

Links are updated multiplicatively so that they never leave the group:
$ U arrow.r exp(i epsilon pi) U $
Forces come from autograd. PyTorch's complex gradient of a real loss is $G = 2 partial S \/ partial U^*$, so a variation obeys $delta S = "Re"["conj"(G) delta U]$; under the update above this gives $delta S = epsilon "Tr"[pi W]$ with
$ W = i (U G^dagger - G U^dagger) \/ 2 , $
which is Hermitian, and whose traceless part is the algebra force.

Position and momentum are integrated with a leapfrog scheme, and a Metropolis accept/reject on $Delta H$ closes the trajectory. This is what makes the sampler *exact* for $e^(-S)$: the integrator's $cal(O)(epsilon^2)$ energy error is corrected by the accept/reject step rather than left as a bias, which is the defect of an unadjusted Langevin update. The step size is auto-tuned during warm-up toward a 70–85% acceptance rate and then held fixed while measurements are taken. Reversibility, the $cal(O)(epsilon^2)$ energy scaling, group preservation, and the kinetic normalisation $EE[T] = dim(frak(g))\/2$ per link are all pinned by the test suite.

== Thermalization
Chains are started cold or hot and discarded for a warm-up window before measurement. Note that the cold start is a stationary point of the Wilson force — every plaquette is the identity, so the force vanishes identically — which the step-size tuner must be allowed to escape before calibration is meaningful.

== Gauge-Equivariant Convolution with Normalization
The `SUN_GaugeConv` layer performs parallel transport of fields across edges. To prevent runaway weight scaling, a normalization step is applied after the linear transformation:
$ phi'_i = (sum U_(i j) phi_j) / (chevron.l |phi| chevron.r + epsilon) $
This ensures that the GNN learns the spatial correlations of the field without being biased by its absolute magnitude.

== Jackknife Error Estimation
For the mass gap calculation, the model employs *Jackknife Resampling*. This provides a robust estimate of statistical errors for the effective mass $m_"eff" (t)$:
$ sigma_m (t) = sqrt((N - 1) / N sum_(i=1)^N (hat(m)_i (t) - bar(m)(t))^2) $
where $hat(m)_i$ is the mass calculated from the $i$-th jackknife block. This method is essential for identifying stable mass plateaus amidst quantum noise.


= Physical Observables

== Vacuum Expectation Value (VEV)
The model tracks the average magnitude of the Higgs-like field:
$ v = chevron.l |phi| chevron.r $
A stable, non-zero VEV indicates that the $"SU"(2)$ symmetry has been successfully broken.

== Mass Gap Calculation
The mass of the scalar particle is extracted from the exponential decay of the two-point correlation function $C(t)$:
$ C(t) = chevron.l phi(0) phi(t) chevron.r tilde exp(-m t) $
The code utilizes the `fsolve` method to find the effective mass $m$ using the cosh-ratio method, which accounts for the periodic boundary conditions on a finite lattice:
$ C(t)/C(t+1) = cosh(m(t - L/2)) / cosh(m(t + 1 - L/2)) $

= Conclusion
The provided implementation bridges the gap between Deep Learning and Lattice Field Theory. By embedding the $"SU"(N)$ group structure directly into the GNN architecture, it provides a robust platform for studying phase transitions, symmetry breaking, and particle masses in a gauge-invariant manner.

#bibliography("refs.bib")