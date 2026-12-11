# A network that cannot bias the physics — voice-over script

Each `## sNN` section is one scene (`video/scenes/sNN_*.py`). Every plain paragraph is one
spoken beat, which the scene wraps in `with self.beat():`; lines starting with `>` are visual
directions for the animator and are never spoken. `{key}` and `{key:spec}` are numbers from
`results/numbers.json`. Pace: about 150 words a minute. A ` | ` inside a paragraph is a cue: the
scene's next visual starts on the words after it (`self.cue()`), and each segment is one
subtitle; a voice-over reader ignores the marks. The voice carries meaning, the screen carries
numbers (VIDEO_STYLE_GUIDE.md).

## s00 title

> Title card "A network that cannot bias the physics", subtitle "gauge-equivariant message passing for lattice gauge theory". A 5×5 lattice of dots fades in beneath it; its links draw themselves.

Can a neural network make an exact physics simulation faster, | without making it any less exact? | This video builds one answer, for lattice gauge theory.

> Five cards: "1 · a theory on a graph", "2 · an exact sampler", "3 · where the time goes", "4 · a network that cannot bias it", "5 · what it buys".

Here is the plan. | First, we put a gauge theory on a graph, so that a message between neighbours is a parallel transport. | Then we check that the sampler built on it is exact. | We find where it spends its time, | we place a network exactly there, where it can save time but cannot change the answer, | and we measure what it buys.

## s01 lattice

> A 5×5 grid of sites; then arrows on every link; one link highlighted with the label U in SU(3).

Lattice gauge theory replaces space and time with a grid. | Matter lives on the sites. | The force field lives on the links between them, | one matrix per link, an element of a group such as U(1) or SU(3).

> Every site gets a small dial (an arrow in a circle); the dials turn independently by random angles.

Why matrices? | Each site carries its own internal frame, | and nothing in nature says which frame is the right one. | A gauge transformation turns the frame of every site independently, | and the physics must not change.

> Two neighbouring sites in accent; a value ψ at the right one travels along the link to the left one, rotating as it goes; label "message = U ψ".

So a value at one site cannot be compared with a value at its neighbour directly. | It first has to be carried across, | turned by the link it travels along. | That is parallel transport, | and it is exactly what a graph neural network does when it sends a message along an edge.

## s02 invariance

> One square, four links drawn as arrows, each with a small angle dial (U(1): a link is an angle). A live counter below: "angle around the square = …".

Watch what survives a gauge transformation. | Here are four links around a square, in U(1), where every link is just an angle. | Now turn the frame at every corner at random. | Every link changes. | But going once around the loop, the turns cancel in pairs, | and the total angle around the square stays exactly the same.

> The square is labelled "plaquette"; the Wilson action appears as tex, a sum over plaquettes.

That closed loop is called a plaquette, | and the Wilson action is a sum over all of them. | So the action, and every observable built from closed loops, is gauge invariant by construction.

## s03 continuum

> The path integral as tex, "⟨O⟩ = 1/Z ∫ DU O[U] e^(−S[U])". Below it a row of small lattices with random link colours, the sampled configurations, each tagged with its weight; then a tag "finite, and gauge symmetry stays exact".

Why put the theory on a grid at all? | In imaginary time, a quantum field theory becomes a problem in statistics: | every configuration of the field has a probability, proportional to e to the minus S, | and averaging over sampled configurations gives any observable. | The grid makes that average finite, | and it is the one cut-off that keeps the gauge symmetry exact.

> One link of length a, labelled "U = e^(i a g A)"; then a plaquette with its area a² shaded, labelled "U_P = e^(i a² g F)"; then tex "1 − cos θ_P ≈ a⁴ g² F² / 2" and "S → 1/4 ∫ F²"; a tag "a → 0: the continuum limit".

And how does the continuum come back? | A link is the phase the field builds up along one step of length a. | Around a plaquette, those phases add up to the field strength times the area enclosed. | Expand the Wilson action for a small spacing, | and it becomes Maxwell's action for the field. | Shrinking the spacing toward zero, with the physics held fixed, is the continuum limit.

## s04 sampler

> Phase space (field, momentum): nested level curves of the energy; a trajectory of leapfrog dots runs along one, then a small check mark: "accept with min(1, e^(-ΔH))".

To sample configurations we use Hybrid Monte Carlo. | Every link gets a random momentum, | the whole lattice follows a short trajectory of Hamiltonian dynamics, | and a final accept or reject test corrects whatever error the integrator made.

> Axes ⟨plaquette⟩ against β with the exact curve I1/I0; the HMC point at β = 1 with its error bar; a tag with the largest deviation over the scan.

That last test is what makes the sampler exact, for any step size. | We can check it. | In two dimensions, the average plaquette of U(1) is known exactly, | and the sampler lands on the exact curve within its error bars, | across the whole range of couplings.

> Two result cards side by side. Left, "SU(2), 3D, β = 0.5": the measured plaquette against the strong-coupling value β/4. Right, "electroweak, SU(2)×U(1) + Higgs": photon mass 0, ρ, and M_W/M_Z against cos θ_W.

The same graph carries other gauge groups. | In three-dimensional SU(2) at strong coupling, the plaquette sits on the leading analytic value. | Switch on the Higgs field in the electroweak sector, | and the photon stays massless, | while the W and Z bosons get masses in exactly the ratio the Standard Model predicts.

## s05 quarks

> Axes: the energy of a free massless quark against its momentum p a from −π to π. The naive lattice curve |sin p a| in muted grey vanishes at p = 0 and again at the edges: two dots, the quark and its copy. Then the Wilson curve in accent: still zero at p = 0, lifted to 2r at the edges.

Quarks need more care. | Put them on the grid naively, and every quark comes with copies, | the doublers: two per direction, four in two dimensions, sixteen in four. | Wilson's fix adds a term that gives every copy a mass of order one over the spacing, | so the copies disappear in the continuum limit.

> A number line of the bare mass m0 with 0 marked; the critical mass m_c to its left in accent; then one dot per configuration at its own critical masses (results/topology_low_modes.json, L = 8), and a tag "zero modes counted by the topological charge Q".

The price is chiral symmetry. | Without it, nothing protects the quark mass, | and the point where the quark becomes massless moves away from zero, to a negative critical mass. | Near it, the Dirac matrix is almost singular. | In fact each configuration has its own critical mass, | where its Dirac matrix has an exact zero mode, | and the number of those modes is fixed by its topology: how many whole units of flux thread the lattice.

## s06 cost

> Axes: CG iterations against the bare mass, which decreases to the right. Curves for L = 8, 16, 32 are drawn one after the other in the report's colours.

So put the quarks into the sampler. | Every step of the trajectory then has to solve a large linear system, the Dirac equation, | and the standard tool is conjugate gradient. | Here is how many iterations it needs, | as the quark mass is lowered toward its critical value.

> The L = 32 curve rises steeply; a bracket shows its growth from the first to the last mass.

On a small lattice the cost barely moves. | On a lattice of 32 by 32 sites it grows {cg.L32.growth:.0f} times. | The solver, not the gauge field, is where the time goes.

> The iteration plot fades; new axes: the condition number κ of D†D against m0 on a log axis, L = 8 and 16 (measured by dense eigensolves). Then tex "κ = λ_max / λ_min", the largest κ at L = 16, and tex "iterations ∝ sqrt(κ)".

Why does it slow down? | The pace of conjugate gradient is set by the condition number, the ratio of the largest to the smallest eigenvalue of the matrix. | As the mass approaches its critical value, the smallest eigenvalue heads to zero. | At L = 16 the condition number already reaches {cg.L16.m-0.20.cond_max:sig2}, | and the iteration count grows like its square root.

## s07 preconditioner

> A site x with its stencil: straight paths of length one and two in accent, corner paths curving to the diagonal sites. Then tex "(K ψ)(x) = sum_p W_p U_p (x) ψ(x + p)".

So that is where we put the network. | It is built from the same parallel transports: | each layer collects values from nearby sites, | carries each one back along its path, | and mixes them with learned weights.

> tex "M = K K^dagger" with a tag "positive definite for any weights"; then tex "M D^dagger D x = M b" with "same solution, fewer steps".

From the network K we build the preconditioner M = K K†, | which is positive definite for any weights. | Conjugate gradient with M still converges to the exact solution, | only in fewer steps if M is good.

> The loss as tex "cal(L) = || M A v - v ||^2"; a random vector v drawn as noise on the grid, passed through A then M and compared to itself. Then three tags: "4 layers × 8 channels: reach of 4 sites", "trained at L = 8 on 20 configurations", the parameter count and training time.

How does it learn? | We feed it a random vector, | apply the Dirac operator and then the preconditioner, | and penalise how far the result lands from where it started. | A perfect M would bring every vector back exactly, | so training needs no solutions at all. | Four layers of eight channels let each site see four sites away, | and one model trains in about {lp.train_seconds:.0f} seconds, on small 8 by 8 lattices only.

> The HMC loop as boxes (momenta, leapfrog, accept) with the solve under the leapfrog and the network box feeding it; a dashed "never enters" line between the network and the accept box.

And here is why it cannot bias the physics. | The network sits inside the solver. | The accept or reject test never sees it. | So a bad network makes the simulation slow, | never wrong.

## s08 network

> A site x and its four neighbours, each with a small value; the neighbours' values travel in along their links (U_p), each passes a small box W_p, and they add at x. Then one layer as tex.

Let us open the network up. | One layer works on a few fields over the lattice, its channels. | At every site, it takes the site's own value and its four neighbours', | carries each one in along its link, | multiplies it by a learned four-by-four matrix, | and adds them up.

> Two tags beside the formula: "W acts on spin", "U acts on the gauge index"; then "turn the frames: every term turns like ψ(x)" in accent.

The weights act on spin, | the links act on the gauge index, | so turning the frames turns every term the same way, | and the layer is gauge equivariant, whatever it has learned.

> Eight boxes in a row, "1 → 4", six "4 → 4", "4 → 1", with ψ in and Kψ out; below them a diamond of sites around x grows by one ring per layer.

Eight of these layers are stacked: | one field in, four channels inside, one field out. | Each layer reaches one link further, | so the output at a site depends on everything within eight links of it.

> Tags: "no nonlinearity: K is a matrix", "nonlinear in the links: products along paths"; then tex "K ≈ D^(-1) ⇒ M = K K^† ≈ (D^† D)^(-1)" and the tag "a learned, short hopping expansion".

There is no nonlinearity, on purpose: | conjugate gradient needs the preconditioner to be a fixed matrix. | Yet the network depends on the links in a nonlinear way, through their products along every path. | In effect it learns a short version of the hopping expansion of the inverse Dirac operator, | and M = K K† then approximates the inverse of the matrix conjugate gradient has to solve.

## s09 results

> Axes: iterations against m0 at L = 32, median over 10 held-out configurations: plain CG in muted grey, the learned M in accent; a double arrow and the gain at the lightest mass; a tag "never seen in training".

So, does it work? | Here is plain conjugate gradient again, on 32 by 32 lattices the network never saw. | And here is the same solve, with the learned preconditioner. | At the lightest mass it needs {lp.L32.m-0.20.transport.gain:.1f} times fewer iterations, | averaged over ten held-out configurations.

> One row per lattice size, 8 to 64, with the gain at the lightest mass, in the L colours; then the gain at the heaviest mass.

It was trained only on 8 by 8 lattices, where the gain is {lp.L8.m-0.20.transport.gain:.1f}-fold. | At 16 by 16 it is {lp.L16.m-0.20.transport.gain:.1f}-fold, | and at 32 by 32, {lp.L32.m-0.20.transport.gain:.1f}-fold. | At 64 by 64, where plain conjugate gradient needs {lp.L64.m-0.20.cg.iters_median:.0f} iterations, it is {lp.L64.m-0.20.transport.gain:.1f}-fold: the same weights work on lattices sixty-four times larger. | Away from the critical mass the gain grows to {lp.L32.m+0.20.transport.gain:.1f}-fold.

## s10 symmetry

> Bars at L = 32 and m0 = 0.2: the gain over CG of each model on the configurations as trained (solid) and after a random gauge rotation (hatched); a line at 1, "plain CG". First the equivariant network's pair.

Now the test that makes the symmetry matter. | Take the same configurations and turn every site's frame at random. | Nothing physical changes, and plain conjugate gradient needs as many steps, give or take one from rounding. | Nor does the transport network notice: | its gain is the same, to the last iteration.

> The plain CNN's pair appears, both bars just under the line at 1.

Now take the transports out. | The same layers become a plain convolutional network, | and trained on the same configurations, it does no better than no preconditioner at all. | Monte Carlo leaves every configuration in a random gauge, so to a CNN the links are noise.

> The gauge-fixed CNN's pair: the solid bar above 1, the hatched one below.

We can help it, by fixing the gauge first | and setting as many links as possible to one. | In that gauge the CNN finds a small gain, {lp.L32.m+0.20.cnn_fixed.gain:.1f}-fold. | Rotate the frames, and it drops to {lp.L32.m+0.20.rot.cnn_fixed.gain:.1f}, slower than plain conjugate gradient. | The CNN learned one gauge. The transport network learned the physics.

## s11 limits

> Three lines of a table: the residual every solve reaches, the largest difference from the plain CG solution and from its pseudofermion action, and the equivariance violation of K.

And the answer never changes. | Every solve stops at the same residual, one part in a hundred million. | The learned solutions agree with plain conjugate gradient to the same precision, | and the network is gauge equivariant to the last digit a computer can hold.

> Three caveat cards: "gain smallest near m_c: reach 8 sites < slow modes", "the network was re-chosen after the first run: a sweep at one mass, tested on fresh configurations", and "against even–odd CG: fewer iterations, not yet less time".

Three honest caveats. | First, the gain is smallest where it is needed most: | near the critical mass, the slowest modes stretch across the whole lattice, farther than a network that sees eight sites can reach. | Second, this network is not the one I first planned: the first, wider and shallower, was slower than plain conjugate gradient on the clock, | so I chose a deeper one with a sweep at one mass, and tested it on fresh configurations it had never been scored on. | Third, real codes first halve the problem with a trick called even–odd preconditioning, | and against that, the network still saves iterations, but not yet time.

## s12 dynamical

> Title "inside the simulation"; a tag "12 solves per trajectory". Axes: plaquette against trajectory at m0 = −0.15; the plain-CG chain drawn in muted grey, then the learned-M chain in accent on top of it.

So far the network only solved on fixed configurations. | In a simulation with dynamical quarks, the solve sits inside the sampler itself, twelve times on every trajectory. | So here is the real test: | run the sampler twice from the same start, with the same random numbers, | once with plain conjugate gradient and once with the network.

> Tags in accent: "same accept / reject at every trajectory", "here: plaquettes agree to 10⁻¹⁰"; then two bars of CG iterations per trajectory, plain and learned, with the gain.

The two chains accept and reject exactly the same trajectories, | and at this mass their plaquettes agree to ten decimal places. | At heavier masses the tiny differences a solver leaves grow along each trajectory, because molecular dynamics is chaotic, | but every decision stays the same, and each chain stays exact. | And the network needed about {sw.m-0.15.iteration_gain:.0f} times fewer iterations to get there.

> Log-log axes: the pion mass against the PCAC quark mass at five bare masses, with error bars; the line of slope 2/3 through them in muted grey.

And the physics comes out right. | As the quarks get lighter, so does the pion, | close to the two-thirds power law predicted for this model, | though five masses cannot yet tell it apart from a square root.

## s13 answer

> The lattice from s01 returns. Rows: "built from the theory's own transports", "inside the solver, outside the accept test", the measured gain and time saving in accent, "dynamical HMC: the same decision at every trajectory" in accent, then "next: a coarse grid that reaches the slow modes" and "next: beat even–odd on the clock".

So, can a network speed up an exact simulation without making it less exact? | Built from the theory's own parallel transports, | and placed inside the solver, outside the accept test, | it cut the iterations up to {lp.L32.m+0.20.transport.gain:.0f}-fold on lattices it never saw, and on a CPU the solve takes {lp.cpu.L32.m+0.20.time_gain:.0f} times less time than plain conjugate gradient. | Inside a full simulation with quarks, it took the same decision at every single trajectory. | What comes next is a coarse grid that reaches the slow modes near the critical mass, | and beating even–odd preconditioning on the clock.
