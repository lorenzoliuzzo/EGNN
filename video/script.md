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

> Four cards in a row: "1 · a theory on a graph", "2 · an exact sampler", "3 · where the time goes", "4 · a network that cannot bias it".

Here is the plan. | First, we put a gauge theory on a graph, so that a message between neighbours is a parallel transport. | Then we check that the sampler built on it is exact. | We find where it spends its time, | and we place a network exactly there, where it can save time but cannot change the answer.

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

## s03 sampler

> Phase space (field, momentum): nested level curves of the energy; a trajectory of leapfrog dots runs along one, then a small check mark: "accept with min(1, e^(-ΔH))".

To sample configurations we use Hybrid Monte Carlo. | Every link gets a random momentum, | the whole lattice follows a short trajectory of Hamiltonian dynamics, | and a final accept or reject test corrects whatever error the integrator made.

> Axes ⟨plaquette⟩ against β with the exact curve I1/I0; the HMC point at β = 1 with its error bar; a tag with the largest deviation over the scan.

That last test is what makes the sampler exact, for any step size. | We can check it. | In two dimensions, the average plaquette of U(1) is known exactly, | and the sampler lands on the exact curve within its error bars, | across the whole range of couplings.

## s04 cost

> Axes: CG iterations against the bare mass, which decreases to the right. Curves for L = 8, 16, 32 are drawn one after the other in the report's colours.

Now add quarks. | Every step of the trajectory then has to solve a large linear system, the Dirac equation, | and the standard tool is conjugate gradient. | Here is how many iterations it needs, | as the quark mass is lowered toward its critical value.

> The L = 32 curve rises steeply; a bracket shows its growth from the first to the last mass.

On a small lattice the cost barely moves. | On a lattice of 32 by 32 sites it grows {cg.L32.growth:.0f} times. | The solver, not the gauge field, is where the time goes.

## s05 preconditioner

> A site x with its stencil: straight paths of length one and two in accent, corner paths curving to the diagonal sites. Then tex "(K ψ)(x) = sum_p W_p U_p (x) ψ(x + p)".

So that is where we put the network. | It is built from the same parallel transports: | each layer collects values from nearby sites, | carries each one back along its path, | and mixes them with learned weights.

> tex "M = K K^dagger" with a tag "positive definite for any weights"; then tex "M D^dagger D x = M b" with "same solution, fewer steps".

From the network K we build the preconditioner M = K K†, | which is positive definite for any weights. | Conjugate gradient with M still converges to the exact solution, | only in fewer steps if M is good.

> The HMC loop as boxes (momenta, leapfrog, accept) with the solve under the leapfrog and the network box feeding it; a dashed "never enters" line between the network and the accept box.

And here is why it cannot bias the physics. | The network sits inside the solver. | The accept or reject test never sees it. | So a bad network makes the simulation slow, | never wrong.

## s06 next

> Four cards appear one by one, each with a claim, its pass condition and its date: row 5 "fewer iterations toward m_c", row 6 "survives gauge rotation, a plain CNN does not", row 7 "trained at L = 8, works at L = 32", row 8 "ensemble unchanged".

What remains is to measure it, | with each test and its pass condition fixed in advance. | Does the network cut the iterations near the critical mass? | Does it keep working on gauge-rotated configurations, where a plain network fails? | Trained on a small lattice, does it transfer to larger ones? | And is the sampled ensemble unchanged?

## s07 answer

> The lattice from s01 returns, with the network box and a check mark on "exact". The final line: "built from the theory, placed where it cannot do harm".

So, can a network speed up an exact simulation without making it less exact? | Built from the theory's own parallel transports, | and placed inside the solver, outside the accept test, | it can only change the speed. | Whether it does change the speed is the measurement that comes next.
