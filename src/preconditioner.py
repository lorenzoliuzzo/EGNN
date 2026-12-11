"""A learned, gauge-equivariant preconditioner for the Wilson-Dirac normal equation.

One TransportConv layer maps C fields to C' fields,

    psi'_o(x) = sum_p sum_i W_{p,oi} U_p(x) psi_i(x + p),

over the empty path and the one-link hops p, with W_{p,oi} a learned 4 x 4 spin matrix
and U_p(x) the link along p. W acts on spin and U on colour, so under
U_e -> G_dst U_e G_src^dag, psi -> G psi every term picks up G(x): the layer is
equivariant for any weights. There is no bias and no nonlinearity, because K must be
linear in psi for M to be a fixed matrix (a bias would also break equivariance).

A stack of L layers is a sum over all paths of at most L links, each with a learned
spin weight times its link product: a learned, truncated version of the hopping
expansion D^-1 = 1/(m0 + d r) sum_n (T / 2(m0 + d r))^n, with T the hop term of D.
M = K K^dag is Hermitian, and positive definite whenever K is invertible, which is what
preconditioned CG needs; any such M leaves the solution of A x = b unchanged."""
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class Background:
    """The one-link hops of a create_lattice graph: each (direction, orientation)
    block of edges, in node order, with the link that transports along it. A plain
    CNN is the same object with every link set to the identity.

    Every node is the destination of exactly one edge per block and the source of
    exactly one, so a hop is a gather: for each node, the node its message comes from
    and the link it crosses, precomputed once per configuration. A scatter-add into
    zeros would allocate and fill a fresh field for every hop of every layer."""
    src: torch.Tensor  # [hops, V]
    dst: torch.Tensor  # [hops, V]
    u: torch.Tensor  # [hops, V, Nc, Nc]
    came_from: torch.Tensor = field(init=False)  # [hops, V]: src of the edge into v
    u_in: torch.Tensor = field(init=False)  # [hops, V, Nc, Nc]: its link
    goes_to: torch.Tensor = field(init=False)  # [hops, V]: dst of the edge out of v
    u_out_dag: torch.Tensor = field(init=False)  # [hops, V, Nc, Nc]: its link, daggered

    def __post_init__(self) -> None:
        nodes = torch.arange(self.src.shape[1], device=self.src.device).expand_as(self.src)
        into, out_of = torch.argsort(self.dst, dim=1), torch.argsort(self.src, dim=1)
        if not (torch.equal(torch.gather(self.dst, 1, into), nodes)
                and torch.equal(torch.gather(self.src, 1, out_of), nodes)):
            raise ValueError("each node needs exactly one edge in and one out per hop block")
        rows = torch.arange(self.n_hops, device=self.src.device)[:, None]
        self.came_from = torch.gather(self.src, 1, into)
        self.u_in = self.u[rows, into]
        self.goes_to = torch.gather(self.dst, 1, out_of)
        self.u_out_dag = self.u[rows, out_of].conj().transpose(-1, -2)

    @property
    def n_hops(self) -> int:
        return self.src.shape[0]

    def hops(self, psi: torch.Tensor) -> torch.Tensor:
        # psi [V, C, Nc, S] -> [hops, V, C, Nc, S]: carry psi(src) to dst through U_e,
        # the message convention
        return _transport(self.u_in, psi[self.came_from])

    def hops_dag(self, per_hop: torch.Tensor) -> torch.Tensor:
        # per_hop [hops, V, C, Nc, S] -> [V, C, Nc, S]: the sum of the adjoint hops
        rows = torch.arange(self.n_hops, device=per_hop.device)[:, None]
        return _transport(self.u_out_dag, per_hop[rows, self.goes_to]).sum(0)


def _transport(u: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
    # u [hops, V, Nc, Nc] on the colour index of psi [hops, V, C, Nc, S]; for U(1) a
    # broadcast product, which avoids einsum's reshapes on the commonest case
    if u.shape[-1] == 1:
        return u[:, :, None] * psi
    return torch.einsum('kvij, kvcjs -> kvcis', u, psi)


def background(
    edge_index: torch.Tensor, u_full: torch.Tensor, equivariant: bool = True,
) -> Background:
    n_edges = edge_index.shape[1]
    num_nodes = int(edge_index[0].max().item()) + 1
    n_hops = n_edges // num_nodes
    u = u_full if equivariant else torch.eye(
        u_full.shape[-1], dtype=u_full.dtype, device=u_full.device).expand_as(u_full)
    return Background(src=edge_index[0].reshape(n_hops, num_nodes),
                      dst=edge_index[1].reshape(n_hops, num_nodes),
                      u=u.reshape(n_hops, num_nodes, *u_full.shape[1:]))


class TransportConv(nn.Module):
    """(K psi)(x) = sum_p W_p U_p(x) psi(x + p) over the empty path and the one-link
    hops, W_p a learned spin matrix per (path, out channel, in channel). Linear in
    psi; equivariant because W_p acts on spin and U_p on colour."""

    def __init__(self, c_in: int, c_out: int, n_hops: int, n_spin: int = 4):
        super().__init__()
        weight = 0.01 * torch.randn(1 + n_hops, c_out, c_in, n_spin, n_spin,
                                    dtype=torch.complex64)
        weight[0, :min(c_in, c_out), :min(c_in, c_out)] += torch.eye(
            n_spin, dtype=torch.complex64) * torch.eye(min(c_in, c_out)).view(
            min(c_in, c_out), min(c_in, c_out), 1, 1)
        self.weight = nn.Parameter(weight)

    def _matrix(self) -> torch.Tensor:
        # weight [p, o, i, s, t] as one matrix [(p i t), (o s)], so a layer is one GEMM
        p, o, i, s, t = self.weight.shape
        return self.weight.permute(0, 2, 4, 1, 3).reshape(p * i * t, o * s)

    def forward(self, psi: torch.Tensor, bg: Background) -> torch.Tensor:
        # out[v, o, c, s] = sum_(p, i, t) W[p, o, i, s, t] paths[p, v, i, c, t]
        paths = torch.cat([psi.unsqueeze(0), bg.hops(psi)])
        n_paths, v, c_in, n_c, n_s = paths.shape
        flat = paths.permute(1, 3, 0, 2, 4).reshape(v * n_c, n_paths * c_in * n_s)
        out = flat @ self._matrix()
        return out.reshape(v, n_c, -1, n_s).transpose(1, 2).contiguous()

    def adjoint(self, psi: torch.Tensor, bg: Background) -> torch.Tensor:
        v, c_out, n_c, n_s = psi.shape
        n_paths, c_in = self.weight.shape[0], self.weight.shape[2]
        flat = psi.transpose(1, 2).reshape(v * n_c, c_out * n_s) @ self._matrix().mH
        per_path = flat.reshape(v, n_c, n_paths, c_in, n_s).permute(2, 0, 3, 1, 4)
        return per_path[0] + bg.hops_dag(per_path[1:])


class LearnedPreconditioner(nn.Module):
    """K, a stack of transport convolutions from one field to `channels` and back,
    and M = K K^dag, Hermitian positive definite for any weights at which K is
    invertible, so PCG with M converges to A's solution whatever was learned."""

    def __init__(self, n_hops: int, channels: int = 4, n_layers: int = 3,
                 init_scale: float = 1.0):
        super().__init__()
        widths = [1] + [channels] * (n_layers - 1) + [1]
        self.layers = nn.ModuleList(
            TransportConv(a, b, n_hops) for a, b in zip(widths[:-1], widths[1:]))
        with torch.no_grad():
            self.layers[0].weight.mul_(init_scale)

    def K(self, psi: torch.Tensor, bg: Background) -> torch.Tensor:
        x = psi.unsqueeze(1)
        for layer in self.layers:
            x = layer(x, bg)
        return x.squeeze(1)

    def K_dag(self, psi: torch.Tensor, bg: Background) -> torch.Tensor:
        x = psi.unsqueeze(1)
        for layer in reversed(self.layers):
            x = layer.adjoint(x, bg)
        return x.squeeze(1)

    def M(self, psi: torch.Tensor, bg: Background) -> torch.Tensor:
        return self.K(self.K_dag(psi, bg), bg)

    def apply_M(self, bg: Background) -> Callable[[torch.Tensor], torch.Tensor]:
        return lambda v: self.M(v, bg)


class MassConditionedPreconditioner(nn.Module):
    """One K for every bare mass: the layers of LearnedPreconditioner, shared, with a real
    positive scale per layer and output channel, s(m0) = exp(a + b m0 + c m0^2), and the
    fixed factor 1 / (2 + m0), the leading term of D^-1. A real diagonal is its own
    adjoint, so M(m0) = K K^dag stays Hermitian positive definite at every mass. Shifts,
    the other half of a FiLM layer, are left out: they would make K affine, not linear."""

    def __init__(self, n_hops: int, channels: int = 4, n_layers: int = 3):
        super().__init__()
        self.base = LearnedPreconditioner(n_hops, channels, n_layers)
        self._widths = [layer.weight.shape[1] for layer in self.base.layers]
        self.film = nn.Parameter(torch.zeros(3, sum(self._widths)))

    def scales(self, m0: float) -> list[torch.Tensor]:
        # the real part: Module.to(complex) casts the scales to complex as well, and a
        # complex diagonal is no longer its own adjoint
        film = self.film.real
        coef = film[0] + film[1] * m0 + film[2] * m0 ** 2
        return list(torch.split(torch.exp(coef), self._widths))

    def K(self, psi: torch.Tensor, bg: Background, m0: float) -> torch.Tensor:
        x = psi.unsqueeze(1)
        for layer, s in zip(self.base.layers, self.scales(m0)):
            x = layer(x, bg) * s.view(1, -1, 1, 1)
        return x.squeeze(1) / (2 + m0)

    def K_dag(self, psi: torch.Tensor, bg: Background, m0: float) -> torch.Tensor:
        x = psi.unsqueeze(1) / (2 + m0)
        for layer, s in zip(reversed(self.base.layers), reversed(self.scales(m0))):
            x = layer.adjoint(x * s.view(1, -1, 1, 1), bg)
        return x.squeeze(1)

    def M(self, psi: torch.Tensor, bg: Background, m0: float) -> torch.Tensor:
        return self.K(self.K_dag(psi, bg, m0), bg, m0)

    def at_mass(self, m0: float) -> "AtMass":
        return AtMass(self, m0)


class AtMass:
    """A MassConditionedPreconditioner fixed at one mass, with the M(psi, bg) of
    LearnedPreconditioner, so the solvers and benchmarks take either."""

    def __init__(self, model: MassConditionedPreconditioner, m0: float):
        self.model = model
        self.m0 = m0

    def M(self, psi: torch.Tensor, bg: Background) -> torch.Tensor:
        return self.model.M(psi, bg, self.m0)


def preconditioner_loss(
    model: LearnedPreconditioner, bg: Background, v: torch.Tensor, a_v: torch.Tensor,
) -> torch.Tensor:
    # || M A v - v ||^2 / ||v||^2: zero iff M = A^-1 on the span of the probes
    r = model.M(a_v, bg) - v
    return (r.abs() ** 2).sum() / (v.abs() ** 2).sum()


def axial_gauge(u_full: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """The U(1) gauge rotation to the maximal-tree axial gauge on create_lattice's layout:
    U_1(x) = 1 except where direction 1 wraps, and U_0 = 1 on the column x_1 = 0 except
    where it wraps. What is left on the other links is the gauge-invariant content."""
    num_nodes = shape[0] * shape[1]
    u0 = u_full[:num_nodes, 0, 0].reshape(shape)
    u1 = u_full[2 * num_nodes:3 * num_nodes, 0, 0].reshape(shape)
    one = torch.ones(1, dtype=u_full.dtype, device=u_full.device)
    # g(x + e_d) = g(x) U_d(x)^*, so that U'_d(x) = g(x + e_d) U_d(x) g(x)^* = 1
    column = torch.cumprod(torch.cat([one, u0[:-1, 0].conj()]), dim=0)
    rows = torch.cumprod(torch.cat([one.expand(shape[0], 1), u1[:, :-1].conj()], dim=1), dim=1)
    g = column[:, None] * rows
    # links stored in single precision are unit only to ~1e-7, and the products of up to 2L
    # of them drift off the circle; a g off U(1) makes G A G^dag a different operator
    return (g / g.abs()).reshape(num_nodes, 1, 1)


def gauge_transform(
    edge_index: torch.Tensor, u_full: torch.Tensor, g: torch.Tensor,
) -> torch.Tensor:
    # U'_e = G_dst U_e G_src^dag, the transport convention of the whole codebase
    src, dst = edge_index
    return g[dst] @ u_full @ g[src].conj().transpose(-1, -2)
