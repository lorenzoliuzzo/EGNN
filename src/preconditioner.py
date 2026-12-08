from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class Background:
    """The one-link hops of a create_lattice graph: each (direction, orientation)
    block of edges, in node order, with the link that transports along it. A plain
    CNN is the same object with every link set to the identity."""
    src: torch.Tensor  # [hops, V]
    dst: torch.Tensor  # [hops, V]
    u: torch.Tensor  # [hops, V, Nc, Nc]

    @property
    def n_hops(self) -> int:
        return self.src.shape[0]

    def hop(self, k: int, psi: torch.Tensor) -> torch.Tensor:
        # psi [N, C, Nc, S]: carry psi(src) to dst through U_e, the message convention
        out = torch.zeros_like(psi)
        msg = torch.einsum('vij, vcjs -> vcis', self.u[k], psi[self.src[k]])
        return out.index_add_(0, self.dst[k], msg)

    def hop_dag(self, k: int, psi: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(psi)
        msg = torch.einsum('vji, vcjs -> vcis', self.u[k].conj(), psi[self.dst[k]])
        return out.index_add_(0, self.src[k], msg)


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

    def forward(self, psi: torch.Tensor, bg: Background) -> torch.Tensor:
        paths = torch.stack([psi] + [bg.hop(k, psi) for k in range(bg.n_hops)])
        return torch.einsum('poist, pnict -> nocs', self.weight, paths)

    def adjoint(self, psi: torch.Tensor, bg: Background) -> torch.Tensor:
        per_path = torch.einsum('poist, nocs -> pnict', self.weight.conj(), psi)
        out = per_path[0]
        for k in range(bg.n_hops):
            out = out + bg.hop_dag(k, per_path[k + 1])
        return out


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
