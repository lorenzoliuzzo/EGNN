"""Even-odd preconditioning of the Wilson-Dirac operator, the standard classical trick.

Colour the sites by the parity of the sum of their coordinates. The Wilson hops only link
sites of opposite parity, and the diagonal is the constant a = m0 + r d, so

    D = [[a, H_eo], [H_oe, a]],   det D = a^(n_e) det S,   S = a - H_oe H_eo / a,

with S, the Schur complement on the odd sites, half the size of D. HMC with even-odd
preconditioning inverts S^dag S in place of D^dag D (the constant det of the even block
drops out), and D x = b is solved through S:

    S x_o = b_o - H_oe b_e / a,   x_e = (b_e - H_eo x_o) / a.

The hops are gathers over the edges of one parity each, so S costs the same four
half-lattice hops as D's two full ones, and iteration counts compare like for like.
S keeps D's gamma5-hermiticity, S^dag = g5 S g5, because g5 acts site by site. A
lattice with an odd extent has no consistent parity and is refused."""
import numpy as np
import torch

from src.dirac import WilsonDiracOperator, g5_spin_last


class EvenOddWilson:
    def __init__(self, dirac: WilsonDiracOperator, edge_index: torch.Tensor,
                 edge_dirs: torch.Tensor, is_fwd: torch.Tensor, u: torch.Tensor,
                 lattice_shape: tuple[int, ...]):
        if any(n % 2 for n in lattice_shape):
            raise ValueError(f"even-odd needs even extents, got {lattice_shape}")
        if dirac.y != 0:
            raise ValueError("even-odd needs a constant diagonal: no Yukawa mass")
        num_nodes = int(np.prod(lattice_shape))
        parity = torch.as_tensor(
            np.sum(np.unravel_index(np.arange(num_nodes), lattice_shape), axis=0) % 2)
        self.even = torch.nonzero(parity == 0).flatten()
        self.odd = torch.nonzero(parity == 1).flatten()
        compact = torch.empty(num_nodes, dtype=torch.long)
        compact[self.even] = torch.arange(len(self.even))
        compact[self.odd] = torch.arange(len(self.odd))
        self.num_nodes = num_nodes
        self.diag = dirac.bare_mass + dirac.r * len(lattice_shape)
        self.g5 = dirac.g5.to(u.dtype)

        sign = torch.where(is_fwd, -1.0, 1.0).view(-1, 1, 1).to(u.dtype)
        eye = torch.eye(4, dtype=u.dtype)
        projector = dirac.r * eye + sign * dirac.gammas.to(u.dtype)[edge_dirs]
        src, dst = edge_index
        self._hops = {}
        for name, from_parity in (("eo", 1), ("oe", 0)):
            # "eo": from odd sources to even destinations, the H_eo block of D
            sel = torch.nonzero(parity[src] == from_parity).flatten()
            n_out = len(self.even) if name == "eo" else len(self.odd)
            # every destination receives one edge per (direction, orientation), so the
            # edges into it form a dense [n_out, hops] table and a hop is a gather and a
            # sum over hops, with no zero-filled field to scatter into
            order = sel[torch.argsort(compact[dst[sel]], stable=True)]
            n_hops = len(order) // n_out
            if n_hops * n_out != len(order) or not torch.equal(
                    compact[dst[order]].view(n_out, n_hops),
                    torch.arange(n_out).unsqueeze(1).expand(n_out, n_hops)):
                raise ValueError("every site needs the same number of incoming hops")
            table = order.view(n_out, n_hops)
            came_from, u_in, proj_in = compact[src[table]], u[table], projector[table]
            if u.shape[-1] == 1:
                # a U(1) link is a phase: fold it into the spin projector
                proj_in, u_in = proj_in * u_in[..., 0, 0, None, None], None
            # the projectors of all hops into a site side by side, [n_out, 4, hops * 4],
            # so that summing the hops is part of one batched matrix product
            spin = proj_in.permute(0, 2, 1, 3).reshape(n_out, 4, n_hops * 4).contiguous()
            self._hops[name] = (came_from, u_in, spin)

    def hop(self, name: str, psi: torch.Tensor) -> torch.Tensor:
        came_from, u, spin = self._hops[name]
        incoming = psi[came_from]  # [n_out, hops, Nc, S]
        if u is not None:
            incoming = torch.einsum("nkcd, nkds -> nkcs", u, incoming)
        n_out, n_hops, n_c, n_s = incoming.shape
        stacked = incoming.transpose(2, 3).reshape(n_out, n_hops * n_s, n_c)
        return -0.5 * torch.bmm(spin, stacked).transpose(1, 2)

    def schur(self, psi_o: torch.Tensor) -> torch.Tensor:
        return self.diag * psi_o - self.hop("oe", self.hop("eo", psi_o)) / self.diag

    def schur_dag(self, psi_o: torch.Tensor) -> torch.Tensor:
        return g5_spin_last(self.g5, self.schur(g5_spin_last(self.g5, psi_o)))

    def normal(self, psi_o: torch.Tensor) -> torch.Tensor:
        """S^dag S, the operator even-odd HMC inverts."""
        return self.schur_dag(self.schur(psi_o))

    def source(self, b: torch.Tensor) -> torch.Tensor:
        """The odd-site right-hand side b_o - H_oe b_e / a of S x_o for D x = b."""
        return b[self.odd] - self.hop("oe", b[self.even]) / self.diag

    def full_solution(self, b: torch.Tensor, x_o: torch.Tensor) -> torch.Tensor:
        x = torch.zeros_like(b)
        x[self.odd] = x_o
        x[self.even] = (b[self.even] - self.hop("eo", x_o)) / self.diag
        return x

    def embed(self, psi_o: torch.Tensor) -> torch.Tensor:
        """An odd-site field on the whole lattice, zero on the even sites."""
        out = torch.zeros(self.num_nodes, *psi_o.shape[1:], dtype=psi_o.dtype,
                          device=psi_o.device)
        out[self.odd] = psi_o
        return out
