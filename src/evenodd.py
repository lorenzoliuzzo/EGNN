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
            self._hops[name] = (compact[src[sel]], compact[dst[sel]], u[sel], projector[sel],
                                len(self.even) if name == "eo" else len(self.odd))

    def hop(self, name: str, psi: torch.Tensor) -> torch.Tensor:
        src, dst, u, proj, n_out = self._hops[name]
        moved = torch.einsum("ecd, eds -> ecs", u, psi[src])
        term = torch.einsum("eab, ecb -> eca", proj, moved)
        out = torch.zeros(n_out, *psi.shape[1:], dtype=psi.dtype, device=psi.device)
        return out.index_add_(0, dst, -0.5 * term)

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
