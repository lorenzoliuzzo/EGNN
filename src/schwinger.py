"""HMC for the two-flavour Schwinger model: U(1) links with the fermion determinant.

The 4 x 4 Wilson operator of src.dirac in two dimensions is two copies of the
two-component one: the taste projector P = (1 + i g3 g4) / 2 commutes with D and with g5,
and both of its blocks have the same real determinant. det(D^dag D) over all four spin
components would therefore be four flavours; pseudofermions kept in the range of P give
det(D_P^dag D_P) = det(D_2)^2, two.

Exactness. Every solve runs in double precision from x0 = 0 to a relative residual
`rtol`, so the molecular dynamics is reversible to that accuracy and the accept/reject
step corrects the integration error. A preconditioner, if given, changes how each solve
converges and nothing else: the same seed gives the same chain with or without it, to
solver tolerance."""
import time
from collections.abc import Callable

import torch

from src.dirac import WilsonDiracOperator, g5_spin_last, normal_operator, pcg
from src.hmc import HMC, StandardModelHMC
from src.lattice import create_lattice

MAX_ITER = 20000
Preconditioner = Callable[[torch.Tensor], Callable[[torch.Tensor], torch.Tensor]]


class SchwingerHMC(StandardModelHMC):
    """`preconditioner` maps the full links to an apply_m for PCG on D^dag D."""

    def __init__(self, lattice_shape: tuple[int, ...], beta: float, m0: float,
                 eps: float = 0.1, n_leapfrog: int = 10,
                 preconditioner: Preconditioner | None = None, rtol: float = 1e-10):
        super().__init__(lattice_shape=lattice_shape, groups={"u1": 1}, betas={"u1": beta},
                         eps=eps, n_leapfrog=n_leapfrog)
        num_nodes = self.edge_index.max().item() + 1
        self.dirac = WilsonDiracOperator(y=0.0, bare_mass=m0).to(torch.complex128)
        g = self.dirac.gammas
        self.taste = 0.5 * (torch.eye(4, dtype=torch.complex128) + 1j * g[2] @ g[3])
        self.pf = torch.zeros(num_nodes, 1, 4, dtype=torch.complex128)
        self._no_higgs = torch.zeros(num_nodes, 2, dtype=torch.complex128)
        self.preconditioner = preconditioner
        self.rtol = rtol
        # solver iterations of every solve in the current trajectory, and per trajectory
        self.solves: list[int] = []
        self.iterations: list[int] = []
        self.seconds: list[float] = []
        partner_map = create_lattice(lattice_shape)[3]
        links = {"u1": self.hmc.links["u1"].to(torch.complex128)}
        self.hmc = HMC(links, {}, self._action_with_fermions, {"u1": False}, self.is_fwd,
                       partner_map, eps=eps, n_leapfrog=n_leapfrog)

    def solve(self, u: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """(D^dag D)^-1 b on the full links u."""
        apply_a = normal_operator(self.dirac, self._no_higgs, self.edge_index, self.edge_dirs,
                                  u, self.is_fwd)
        apply_m = self.preconditioner(u) if self.preconditioner is not None else None
        x, n_iter, _ = pcg(apply_a, b, apply_m, rtol=self.rtol, max_iter=MAX_ITER)
        if n_iter == MAX_ITER:
            raise RuntimeError(f"solve did not reach {self.rtol} in {MAX_ITER} iterations: "
                               "the chain would no longer be exact")
        self.solves.append(n_iter)
        return x

    def _action_with_fermions(self, fulls: dict, scalars: dict) -> torch.Tensor:
        u = fulls["u1"]
        with torch.no_grad():
            x = self.solve(u.detach(), self.pf)
        # with x held fixed, -|D x|^2 has the gradient of pf^dag (D^dag D)^-1 pf; the
        # detached copy removes its value, which the exact pf^dag x replaces
        dx = self.dirac(x, self._no_higgs, self.edge_index, self.edge_dirs, u, self.is_fwd)
        surrogate = -torch.sum(dx.abs() ** 2)
        fermion = torch.sum(self.pf.conj() * x).real
        return self.wilson["u1"](u) + surrogate - surrogate.detach() + fermion

    @torch.no_grad()
    def refresh_pseudofermions(self, eta: torch.Tensor | None = None) -> None:
        """pf = D^dag P eta with eta ~ CN(0, 1), so that S_pf = |P eta|^2 at the refresh."""
        if eta is None:
            eta = torch.randn_like(self.pf)
        eta = torch.einsum("ab, vcb -> vca", self.taste, eta)
        u = self.hmc.u_full(self.hmc.links["u1"])
        d_eta = self.dirac(g5_spin_last(self.dirac.g5, eta), self._no_higgs, self.edge_index,
                           self.edge_dirs, u, self.is_fwd)
        self.pf.copy_(g5_spin_last(self.dirac.g5, d_eta))

    def trajectory(self) -> tuple[bool, float]:
        start = time.perf_counter()
        self.solves = []
        self.refresh_pseudofermions()
        accept, dh = self.hmc.trajectory()
        self.iterations.append(sum(self.solves))
        self.seconds.append(time.perf_counter() - start)
        return accept, dh
