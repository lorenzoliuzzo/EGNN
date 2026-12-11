import pytest
import torch

from src.dirac import (
    SolverNotConverged,
    WilsonDiracOperator,
    g5_spin_last,
    normal_operator,
    pcg,
)
from src.lattice import create_lattice

SHAPE = (4, 4)


def random_hpd(n: int, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    a = torch.randn(n, n, dtype=torch.complex128)
    return a @ a.mH + 0.5 * torch.eye(n, dtype=torch.complex128)


def random_u1_links(seed: int) -> tuple[torch.Tensor, ...]:
    edge_index, edge_dirs, is_fwd, partner = create_lattice(SHAPE)
    torch.manual_seed(seed)
    theta = 2 * torch.pi * torch.rand(edge_index.size(1), dtype=torch.float64)
    # a backward edge carries the inverse of its forward partner
    theta = torch.where(is_fwd, theta, -theta[partner])
    u = torch.exp(1j * theta).view(-1, 1, 1)
    return u, edge_index, edge_dirs, is_fwd


def schwinger(m0: float, seed: int) -> tuple:
    u, edge_index, edge_dirs, is_fwd = random_u1_links(seed)
    dirac = WilsonDiracOperator(y=0.0, bare_mass=m0).to(torch.complex128)
    phi = torch.zeros(u.size(0) // 4, 2, dtype=torch.complex128)
    return dirac, phi, edge_index, edge_dirs, u, is_fwd


def rand_spinor(seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randn(SHAPE[0] * SHAPE[1], 1, 4, dtype=torch.complex128)


def test_pcg_without_preconditioner_matches_dense_solve() -> None:
    a = random_hpd(30, 0)
    b = torch.randn(30, dtype=torch.complex128)
    x, n_iter, history = pcg(lambda v: a @ v, b, rtol=1e-10)
    assert torch.allclose(x, torch.linalg.solve(a, b), atol=1e-8)
    assert n_iter == len(history)
    assert history[-1] < 1e-10


def test_exact_preconditioner_converges_in_one_step() -> None:
    a = random_hpd(30, 1)
    a_inv = torch.linalg.inv(a)
    b = torch.randn(30, dtype=torch.complex128)
    _, n_iter, _ = pcg(lambda v: a @ v, b, apply_M=lambda v: a_inv @ v, rtol=1e-8)
    assert n_iter == 1


def test_iteration_count_does_not_depend_on_the_norm_of_b() -> None:
    a = random_hpd(30, 2)
    b = torch.randn(30, dtype=torch.complex128)
    _, n_small, _ = pcg(lambda v: a @ v, b, rtol=1e-8)
    # a power of two scales every iterate exactly; 1e6 would change the rounding,
    # and CG on an ill-conditioned matrix amplifies that into a different path
    _, n_large, _ = pcg(lambda v: a @ v, 2.0**20 * b, rtol=1e-8)
    assert n_small == n_large


def test_pcg_raises_when_not_converged() -> None:
    a = random_hpd(30, 3)
    b = torch.randn(30, dtype=torch.complex128)
    with pytest.raises(SolverNotConverged, match="max_iter=5"):
        pcg(lambda v: a @ v, b, rtol=1e-30, max_iter=5)


def test_pcg_truncates_on_request() -> None:
    a = random_hpd(30, 3)
    b = torch.randn(30, dtype=torch.complex128)
    _, n_iter, history = pcg(lambda v: a @ v, b, rtol=1e-30, max_iter=5,
                             allow_unconverged=True)
    assert n_iter == 5
    assert len(history) == 5


def test_2d_wilson_operator_is_gamma5_hermitian() -> None:
    # the 4-spin chiral gammas with only gamma_1, gamma_2 active: two degenerate
    # 2D flavours, and g5 still anticommutes with both
    dirac, phi, ei, ed, u, fwd = schwinger(0.1, 4)
    x, y = rand_spinor(5), rand_spinor(6)
    lhs = torch.sum(y.conj() * dirac(x, phi, ei, ed, u, fwd))
    g5 = dirac.g5
    d_g5y = dirac(g5_spin_last(g5, y), phi, ei, ed, u, fwd)
    rhs = torch.sum(g5_spin_last(g5, d_g5y).conj() * x)
    assert torch.allclose(lhs, rhs, rtol=1e-10)


def test_pcg_solves_the_2d_normal_equation() -> None:
    dirac, phi, ei, ed, u, fwd = schwinger(0.1, 7)
    apply_a = normal_operator(dirac, phi, ei, ed, u, fwd)
    b = rand_spinor(8)
    x, _, _ = pcg(apply_a, b, rtol=1e-10)
    residual = torch.linalg.vector_norm(apply_a(x) - b) / torch.linalg.vector_norm(b)
    assert residual < 1e-9
