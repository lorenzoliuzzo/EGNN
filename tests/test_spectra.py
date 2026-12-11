import torch

from src.dirac import pcg
from src.spectra import deflated_solve, dense_matrix, lanczos_low_modes

N_SITES = 15
SHAPE = (N_SITES, 1, 4)


def spd(n: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(n, n, dtype=torch.complex128, generator=gen)
    return a @ a.mH + 0.1 * torch.eye(n, dtype=torch.complex128)


def as_field_operator(a: torch.Tensor):
    return lambda v: (a @ v.reshape(-1)).reshape(v.shape)


def test_dense_matrix_reproduces_the_operator() -> None:
    a = spd(4 * N_SITES, 0)
    assert torch.allclose(dense_matrix(as_field_operator(a), N_SITES), a)


def test_lanczos_finds_the_lowest_eigenvalues() -> None:
    a = spd(4 * N_SITES, 7)
    values, vectors = lanczos_low_modes(as_field_operator(a), SHAPE, 4, 4 * N_SITES)
    exact = torch.linalg.eigvalsh(a)[:4]
    assert torch.allclose(values, exact, rtol=1e-8)
    for lam, vec in zip(values, vectors):
        v = vec.reshape(-1)
        assert ((a @ v) - lam * v).norm() < 1e-6 * lam


def test_deflation_leaves_the_solution_unchanged_and_saves_iterations() -> None:
    a = spd(4 * N_SITES, 1)
    # a spread of small eigenvalues, so CG has slow modes to remove
    lam, vec = torch.linalg.eigh(a)
    lam[:6] = torch.logspace(-4, -2, 6, dtype=torch.float64)
    a = vec @ torch.diag(lam.to(torch.complex128)) @ vec.mH
    apply_a = as_field_operator(a)
    b = torch.randn(SHAPE, dtype=torch.complex128, generator=torch.Generator().manual_seed(2))
    x_cg, n_cg, _ = pcg(apply_a, b, rtol=1e-10, max_iter=1000)
    w, low = vec[:, :6], lam[:6].to(torch.complex128)
    x, n_defl = deflated_solve(apply_a, b, w, low, None, 1e-10, 1000)
    assert ((x - x_cg).norm() / x_cg.norm()).item() < 1e-6
    assert n_defl < n_cg
