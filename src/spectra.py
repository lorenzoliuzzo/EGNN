"""Spectra of the Dirac normal operator: dense matrices, Lanczos low modes, and exact
deflation of the lowest modes from a (preconditioned) CG solve."""
import numpy as np
import torch

from src.dirac import pcg


def dense_matrix(apply, n: int) -> torch.Tensor:
    eye = torch.eye(4 * n, dtype=torch.complex128)
    cols = [apply(eye[:, j].reshape(n, 1, 4)).reshape(-1) for j in range(4 * n)]
    return torch.stack(cols, dim=1)


def lanczos_low_modes(apply_a, shape: tuple[int, ...], k: int, steps: int,
                      seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """The k lowest Ritz pairs of a Hermitian operator from `steps` Lanczos iterations with
    full reorthogonalisation (the basis is small enough to keep): (values [k],
    vectors [k, *shape])."""
    n = int(np.prod(shape))
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(n, dtype=torch.complex128, generator=gen)
    q = q / q.norm()
    basis, alphas, betas = [q], [], []
    for j in range(steps):
        w = apply_a(basis[-1].reshape(shape)).reshape(-1)
        alpha = torch.vdot(basis[-1], w).real
        stack = torch.stack(basis, 1)
        w = w - stack @ (stack.conj().T @ w)
        w = w - stack @ (stack.conj().T @ w)
        alphas.append(alpha)
        beta = w.norm()
        if j == steps - 1 or beta < 1e-12:
            break
        betas.append(beta)
        basis.append(w / beta)
    m = len(alphas)
    t = torch.diag(torch.tensor(alphas, dtype=torch.float64))
    off = torch.tensor(betas[:m - 1], dtype=torch.float64)
    t = t + torch.diag(off, 1) + torch.diag(off, -1)
    values, vectors = torch.linalg.eigh(t)
    ritz = torch.stack(basis[:m], 1) @ vectors[:, :k].to(torch.complex128)
    return values[:k], ritz.T.reshape(k, *shape)


def deflated_solve(apply_a, b: torch.Tensor, w: torch.Tensor, lam: torch.Tensor,
                   apply_m, rtol: float, max_iter: int) -> tuple[torch.Tensor, int]:
    shape = b.shape
    flat = b.reshape(-1)

    def project(v: torch.Tensor) -> torch.Tensor:
        f = v.reshape(-1)
        return (f - w @ (w.conj().T @ f)).reshape(shape)

    low = (w @ ((w.conj().T @ flat) / lam)).reshape(shape)
    m = None if apply_m is None else (lambda v: project(apply_m(project(v))))
    x_perp, n_iter, _ = pcg(apply_a, project(b), apply_M=m, rtol=rtol, max_iter=max_iter)
    return low + project(x_perp), n_iter
