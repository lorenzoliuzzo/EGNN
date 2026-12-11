import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from benchmarks.training_variants import unrolled_log_residual  # noqa: E402
from src.dirac import pcg  # noqa: E402


def spd(n: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(n, n, dtype=torch.complex128, generator=gen)
    return a @ a.mH + 0.1 * torch.eye(n, dtype=torch.complex128)


def test_unrolled_residual_matches_pcg_history():
    a = spd(12, 0)
    m = torch.diag(1 / torch.diagonal(a).real).to(torch.complex128)
    b = torch.randn(12, dtype=torch.complex128, generator=torch.Generator().manual_seed(1))
    _, _, history = pcg(lambda v: a @ v, b, lambda v: m @ v, rtol=1e-14, max_iter=6,
                        allow_unconverged=True)
    for k in (1, 3, 6):
        got = unrolled_log_residual(lambda v: a @ v, lambda v: m @ v, b, k).item()
        assert got == pytest.approx(np.log(history[k - 1]), abs=1e-9)


def test_unrolled_residual_is_differentiable_in_m():
    a = spd(8, 2)
    scale = torch.ones(8, dtype=torch.float64, requires_grad=True)
    b = torch.randn(8, dtype=torch.complex128, generator=torch.Generator().manual_seed(3))
    loss = unrolled_log_residual(lambda v: a @ v, lambda v: scale * v, b, 3)
    loss.backward()
    assert scale.grad is not None and torch.isfinite(scale.grad).all()
    assert scale.grad.abs().sum() > 0


def test_lanczos_finds_the_lowest_eigenvalues():
    from benchmarks.finetune_deflated import lanczos_low_modes

    a = spd(60, 7)
    values, vectors = lanczos_low_modes(lambda v: (a @ v.reshape(-1)).reshape(v.shape),
                                        (15, 1, 4), 4, 60)
    exact = torch.linalg.eigvalsh(a)[:4]
    assert torch.allclose(values, exact, rtol=1e-8)
    for lam, vec in zip(values, vectors):
        v = vec.reshape(-1)
        assert ((a @ v) - lam * v).norm() < 1e-6 * lam
