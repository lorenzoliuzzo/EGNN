import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.lattice import create_lattice  # noqa: E402
from src.preconditioner import (  # noqa: E402
    MassConditionedPreconditioner,
    background,
    gauge_transform,
)

SHAPE = (4, 4)


def setup(seed: int = 0):
    ei, _, fwd, partner = create_lattice(SHAPE)
    gen = torch.Generator().manual_seed(seed)
    theta = 2 * torch.pi * torch.rand(ei.shape[1], dtype=torch.float64, generator=gen)
    theta[~fwd] = -theta[partner[~fwd]]
    u = torch.exp(1j * theta).view(-1, 1, 1)
    model = MassConditionedPreconditioner(4, channels=2, n_layers=3).to(torch.complex128)
    with torch.no_grad():
        model.film.copy_(0.3 * torch.randn(model.film.shape, generator=gen))
        for layer in model.base.layers:
            layer.weight.add_(0.1 * torch.randn(layer.weight.shape, generator=gen,
                                                dtype=torch.complex128))
    return ei, u, model


def dense(apply, n: int) -> torch.Tensor:
    eye = torch.eye(4 * n, dtype=torch.complex128).reshape(4 * n, n, 1, 4)
    return torch.stack([apply(e).reshape(-1) for e in eye], 1)


@pytest.mark.parametrize("m0", [-0.3, 0.2])
def test_m_is_hermitian_positive_definite_at_every_mass(m0):
    ei, u, model = setup()
    bg = background(ei, u)
    with torch.no_grad():
        m = dense(lambda v: model.M(v, bg, m0), 16)
    assert torch.allclose(m, m.mH, atol=1e-12)
    assert torch.linalg.eigvalsh(m).min() > 0


def test_m_is_gauge_equivariant():
    ei, u, model = setup(1)
    gen = torch.Generator().manual_seed(2)
    g = torch.exp(2j * torch.pi * torch.rand(16, dtype=torch.float64, generator=gen)).view(
        16, 1, 1)
    psi = torch.randn(16, 1, 4, dtype=torch.complex128, generator=gen)
    with torch.no_grad():
        out = model.M(psi, background(ei, u), -0.1)
        rotated = model.M(g * psi, background(ei, gauge_transform(ei, u, g)), -0.1)
    assert torch.allclose(rotated, g * out, atol=1e-12)


def test_zero_film_is_the_shared_layers_scaled_by_the_free_inverse():
    ei, u, model = setup(3)
    with torch.no_grad():
        model.film.zero_()
        bg = background(ei, u)
        psi = torch.randn(16, 1, 4, dtype=torch.complex128,
                          generator=torch.Generator().manual_seed(4))
        m0 = 0.15
        assert torch.allclose(model.M(psi, bg, m0),
                              model.base.M(psi, bg) / (2 + m0) ** 2, atol=1e-12)


def test_at_mass_has_the_learned_preconditioner_interface():
    ei, u, model = setup(5)
    bg = background(ei, u)
    psi = torch.randn(16, 1, 4, dtype=torch.complex128,
                      generator=torch.Generator().manual_seed(6))
    with torch.no_grad():
        assert torch.allclose(model.at_mass(-0.2).M(psi, bg), model.M(psi, bg, -0.2))
