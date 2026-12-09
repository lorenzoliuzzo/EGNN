import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from benchmarks.su3_preconditioner import (  # noqa: E402
    DIM,
    normal_op,
    plaquette,
    random_su3,
    random_vector,
)
from src.hmc import StandardModelHMC  # noqa: E402
from src.preconditioner import LearnedPreconditioner, background, gauge_transform  # noqa: E402

L = 3
N = L ** DIM


@pytest.fixture(scope="module")
def smc() -> StandardModelHMC:
    return StandardModelHMC(lattice_shape=(L,) * DIM, groups={"su3": 3}, betas={"su3": 6.0})


def random_links(smc: StandardModelHMC, seed: int) -> torch.Tensor:
    # a random SU(3) matrix per forward link, its inverse on the reversed edge
    n_edges = smc.edge_index.shape[1]
    u = random_su3(n_edges, seed)
    src, dst = smc.edge_index
    key = {(s, d): e for e, (s, d) in enumerate(zip(src.tolist(), dst.tolist()))}
    for e, (s, d) in enumerate(zip(src.tolist(), dst.tolist())):
        if smc.is_fwd[e]:
            u[key[d, s]] = u[e].mH
    return u


def test_plaquette_is_one_on_unit_links(smc):
    n_edges = smc.edge_index.shape[1]
    u = torch.eye(3, dtype=torch.complex128).expand(n_edges, 3, 3).clone()
    assert plaquette(smc, u) == pytest.approx(1.0, abs=1e-12)


def test_plaquette_is_gauge_invariant_and_below_one(smc):
    u = random_links(smc, 1)
    p = plaquette(smc, u)
    assert abs(p) < 0.5
    u_rot = gauge_transform(smc.edge_index, u, random_su3(N, 2))
    assert plaquette(smc, u_rot) == pytest.approx(p, abs=1e-12)


def test_normal_operator_is_hermitian_and_gauge_covariant(smc):
    u = random_links(smc, 3)
    g = random_su3(N, 4)
    gen = torch.Generator().manual_seed(5)
    v, w = (random_vector(N, torch.complex128, gen) for _ in range(2))
    a = normal_op(smc, u, -0.5)
    assert torch.vdot(w.flatten(), a(v).flatten()).item() == pytest.approx(
        torch.vdot(a(w).flatten(), v.flatten()).item(), rel=1e-10)
    a_rot = normal_op(smc, gauge_transform(smc.edge_index, u, g), -0.5)
    assert torch.allclose(a_rot(g @ v), g @ a(v), atol=1e-10)


def test_preconditioner_is_equivariant_in_four_dimensions(smc):
    u = random_links(smc, 6)
    g = random_su3(N, 7)
    torch.manual_seed(0)
    model = LearnedPreconditioner(2 * DIM, 2, 3).to(torch.complex128)
    psi = random_vector(N, torch.complex128, torch.Generator().manual_seed(8))
    out = model.K(psi, background(smc.edge_index, u))
    out_rot = model.K(g @ psi, background(smc.edge_index, gauge_transform(smc.edge_index, u, g)))
    assert torch.allclose(out_rot, g @ out, atol=1e-10)


def test_random_su3_is_special_unitary():
    g = random_su3(5, 0)
    eye = torch.eye(3, dtype=g.dtype).expand_as(g)
    assert torch.allclose(g @ g.mH, eye, atol=1e-12)
    assert torch.allclose(torch.linalg.det(g), torch.ones(5, dtype=g.dtype), atol=1e-12)
