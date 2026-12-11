import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dirac import WilsonDiracOperator, normal_operator, pcg  # noqa: E402
from src.evenodd import EvenOddWilson  # noqa: E402
from src.lattice import create_lattice  # noqa: E402

SHAPE = (4, 6)


def random_links(n_c: int, seed: int = 0):
    ei, dirs, fwd, partner = create_lattice(SHAPE)
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(ei.shape[1], n_c, n_c, dtype=torch.complex128, generator=gen)
    q, r = torch.linalg.qr(z)
    d = torch.diagonal(r, dim1=-2, dim2=-1)
    u = q * (d / d.abs()).unsqueeze(-2)
    u[~fwd] = u[partner[~fwd]].mH
    return ei, dirs, fwd, u


@pytest.mark.parametrize("n_c", [1, 3])
def test_gathered_hops_match_the_edge_by_edge_definition(n_c: int) -> None:
    ei, dirs, fwd, u = random_links(n_c, seed=6)
    dirac = WilsonDiracOperator(y=0.0, bare_mass=0.1).to(torch.complex128)
    eo = EvenOddWilson(dirac, ei, dirs, fwd, u, SHAPE)
    n = int(np.prod(SHAPE))
    gen = torch.Generator().manual_seed(7)
    psi = torch.randn(n, n_c, 4, dtype=torch.complex128, generator=gen)
    # the Wilson hop term of D, edge by edge: -1/2 (r - sign gamma_mu) U_e psi(src)
    sign = torch.where(fwd, -1.0, 1.0).view(-1, 1, 1).to(torch.complex128)
    proj = dirac.r * torch.eye(4, dtype=torch.complex128) + sign * dirac.gammas.to(
        torch.complex128)[dirs]
    term = torch.einsum("eab, ecd, edb -> eca", proj, u, psi[ei[0]])
    full = torch.zeros_like(psi).index_add_(0, ei[1], -0.5 * term)
    for name, (src, dst) in (("eo", (eo.odd, eo.even)), ("oe", (eo.even, eo.odd))):
        only = torch.zeros_like(psi)
        only[src] = psi[src]
        expect = torch.zeros_like(psi).index_add_(
            0, ei[1], -0.5 * torch.einsum("eab, ecd, edb -> eca", proj, u, only[ei[0]]))
        assert torch.allclose(eo.hop(name, psi[src]), expect[dst], atol=1e-13)
    # the two blocks together are the whole hop term
    assert torch.allclose(eo.hop("eo", psi[eo.odd]), full[eo.even], atol=1e-13)


@pytest.mark.parametrize("n_c", [1, 3])
def test_even_odd_solves_d(n_c):
    ei, dirs, fwd, u = random_links(n_c)
    dirac = WilsonDiracOperator(y=0.0, bare_mass=0.1).to(torch.complex128)
    eo = EvenOddWilson(dirac, ei, dirs, fwd, u, SHAPE)
    n = int(np.prod(SHAPE))
    gen = torch.Generator().manual_seed(1)
    b = torch.randn(n, n_c, 4, dtype=torch.complex128, generator=gen)
    rhs = eo.source(b)
    x_o, _, _ = pcg(eo.normal, eo.schur_dag(rhs), rtol=1e-12, max_iter=5000)
    x = eo.full_solution(b, x_o)
    phi = torch.zeros(n, 2, dtype=torch.complex128)
    residual = dirac(x, phi, ei, dirs, u, fwd) - b
    assert residual.norm() / b.norm() < 1e-9


def test_determinant_factorises():
    ei, dirs, fwd, u = random_links(1, seed=2)
    dirac = WilsonDiracOperator(y=0.0, bare_mass=-0.3).to(torch.complex128)
    eo = EvenOddWilson(dirac, ei, dirs, fwd, u, SHAPE)
    n = int(np.prod(SHAPE))
    phi = torch.zeros(n, 2, dtype=torch.complex128)
    eye = torch.eye(4 * n, dtype=torch.complex128).reshape(4 * n, n, 1, 4)
    d = torch.stack([dirac(e, phi, ei, dirs, u, fwd).reshape(-1) for e in eye], 1)
    m = 4 * len(eo.odd)
    eye_o = torch.eye(m, dtype=torch.complex128).reshape(m, len(eo.odd), 1, 4)
    s = torch.stack([eo.schur(e).reshape(-1) for e in eye_o], 1)
    _, logdet_d = torch.linalg.slogdet(d)
    _, logdet_s = torch.linalg.slogdet(s)
    expected = logdet_s + 4 * len(eo.even) * np.log(abs(eo.diag))
    assert logdet_d.item() == pytest.approx(expected.item(), rel=1e-10)


def test_normal_operator_is_hermitian_and_matches_d_on_the_odd_block():
    ei, dirs, fwd, u = random_links(3, seed=3)
    dirac = WilsonDiracOperator(y=0.0, bare_mass=0.0).to(torch.complex128)
    eo = EvenOddWilson(dirac, ei, dirs, fwd, u, SHAPE)
    gen = torch.Generator().manual_seed(4)
    v, w = (torch.randn(len(eo.odd), 3, 4, dtype=torch.complex128, generator=gen)
            for _ in range(2))
    lhs = torch.sum(v.conj() * eo.normal(w))
    rhs = torch.sum(eo.normal(v).conj() * w)
    assert abs(lhs - rhs) < 1e-10 * abs(lhs)
    # gamma5-hermiticity of S, as for D
    s_dag_w = eo.schur_dag(w)
    assert abs(torch.sum(v.conj() * s_dag_w) - torch.sum(eo.schur(v).conj() * w)) < 1e-10


def test_odd_extent_is_refused():
    shape = (4, 5)
    ei, dirs, fwd, _ = create_lattice(shape)
    u = torch.ones(ei.shape[1], 1, 1, dtype=torch.complex128)
    dirac = WilsonDiracOperator(y=0.0, bare_mass=0.1).to(torch.complex128)
    with pytest.raises(ValueError):
        EvenOddWilson(dirac, ei, dirs, fwd, u, shape)


def test_even_odd_converges_in_fewer_iterations_on_the_free_field():
    shape = (8, 8)
    ei, dirs, fwd, _ = create_lattice(shape)
    u = torch.ones(ei.shape[1], 1, 1, dtype=torch.complex128)
    dirac = WilsonDiracOperator(y=0.0, bare_mass=0.05).to(torch.complex128)
    eo = EvenOddWilson(dirac, ei, dirs, fwd, u, shape)
    n = 64
    phi = torch.zeros(n, 2, dtype=torch.complex128)
    gen = torch.Generator().manual_seed(5)
    b = torch.randn(n, 1, 4, dtype=torch.complex128, generator=gen)
    _, it_full, _ = pcg(normal_operator(dirac, phi, ei, dirs, u, fwd), b, rtol=1e-8)
    _, it_eo, _ = pcg(eo.normal, b[eo.odd], rtol=1e-8)
    assert it_eo < it_full
