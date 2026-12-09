import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dirac import WilsonDiracOperator  # noqa: E402
from src.lattice import create_lattice  # noqa: E402
from src.measure import (  # noqa: E402
    correlated_fit,
    cosh_effective_mass,
    exact_plaquette_2d,
    pcac_mass,
    pion_timeslice_correlator,
)
from src.preconditioner import gauge_transform  # noqa: E402


def unit_links(shape: tuple[int, ...], n_c: int):
    edge_index, edge_dirs, is_fwd, _ = create_lattice(shape)
    n_edges = edge_index.shape[1]
    u = torch.eye(n_c, dtype=torch.complex128).expand(n_edges, n_c, n_c).clone()
    return edge_index, edge_dirs, is_fwd, u


def test_cosh_effective_mass_recovers_a_single_state():
    t = np.arange(16)
    c = np.cosh(0.7 * (t - 8))
    assert np.allclose(cosh_effective_mass(c), 0.7)


def test_cosh_effective_mass_marks_noise_as_nan():
    c = np.array([1.0, 2.0, 1.0])
    assert np.isnan(cosh_effective_mass(c)).all()


@pytest.mark.parametrize("m0", [0.3, 0.6])
def test_free_pion_is_two_wilson_quarks_at_rest(m0):
    # a free r = 1 Wilson quark at zero momentum falls as (1 + m0)^-t, so the pion,
    # the lightest two-quark state, has mass 2 ln(1 + m0)
    shape = (4, 32)
    ei, dirs, fwd, u = unit_links(shape, 1)
    dirac = WilsonDiracOperator(y=0.0, bare_mass=m0).to(torch.complex128)
    c, _, _ = pion_timeslice_correlator(dirac, u, ei, dirs, fwd, shape)
    m_eff = cosh_effective_mass(c)
    assert m_eff[8:12].mean() == pytest.approx(2 * np.log(1 + m0), rel=0.02)


def test_pion_correlator_is_gauge_invariant():
    shape = (4, 6)
    ei, dirs, fwd, u = unit_links(shape, 3)
    gen = torch.Generator().manual_seed(0)
    n = int(np.prod(shape))
    a = torch.randn(n, 3, 3, dtype=torch.complex128, generator=gen)
    g, _ = torch.linalg.qr(a)
    u_rot = gauge_transform(ei, u, g)
    dirac = WilsonDiracOperator(y=0.0, bare_mass=0.4).to(torch.complex128)
    c, a, _ = pion_timeslice_correlator(dirac, u, ei, dirs, fwd, shape)
    c_rot, a_rot, _ = pion_timeslice_correlator(dirac, u_rot, ei, dirs, fwd, shape)
    assert np.allclose(c, c_rot, rtol=1e-8)
    assert np.allclose(a, a_rot, atol=1e-8 * np.abs(c).max())


@pytest.mark.parametrize("m0", [0.05, 0.4])
def test_free_pcac_mass_is_exact(m0):
    # a free r = 1 Wilson quark at rest has energy E = ln(1 + m0), and the symmetric
    # derivative of the axial Ward identity gives sinh(2E) / 2, which vanishes at m0 = 0
    shape = (4, 32)
    ei, dirs, fwd, u = unit_links(shape, 1)
    dirac = WilsonDiracOperator(y=0.0, bare_mass=m0).to(torch.complex128)
    pp, ap, _ = pion_timeslice_correlator(dirac, u, ei, dirs, fwd, shape)
    expected = np.sinh(2 * np.log(1 + m0)) / 2
    assert pcac_mass(pp, ap)[8:14] == pytest.approx(expected, rel=1e-3)


def test_exact_plaquette_has_the_strong_coupling_limit():
    # to first order in beta, <Re tr U / N> = beta / (2 N^2)
    assert exact_plaquette_2d(0.01, 3) == pytest.approx(0.01 / 18, rel=1e-3)


def test_exact_plaquette_matches_a_haar_average():
    # <P> = E[P w] / E[w] over Haar-random SU(3), w = exp(beta Re tr U / 3)
    beta, n = 2.0, 200_000
    gen = torch.Generator().manual_seed(0)
    z = torch.randn(n, 3, 3, dtype=torch.complex128, generator=gen)
    q, r = torch.linalg.qr(z)
    d = torch.diagonal(r, dim1=-2, dim2=-1)
    u = q * (d / d.abs()).unsqueeze(-2)
    u = u / torch.linalg.det(u).pow(1 / 3)[:, None, None]
    p = (torch.diagonal(u, dim1=-2, dim2=-1).sum(-1).real / 3).numpy()
    w = np.exp(beta * p)
    estimate = np.sum(p * w) / np.sum(w)
    err = np.std(p * w - estimate * w) / np.mean(w) / np.sqrt(n)
    assert abs(estimate - exact_plaquette_2d(beta, 3)) < 4 * err


def test_correlated_fit_finds_a_line_and_rejects_a_curve():
    x = np.linspace(-1, 1, 6)
    cov = 0.01 ** 2 * (0.5 * np.eye(6) + 0.5)
    rng = np.random.default_rng(0)
    noise = rng.multivariate_normal(np.zeros(6), cov)
    coef, chi2, dof = correlated_fit(x, 2 * x + 1 + noise, cov, 1)
    assert coef == pytest.approx([2, 1], abs=0.05) and chi2 < 5 * dof
    _, chi2_curve, dof = correlated_fit(x, x ** 2 + noise, cov, 1)
    assert chi2_curve > 100 * dof
