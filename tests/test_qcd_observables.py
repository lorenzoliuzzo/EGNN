import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dirac import WilsonDiracOperator  # noqa: E402
from src.lattice import create_lattice  # noqa: E402
from src.measure import cosh_effective_mass, pion_timeslice_correlator  # noqa: E402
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
    c, _ = pion_timeslice_correlator(dirac, u, ei, dirs, fwd, shape)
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
    c, _ = pion_timeslice_correlator(dirac, u, ei, dirs, fwd, shape)
    c_rot, _ = pion_timeslice_correlator(dirac, u_rot, ei, dirs, fwd, shape)
    assert np.allclose(c, c_rot, rtol=1e-8)
