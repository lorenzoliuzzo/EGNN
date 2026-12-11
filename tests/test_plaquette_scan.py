import sys
from pathlib import Path

import pytest
from scipy.special import iv

sys.path.insert(0, str(Path(__file__).parent.parent))

from benchmarks.hmc_plaquette_scan import exact_u1_plaquette  # noqa: E402


def test_a_single_plaquette_carries_no_flux() -> None:
    # one plaquette on a periodic 1 x 1 lattice: its angle is the total flux, an integer
    # times 2 pi, so U_p = 1; sum_n I_n(beta) = e^beta gives the same through Z
    for beta in (0.3, 1.0, 4.0):
        assert exact_u1_plaquette(beta, 1) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("beta", [0.5, 2.0, 3.0])
def test_large_volume_reaches_the_infinite_volume_plaquette(beta: float) -> None:
    assert exact_u1_plaquette(beta, 400) == pytest.approx(iv(1, beta) / iv(0, beta), abs=1e-10)


def test_finite_volume_lies_above_the_infinite_volume_value() -> None:
    # the integer-flux constraint suppresses fluctuations, so a small torus is more ordered
    beta = 3.0
    assert exact_u1_plaquette(beta, 36) > iv(1, beta) / iv(0, beta)
    assert exact_u1_plaquette(beta, 16) > exact_u1_plaquette(beta, 36)
