import math

import torch

from src.dirac import get_gamma_matrices
from src.lattice import create_lattice, find_rectangular_loops
from src.measure import CHIRALITY_2D, topological_charge
from src.preconditioner import gauge_transform

L = 6
SHAPE = (L, L)


def lattice() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    edge_index, edge_dirs, is_fwd, partner = create_lattice(SHAPE)
    return edge_index, edge_dirs, is_fwd, partner


def links_from_angles(theta_fwd: torch.Tensor) -> torch.Tensor:
    _, _, is_fwd, partner = lattice()
    theta = torch.where(is_fwd, theta_fwd, -theta_fwd[partner])
    return torch.exp(1j * theta).view(-1, 1, 1)


def random_links(seed: int) -> torch.Tensor:
    edge_index, _, _, _ = lattice()
    torch.manual_seed(seed)
    return links_from_angles(2 * torch.pi * torch.rand(edge_index.size(1), dtype=torch.float64))


def unit_flux_links() -> torch.Tensor:
    # every plaquette carries 2 pi / L^2: U_y(x, y) = exp(2 pi i x / L^2), and the x links
    # leaving the last column twist by exp(-2 pi i y / L) so the flux closes on the torus
    edge_index, edge_dirs, _, _ = lattice()
    src = edge_index[0]
    # create_lattice: direction 0 has stride L, direction 1 stride 1
    x, y = src // L, src % L
    theta = torch.where(edge_dirs == 1, 2 * torch.pi * x / L**2, torch.zeros_like(x, dtype=torch.float64))
    twist = (edge_dirs == 0) & (x == L - 1)
    theta = torch.where(twist, -2 * torch.pi * y / L, theta).to(torch.float64)
    return links_from_angles(theta)


def plaquettes() -> torch.Tensor:
    edge_index, _, _, _ = lattice()
    return find_rectangular_loops(SHAPE, edge_index)


def test_charge_is_an_integer_on_random_links():
    for seed in range(5):
        q = topological_charge(plaquettes(), random_links(seed))
        assert abs(q - round(q)) < 1e-9


def test_charge_is_gauge_invariant():
    edge_index, _, _, _ = lattice()
    u = random_links(3)
    torch.manual_seed(9)
    g = torch.exp(2j * torch.pi * torch.rand(L * L, dtype=torch.float64)).view(-1, 1, 1)
    assert math.isclose(topological_charge(plaquettes(), gauge_transform(edge_index, u, g)),
                        topological_charge(plaquettes(), u), abs_tol=1e-9)


def test_unit_flux_has_charge_one():
    u = unit_flux_links()
    q = topological_charge(plaquettes(), u)
    assert math.isclose(abs(q), 1.0, abs_tol=1e-9)


def test_trivial_links_have_no_charge():
    edge_index, _, _, _ = lattice()
    u = links_from_angles(torch.zeros(edge_index.size(1), dtype=torch.float64))
    assert topological_charge(plaquettes(), u) == 0.0


def test_2d_chirality_is_a_grading_of_the_active_gammas():
    c = torch.as_tensor(CHIRALITY_2D)
    gammas = get_gamma_matrices()[0].to(c.dtype)
    g1, g2 = gammas[0], gammas[1]
    eye = torch.eye(4, dtype=c.dtype)
    assert torch.allclose(c, c.conj().T)
    assert torch.allclose(c @ c, eye)
    assert torch.allclose(c @ g1 + g1 @ c, torch.zeros_like(c))
    assert torch.allclose(c @ g2 + g2 @ c, torch.zeros_like(c))
