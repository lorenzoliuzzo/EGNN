import torch

from src.dirac import WilsonDiracOperator, normal_operator, pcg
from src.lattice import create_lattice
from src.preconditioner import (
    LearnedPreconditioner,
    TransportConv,
    axial_gauge,
    background,
    gauge_transform,
    preconditioner_loss,
)

SHAPE = (4, 4)
N = SHAPE[0] * SHAPE[1]


def random_u1_links(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    edge_index, edge_dirs, is_fwd, partner = create_lattice(SHAPE)
    torch.manual_seed(seed)
    theta = 2 * torch.pi * torch.rand(edge_index.size(1), dtype=torch.float64)
    theta = torch.where(is_fwd, theta, -theta[partner])
    return torch.exp(1j * theta).view(-1, 1, 1), edge_index, edge_dirs, is_fwd


def random_model(seed: int, n_hops: int = 4) -> LearnedPreconditioner:
    torch.manual_seed(seed)
    model = LearnedPreconditioner(n_hops, channels=3, n_layers=3).to(torch.complex128)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.3 * torch.randn_like(p))
    return model


def rand_spinor(seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randn(N, 1, 4, dtype=torch.complex128)


def random_u1_gauge(seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.exp(2j * torch.pi * torch.rand(N, dtype=torch.float64)).view(N, 1, 1)


def dense(op, dim: int) -> torch.Tensor:
    eye = torch.eye(dim, dtype=torch.complex128).reshape(dim, N, 1, 4)
    return torch.stack([op(e).reshape(-1) for e in eye], dim=1)


def reference_layer(weight: torch.Tensor, ei: torch.Tensor, u: torch.Tensor,
                    psi: torch.Tensor) -> torch.Tensor:
    """Eq. (6) edge by edge: each hop block scatters U_e psi(src) into dst."""
    n_hops = ei.shape[1] // N
    paths = [psi]
    for k in range(n_hops):
        block = slice(k * N, (k + 1) * N)
        msg = torch.einsum('vij, vcjs -> vcis', u[block], psi[ei[0, block]])
        paths.append(torch.zeros_like(psi).index_add_(0, ei[1, block], msg))
    return torch.einsum('poist, pnict -> nocs', weight, torch.stack(paths))


def random_unitary_links(seed: int, n_c: int) -> tuple[torch.Tensor, torch.Tensor]:
    edge_index, _, _, _ = create_lattice(SHAPE)
    torch.manual_seed(seed)
    z = torch.randn(edge_index.size(1), n_c, n_c, dtype=torch.complex128)
    q, _ = torch.linalg.qr(z)
    return q, edge_index


def test_layer_matches_its_edge_by_edge_definition() -> None:
    for n_c, seed in ((1, 20), (2, 21)):
        u, ei = random_unitary_links(seed, n_c)
        torch.manual_seed(seed + 100)
        layer = TransportConv(3, 2, n_hops=4).to(torch.complex128)
        with torch.no_grad():
            layer.weight.add_(0.3 * torch.randn_like(layer.weight))
        psi = torch.randn(N, 3, n_c, 4, dtype=torch.complex128)
        y = torch.randn(N, 2, n_c, 4, dtype=torch.complex128)
        bg = background(ei, u)
        with torch.no_grad():
            fast = layer(psi, bg)
            back = layer.adjoint(y, bg)
        assert torch.allclose(fast, reference_layer(layer.weight, ei, u, psi), atol=1e-12)
        # the adjoint against the definition: <y, K psi> = <K^dag y, psi>
        assert torch.allclose(torch.sum(y.conj() * fast), torch.sum(back.conj() * psi),
                              atol=1e-12)


def test_background_rejects_a_node_with_two_incoming_edges_in_one_block() -> None:
    u, ei, _, _ = random_u1_links(22)
    broken = ei.clone()
    broken[1, 1] = broken[1, 0]
    try:
        background(broken, u)
    except ValueError:
        return
    raise AssertionError("background accepted a block that is not one edge per node")


def test_k_dag_is_the_adjoint_of_k() -> None:
    u, ei, _, _ = random_u1_links(0)
    bg = background(ei, u)
    model = random_model(1)
    x, y = rand_spinor(2), rand_spinor(3)
    lhs = torch.sum(y.conj() * model.K(x, bg))
    rhs = torch.sum(model.K_dag(y, bg).conj() * x)
    assert torch.allclose(lhs, rhs, rtol=1e-12)


def test_m_is_hermitian_positive_definite() -> None:
    u, ei, _, _ = random_u1_links(4)
    bg = background(ei, u)
    model = random_model(5)
    with torch.no_grad():
        m = dense(model.apply_M(bg), 4 * N)
    assert torch.allclose(m, m.mH, atol=1e-12)
    assert torch.linalg.eigvalsh(m).min() > 0


def test_transport_network_is_gauge_equivariant() -> None:
    u, ei, _, _ = random_u1_links(6)
    g = random_u1_gauge(7)
    model = random_model(8)
    psi = rand_spinor(9)
    with torch.no_grad():
        out = model.K(psi, background(ei, u))
        out_rotated = model.K(g @ psi, background(ei, gauge_transform(ei, u, g)))
    assert torch.allclose(out_rotated, g @ out, atol=1e-12)


def test_plain_cnn_is_not_gauge_equivariant() -> None:
    u, ei, _, _ = random_u1_links(6)
    g = random_u1_gauge(7)
    model = random_model(8)
    psi = rand_spinor(9)
    with torch.no_grad():
        out = model.K(psi, background(ei, u, equivariant=False))
        rotated_bg = background(ei, gauge_transform(ei, u, g), equivariant=False)
        out_rotated = model.K(g @ psi, rotated_bg)
    assert (out_rotated - g @ out).abs().max() > 0.1


def test_axial_gauge_sets_the_tree_links_to_one_and_keeps_plaquettes() -> None:
    from src.lattice import find_rectangular_loops

    u, ei, _, is_fwd = random_u1_links(16)
    fixed = gauge_transform(ei, u, axial_gauge(u, SHAPE))
    u0 = fixed[:N, 0, 0].reshape(SHAPE)
    u1 = fixed[2 * N:3 * N, 0, 0].reshape(SHAPE)
    assert torch.allclose(u1[:, :-1], torch.ones_like(u1[:, :-1]), atol=1e-12)
    assert torch.allclose(u0[:-1, 0], torch.ones_like(u0[:-1, 0]), atol=1e-12)
    plaq = find_rectangular_loops(SHAPE, ei)

    def plaquettes(links: torch.Tensor) -> torch.Tensor:
        return links[plaq, 0, 0].prod(dim=-1)

    assert torch.allclose(plaquettes(fixed), plaquettes(u), atol=1e-12)


def test_axial_gauge_is_unitary_for_single_precision_links() -> None:
    u, ei, ed, fwd = random_u1_links(17)
    u = u.to(torch.complex64).to(torch.complex128)  # how the cached ensembles are stored
    g = axial_gauge(u, SHAPE)
    assert torch.allclose(g.abs(), torch.ones_like(g.abs()), atol=1e-15)
    dirac = WilsonDiracOperator(y=0.0, bare_mass=-0.2).to(torch.complex128)
    phi = torch.zeros(N, 2, dtype=torch.complex128)
    apply_a = normal_operator(dirac, phi, ei, ed, u, fwd)
    apply_a_fixed = normal_operator(dirac, phi, ei, ed, gauge_transform(ei, u, g), fwd)
    b = rand_spinor(18)
    assert torch.allclose(apply_a_fixed(g @ b), g @ apply_a(b), atol=1e-12)


def test_pcg_with_any_learned_m_reaches_the_cg_solution() -> None:
    u, ei, ed, fwd = random_u1_links(10)
    dirac = WilsonDiracOperator(y=0.0, bare_mass=0.1).to(torch.complex128)
    phi = torch.zeros(N, 2, dtype=torch.complex128)
    apply_a = normal_operator(dirac, phi, ei, ed, u, fwd)
    b = rand_spinor(11)
    model = random_model(12)
    with torch.no_grad():
        x_cg, _, _ = pcg(apply_a, b, rtol=1e-12)
        x_pcg, _, _ = pcg(apply_a, b, apply_M=model.apply_M(background(ei, u)), rtol=1e-12)
    assert torch.linalg.vector_norm(x_pcg - x_cg) / torch.linalg.vector_norm(x_cg) < 1e-9


def test_training_lowers_the_loss_and_the_iteration_count() -> None:
    u, ei, ed, fwd = random_u1_links(13)
    dirac = WilsonDiracOperator(y=0.0, bare_mass=0.1).to(torch.complex128)
    phi = torch.zeros(N, 2, dtype=torch.complex128)
    apply_a = normal_operator(dirac, phi, ei, ed, u, fwd)
    bg = background(ei, u)
    torch.manual_seed(14)
    model = LearnedPreconditioner(4, channels=2, n_layers=2, init_scale=0.5).to(torch.complex128)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    v = torch.randn(N, 1, 4, dtype=torch.complex128)
    with torch.no_grad():
        first = preconditioner_loss(model, bg, v, apply_a(v)).item()
    for _ in range(150):
        v = torch.randn(N, 1, 4, dtype=torch.complex128)
        loss = preconditioner_loss(model, bg, v, apply_a(v))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first
    b = rand_spinor(15)
    with torch.no_grad():
        _, n_cg, _ = pcg(apply_a, b, rtol=1e-8)
        _, n_pcg, _ = pcg(apply_a, b, apply_M=model.apply_M(bg), rtol=1e-8)
    assert n_pcg < n_cg
