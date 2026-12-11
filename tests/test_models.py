import torch
from helpers import gauge_transform_links, random_su

from src.lattice import get_pbc_edge_index
from src.sm.models import (
    ConditionalMatterFlow,
    GaugeTransportConv,
    ModReLU,
    base_log_prob,
    checkerboard,
    effective_sample_size,
)


def test_gauge_transport_conv_is_equivariant() -> None:
    torch.manual_seed(0)
    ei, _ = get_pbc_edge_index(4, 2, 'cpu')
    n, E, C, G = 16, ei.size(1), 3, 2

    conv = GaugeTransportConv(C)
    psi = torch.randn(n, C, G, dtype=torch.complex64)
    h = torch.randn(E, G, G, dtype=torch.complex64)
    u = torch.matrix_exp(1j * (h + h.mH))

    out = conv(psi, ei, u)

    g = random_su(G, n, seed=4)
    psi_t = torch.einsum('nij,ncj->nci', g, psi)
    u_t = gauge_transform_links(u, g, ei)
    out_t = conv(psi_t, ei, u_t)

    # transforming the inputs must equal transforming the output: the channel
    # mixing acts only on channels, so equivariance in the group index survives
    expected = torch.einsum('nij,ncj->nci', g, out)
    assert torch.allclose(out_t, expected, atol=1e-4)


def test_gauge_transport_conv_stays_equivariant_with_trained_weights() -> None:
    # every parameter moved away from its initialisation, as training would,
    # followed by the activation: a covariant layer must stay covariant
    torch.manual_seed(1)
    ei, _ = get_pbc_edge_index(4, 2, 'cpu')
    n, E, C, G = 16, ei.size(1), 3, 2

    conv = GaugeTransportConv(C).double()
    act = ModReLU(C).double()
    with torch.no_grad():
        for p in list(conv.parameters()) + list(act.parameters()):
            p.copy_(0.5 * torch.randn_like(p))

    psi = torch.randn(n, C, G, dtype=torch.complex128)
    h = torch.randn(E, G, G, dtype=torch.complex128)
    u = torch.matrix_exp(1j * (h + h.mH))
    g = random_su(G, n, seed=5).to(torch.complex128)

    out = act(conv(psi, ei, u))
    out_t = act(conv(torch.einsum('nij,ncj->nci', g, psi), ei, gauge_transform_links(u, g, ei)))

    expected = torch.einsum('nij,ncj->nci', g, out)
    assert torch.allclose(out_t, expected, atol=1e-6)


def test_modrelu_is_gauge_invariant_in_magnitude() -> None:
    torch.manual_seed(0)
    n, C, G = 10, 3, 2
    act = ModReLU(C)
    z = torch.randn(n, C, G, dtype=torch.complex64)
    g = random_su(G, n, seed=1)
    z_t = torch.einsum('nij,ncj->nci', g, z)
    assert torch.allclose(torch.norm(act(z), dim=-1),
                          torch.norm(act(z_t), dim=-1), atol=1e-5)


def _links(ei: torch.Tensor, G: int, seed: int, spread: float = 0.6) -> torch.Tensor:
    # forward links at even edge indices, their adjoints at odd ones (get_pbc_edge_index)
    torch.manual_seed(seed)
    h = torch.randn(ei.size(1) // 2, G, G, dtype=torch.complex128)
    u_fwd = torch.matrix_exp(1j * spread * (h + h.mH))
    u = torch.empty(ei.size(1), G, G, dtype=torch.complex128)
    u[0::2], u[1::2] = u_fwd, u_fwd.mH
    return u


def _random_flow(C: int, L: int, D: int, seed: int, size: float = 0.5) -> ConditionalMatterFlow:
    # parameters moved off the identity initialisation, as training would
    torch.manual_seed(seed)
    flow = ConditionalMatterFlow(C, checkerboard(L, D), n_layers=4).double()
    with torch.no_grad():
        for p in flow.parameters():
            p.copy_(size * torch.randn_like(p))
    return flow


def _complex_normal(*shape: int) -> torch.Tensor:
    return torch.complex(torch.randn(*shape, dtype=torch.float64),
                         torch.randn(*shape, dtype=torch.float64))


def test_flow_logdet_matches_the_full_jacobian() -> None:
    # the old scaling layer passed a test that checked its formula against itself;
    # this compares with the determinant of the full real Jacobian
    L, D, C, G = 4, 2, 2, 2
    ei, _ = get_pbc_edge_index(L, D, 'cpu')
    u = _links(ei, G, seed=2)
    flow = _random_flow(C, L, D, seed=3)
    z = _complex_normal(L ** D, C, G)

    def real_map(v: torch.Tensor) -> torch.Tensor:
        phi, _ = flow(torch.view_as_complex(v.view(L ** D, C, G, 2)), ei, u)
        return torch.view_as_real(phi).reshape(-1)

    J = torch.autograd.functional.jacobian(real_map, torch.view_as_real(z).reshape(-1))
    _, log_det = flow(z, ei, u)
    assert torch.allclose(log_det, torch.linalg.slogdet(J).logabsdet, atol=1e-8)


def test_flow_is_gauge_equivariant_and_its_logdet_invariant() -> None:
    # a spin index in the middle, as for fermions: [N, C, 4, G]
    L, D, C, G = 4, 2, 2, 3
    ei, _ = get_pbc_edge_index(L, D, 'cpu')
    u = _links(ei, G, seed=4)
    flow = _random_flow(C, L, D, seed=5)
    z = _complex_normal(L ** D, C, 4, G)
    # unitary to double precision: a complex64 random_su cast up is off by ~1e-7,
    # which the exp(s) scalings amplify past any tight tolerance
    torch.manual_seed(6)
    h = torch.randn(L ** D, G, G, dtype=torch.complex128)
    g = torch.matrix_exp(1j * (h + h.mH))

    phi, log_det = flow(z, ei, u)
    phi_t, log_det_t = flow(torch.einsum('nij,ncsj->ncsi', g, z), ei,
                            gauge_transform_links(u, g, ei))
    assert torch.allclose(phi_t, torch.einsum('nij,ncsj->ncsi', g, phi), atol=1e-10)
    assert torch.allclose(log_det_t, log_det, atol=1e-10)


def test_flow_inverse_recovers_the_base_sample() -> None:
    L, D, C, G = 4, 2, 2, 2
    ei, _ = get_pbc_edge_index(L, D, 'cpu')
    u = _links(ei, G, seed=7)
    flow = _random_flow(C, L, D, seed=8)
    z = _complex_normal(L ** D, C, G)
    phi, _ = flow(z, ei, u)
    assert torch.allclose(flow.inverse(phi, ei, u), z, atol=1e-10)


def test_reweighting_recovers_an_exact_gaussian_expectation() -> None:
    # target exp(-phi^dag M phi) with M = m2 + c * (covariant hopping term): exactly
    # <sum |phi|^2> = tr M^-1. A flow that is not trained on it still gives the
    # exact answer once each sample is weighted by w = p / q.
    L, D, C, G, m2, c = 4, 2, 1, 2, 0.4, 0.05
    n = L ** D
    ei, _ = get_pbc_edge_index(L, D, 'cpu')
    u = _links(ei, G, seed=9)
    fwd = torch.arange(ei.size(1)) % 2 == 0
    src, dst = ei[0, fwd], ei[1, fwd]

    def action(phi: torch.Tensor) -> torch.Tensor:
        hop = phi[dst] - torch.einsum('enm,ecm->ecn', u[fwd], phi[src])
        return c * (hop.abs() ** 2).sum() + m2 * (phi.abs() ** 2).sum()

    M = m2 * torch.eye(n * G, dtype=torch.complex128)
    for e, s, d in zip(torch.nonzero(fwd).flatten(), src, dst):
        B = torch.zeros(G, n * G, dtype=torch.complex128)
        B[:, d * G:(d + 1) * G] = torch.eye(G)
        B[:, s * G:(s + 1) * G] = -u[e]
        M += c * B.mH @ B
    exact = torch.trace(torch.linalg.inv(M)).real

    flow = _random_flow(C, L, D, seed=10, size=0.02)
    torch.manual_seed(11)
    log_w, obs = [], []
    with torch.no_grad():
        for _ in range(3000):
            z = _complex_normal(n, C, G)
            phi, log_det = flow(z, ei, u)
            log_w.append(-(action(phi) + base_log_prob(z) - log_det))
            obs.append((phi.abs() ** 2).sum())
    log_w, obs = torch.stack(log_w), torch.stack(obs)
    w = torch.softmax(log_w, 0)
    estimate = (w * obs).sum()
    error = torch.sqrt((w * (obs - estimate) ** 2).sum() / effective_sample_size(log_w))

    assert effective_sample_size(log_w) > 100
    assert abs(estimate - exact) < 4 * error
    # and the unweighted flow samples are measurably off: the correction is doing work
    assert abs(obs.mean() - exact) > 4 * error
