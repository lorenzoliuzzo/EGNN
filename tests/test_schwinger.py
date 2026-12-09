import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.hmc import leapfrog, sample_link_momentum  # noqa: E402
from src.schwinger import SchwingerHMC  # noqa: E402

SHAPE = (4, 4)


def hot_chain(seed: int = 0, **kwargs) -> SchwingerHMC:
    torch.manual_seed(seed)
    smc = SchwingerHMC(SHAPE, beta=1.0, m0=0.1, **kwargs)
    links = smc.hmc.links["u1"]
    smc.hmc.links["u1"] = torch.exp(1j * 2 * np.pi * torch.rand(links.shape,
                                                                 dtype=torch.float64))
    return smc


def dense_dirac(smc: SchwingerHMC) -> torch.Tensor:
    u = smc.hmc.u_full(smc.hmc.links["u1"])
    n = smc.pf.numel()
    cols = []
    for k in range(n):
        e = torch.zeros(n, dtype=torch.complex128)
        e[k] = 1
        cols.append(smc.dirac(e.view(smc.pf.shape), smc._no_higgs, smc.edge_index,
                              smc.edge_dirs, u, smc.is_fwd).reshape(-1))
    return torch.stack(cols, 1)


def test_one_taste_block_is_two_flavours():
    # D is block diagonal in the taste projector, and both blocks have the same real
    # determinant: D over four spins is two flavours, D^dag D on one block is two as well
    smc = hot_chain()
    d = dense_dirac(smc)
    p = torch.kron(torch.eye(d.shape[0] // 4, dtype=torch.complex128), smc.taste)
    assert torch.allclose(d @ p, p @ d, atol=1e-12)
    w, vecs = torch.linalg.eigh(p)
    det_p = torch.linalg.det(vecs[:, w > 0.5].mH @ d @ vecs[:, w > 0.5])
    det_q = torch.linalg.det(vecs[:, w < 0.5].mH @ d @ vecs[:, w < 0.5])
    assert det_p.real == pytest.approx(det_q.real, rel=1e-10)
    assert abs(det_p.imag) < 1e-8 * abs(det_p.real)


def test_pseudofermion_action_at_refresh_is_the_gaussian_norm():
    smc = hot_chain()
    eta = torch.randn_like(smc.pf)
    smc.refresh_pseudofermions(eta)
    links = smc.hmc.links
    u = smc.hmc.u_full(links["u1"])
    s_pf = smc.hmc.action(links, {}).item() - smc.wilson["u1"](u).item()
    p_eta = torch.einsum("ab, vcb -> vca", smc.taste, eta)
    assert s_pf == pytest.approx((p_eta.abs() ** 2).sum().item(), rel=1e-8)


def test_force_is_the_derivative_of_the_action():
    smc = hot_chain()
    smc.refresh_pseudofermions()
    links = smc.hmc.links["u1"]
    force = smc.hmc._forces({"u1": links}, {})[0]["u1"]
    direction = torch.randn(links.shape, dtype=torch.float64).to(torch.complex128)
    h = 1e-5

    def action(t: float) -> float:
        return smc.hmc.action({"u1": torch.exp(1j * t * direction) * links}, {}).item()

    numeric = (action(h) - action(-h)) / (2 * h)
    assert numeric == pytest.approx(torch.sum(direction * force).real.item(), rel=1e-6)


def test_molecular_dynamics_is_reversible():
    smc = hot_chain()
    smc.refresh_pseudofermions()
    links = {"u1": smc.hmc.links["u1"]}
    momenta = {"u1": sample_link_momentum(links["u1"], False)}
    with torch.enable_grad():
        forward, _, p, _, _ = leapfrog(links, {}, momenta, {}, 0.1, 8, smc.hmc._forces)
        back, _, _, _, _ = leapfrog(forward, {}, {"u1": -p["u1"]}, {}, 0.1, 8,
                                    smc.hmc._forces)
    assert (back["u1"] - links["u1"]).abs().max().item() < 1e-8


def test_a_preconditioner_leaves_the_chain_unchanged():
    # a site-dependent positive diagonal M, so the solves really take another path
    weights = (1 + torch.rand(SHAPE[0] * SHAPE[1], 1, 1, dtype=torch.float64)).to(
        torch.complex128)
    plain = hot_chain(seed=3)
    preconditioned = hot_chain(seed=3, preconditioner=lambda u: (lambda v: weights * v))
    torch.manual_seed(5)
    dh_plain = [plain.trajectory()[1] for _ in range(3)]
    torch.manual_seed(5)
    dh_pre = [preconditioned.trajectory()[1] for _ in range(3)]
    assert dh_pre == pytest.approx(dh_plain, abs=1e-7)
    assert torch.allclose(plain.hmc.links["u1"], preconditioned.hmc.links["u1"], atol=1e-9)
    assert plain.iterations != preconditioned.iterations
