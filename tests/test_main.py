import torch
from test_dirac import g5_spin

from src.actions import matter_action
from src.groups import SMGateFactory, exp_sm_algebra_to_group, get_sm_generators
from src.lattice import get_pbc_edge_index
from src.sm.configs import SMConfig
from src.sm.main import get_lattice_parameters, sample_and_score
from src.sm.models import ALL_SPECIES, SM_HeteroGNN, checkerboard

L, D, HIDDEN = 2, 2, 4
N = L ** D


def _sm_links(n_edges: int, seed: int) -> dict:
    torch.manual_seed(seed)
    n_fwd = n_edges // 2
    algebra = {'su3': torch.randn(n_fwd, 8), 'su2': torch.randn(n_fwd, 3), 'u1': torch.randn(n_fwd, 1)}
    u_dict = {}
    for name, u_fwd in zip(['su3', 'su2', 'u1'], exp_sm_algebra_to_group(algebra, get_sm_generators('cpu'))):
        u = torch.zeros(n_edges, *u_fwd.shape[1:], dtype=u_fwd.dtype)
        u[0::2], u[1::2] = u_fwd, u_fwd.mH
        u_dict[name] = u
    return u_dict


def _shapes() -> dict:
    group_dims = {'quark_left': 6, 'quark_up_right': 3, 'quark_down_right': 3,
                  'lepton_left': 2, 'lepton_right': 1, 'lepton_nu_right': 1}
    shapes = {f'{b}_g{g}': (N, HIDDEN // 4, 4, d) for g in (1, 2, 3) for b, d in group_dims.items()}
    return shapes | {'higgs': (N, HIDDEN, 2)}


def test_pseudofermion_term_is_summed_over_the_lattice() -> None:
    # chi = D^dag eta gives chi^dag (D^dag D)^-1 chi = |eta|^2: the total over every
    # site, since the reverse KL compares it with log q, itself a total
    ei, ed = get_pbc_edge_index(L, D, 'cpu')
    gates = SMGateFactory(_sm_links(ei.size(1), seed=0)).get_all_gates()
    model = SM_HeteroGNN(HIDDEN, {}, checkerboard(L, D), 'cpu')
    species = 'quark_left_g1'
    layer = model.dirac[species]
    gate = gates[(species, 'transport', species)]
    torch.manual_seed(1)
    eta = torch.randn(_shapes()[species], dtype=torch.complex64)
    chi = g5_spin(layer(g5_spin(eta), ei, ed, gate))
    S = matter_action({species: chi}, gates, ei, ed, model.dirac, 1.0, 0.1)[species]
    assert torch.allclose(S, (eta.abs() ** 2).sum(), rtol=1e-3)


def test_training_step_is_finite_and_reaches_every_flow() -> None:
    ei, ed = get_pbc_edge_index(L, D, 'cpu')
    kappa_dict, _, lam = get_lattice_parameters(SMConfig())
    model = SM_HeteroGNN(HIDDEN, kappa_dict, checkerboard(L, D), 'cpu', n_layers=2)
    torch.manual_seed(2)
    kl_terms, log_w, samples = sample_and_score(
        model, _sm_links(ei.size(1), seed=3), _shapes(), 3, ei, ed, 1.0, lam)

    assert kl_terms.shape == (3,) and torch.isfinite(kl_terms).all()
    assert torch.equal(log_w, -kl_terms.detach())
    assert set(samples[0]) == set(ALL_SPECIES)
    kl_terms.mean().backward()
    for species in ALL_SPECIES:
        grads = [p.grad for p in model.flows[species].parameters()]
        assert any(g is not None and g.abs().max() > 0 for g in grads), species
