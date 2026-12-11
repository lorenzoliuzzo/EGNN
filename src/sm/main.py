import argparse
import os
from pathlib import Path

import torch

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from torch.utils.data import DataLoader, Dataset  # noqa: E402

from src.actions import matter_action  # noqa: E402
from src.groups import SMGateFactory  # noqa: E402
from src.lattice import get_pbc_edge_index  # noqa: E402
from src.sm.configs import SMConfig  # noqa: E402
from src.sm.models import (  # noqa: E402
    SM_HeteroGNN,
    base_log_prob,
    checkerboard,
    effective_sample_size,
)
from src.sm.plotting import generate_sm_report  # noqa: E402


class SMLatticeDiskDataset(Dataset):
    """Lazy-loads pre-generated gauge configurations from disk.

    The flow samples matter given these links; the files' stored z fields only fix the
    shape of each species, and fresh base samples are drawn every step so that log p(z)
    is known and several samples per configuration give an effective sample size.
    """

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.file_list = sorted(p.name for p in self.data_dir.glob("*.pt"))

        sample = torch.load(self.data_dir / self.file_list[0])
        self.shapes = {k: tuple(v.shape) for k, v in sample['z_dict'].items()}

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int) -> dict:
        return torch.load(self.data_dir / self.file_list[idx])


def get_lattice_parameters(config: SMConfig) -> tuple[dict, dict, float]:
    """Convert physical GeV/fm units into dimensionless lattice units."""
    # 1 fm ~ 5.068 GeV^-1; a_inv is the lattice energy scale in GeV
    a_inv = 1.0 / (config.lattice.a_spacing * 5.0677)

    # kappa = 1 / (2 a m + 8) for 4D Wilson fermions
    def to_kappa(m_gev: float) -> float:
        am = m_gev / a_inv
        return 1.0 / (2.0 * am + 8.0)

    kappa_dict = {}
    generation_masses = {
        1: (config.fermions.m_u, config.fermions.m_d, config.fermions.m_e),
        2: (config.fermions.m_c, config.fermions.m_s, config.fermions.m_mu),
        3: (config.fermions.m_t, config.fermions.m_b, config.fermions.m_tau),
    }
    for g, (m_up, m_down, m_lepton) in generation_masses.items():
        kappa_dict[f'quark_left_g{g}'] = to_kappa(m_up)
        kappa_dict[f'quark_up_right_g{g}'] = to_kappa(m_up)
        kappa_dict[f'quark_down_right_g{g}'] = to_kappa(m_down)
        kappa_dict[f'lepton_left_g{g}'] = to_kappa(m_lepton)
        kappa_dict[f'lepton_right_g{g}'] = to_kappa(m_lepton)
        kappa_dict[f'lepton_nu_right_g{g}'] = to_kappa(1e-9)

    return kappa_dict, config.gauge.betas, config.higgs.lambda_coupling


def sample_and_score(
    model: SM_HeteroGNN,
    u_dict: dict,
    shapes: dict,
    n_samples: int,
    edge_index: torch.Tensor,
    edge_dirs: torch.Tensor,
    v_target: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor, list]:
    """Draw n_samples flow samples of all matter given one gauge configuration.

    Returns the per-sample reverse-KL terms log q(phi) + S(phi), which keep their graph
    for training, the detached log-weights log w = -S - log q, and the samples. The KL
    is exact up to log Z because log q and S are both sums over every degree of freedom.
    """
    device = edge_index.device
    gates = SMGateFactory(u_dict).get_all_gates()
    kl_terms, samples = [], []
    for _ in range(n_samples):
        z_dict = {k: torch.complex(torch.randn(s, device=device), torch.randn(s, device=device))
                  for k, s in shapes.items()}
        phi_dict, log_det = model(z_dict, edge_index, gates)
        action = sum(matter_action(phi_dict, gates, edge_index, edge_dirs, model.dirac,
                                   v_target, lam).values())
        log_q = sum(base_log_prob(z) for z in z_dict.values()) - log_det
        kl_terms.append(log_q + action)
        samples.append({k: v.detach() for k, v in phi_dict.items()})
    kl_terms = torch.stack(kl_terms)
    return kl_terms, -kl_terms.detach(), samples


def reweighted_mean(values: torch.Tensor, log_w: torch.Tensor) -> torch.Tensor:
    w = torch.softmax(log_w, dim=0)
    return (w * values).sum()


def main(config: SMConfig) -> None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on {device}")

    lat = config.lattice
    tc = config.training
    print(f"Lattice L: {lat.L} | Dimensions: {lat.dims}")

    edge_index, edge_dirs = get_pbc_edge_index(lat.L, lat.dims, device)
    parity = checkerboard(lat.L, lat.dims, device)
    kappa_dict, _, lam = get_lattice_parameters(config)

    model = SM_HeteroGNN(lat.hidden_dim, kappa_dict, parity, device, tc.flow_layers).to(device)
    opt_nn = torch.optim.Adam(model.parameters(), lr=tc.lr_nn)

    # batch_size=1: a single lattice graph is already thousands of nodes
    dataset = SMLatticeDiskDataset("data/L8_4D")
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    # real degrees of freedom: two per complex component
    n_dof = sum(2 * torch.Size(s).numel() for s in dataset.shapes.values())

    history = {k: [] for k in ['kl_per_dof', 'ess_fraction', 'vev', 'vev_raw']}

    # no autocast: complex tensors under AMP are unvalidated, and the reverse KL
    # is a difference of large sums that float16 would not resolve
    for epoch in range(tc.epochs):
        model.train()
        ep_metrics = {k: 0.0 for k in history.keys()}

        for batch in dataloader:
            opt_nn.zero_grad()
            u_dict = {k: v.squeeze(0).to(device, non_blocking=True)
                      for k, v in batch['u_dict'].items()}

            kl_terms, log_w, samples = sample_and_score(
                model, u_dict, dataset.shapes, tc.flow_samples,
                edge_index, edge_dirs, lat.v_target, lam)
            loss = kl_terms.mean() / n_dof
            loss.backward()
            opt_nn.step()

            # |Phi| per site and channel, averaged; reweighting makes it exact for
            # this configuration however far the flow is from the target
            vev = torch.stack([(s['higgs'].abs() ** 2).sum(-1).sqrt().mean() for s in samples])
            ep_metrics['kl_per_dof'] += loss.item()
            ep_metrics['ess_fraction'] += (effective_sample_size(log_w) / len(log_w)).item()
            ep_metrics['vev'] += reweighted_mean(vev, log_w).item()
            ep_metrics['vev_raw'] += vev.mean().item()

        num_steps = len(dataloader)
        for k in history.keys():
            history[k].append(ep_metrics[k] / num_steps)

        print(f"Epoch {epoch:03d} | "
              f"KL/dof: {history['kl_per_dof'][-1]:.4f} | "
              f"ESS/N: {history['ess_fraction'][-1]:.3f} | "
              f"|Phi| reweighted: {history['vev'][-1]:.4f} "
              f"(raw {history['vev_raw'][-1]:.4f})")

        if (epoch + 1) % tc.check_interval == 0 or epoch == tc.epochs - 1:
            generate_sm_report(history, samples[-1], u_dict,
                               lat.L, lat.dims, epoch, folder="plots")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    args = parser.parse_args()
    main(SMConfig.from_yaml(args.config))
