import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing

from src.dirac import WilsonDiracConv

GENERATIONS = [1, 2, 3]

base_species = [
    'quark_left', 'quark_up_right', 'quark_down_right',
    'lepton_left', 'lepton_right', 'lepton_nu_right',
]

ALL_SPECIES = [f"{s}_g{g}" for s in base_species for g in GENERATIONS] + ['higgs']


class ComplexLinear(nn.Module):
    """W z for complex z, stored as two real linear maps (W = A + iB).

    No bias: a constant added to every group component does not transform
    with G, so any trained bias would break gauge covariance.
    """

    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.w_real = nn.Linear(in_c, out_c, bias=False)
        self.w_imag = nn.Linear(in_c, out_c, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res_real = self.w_real(x.real) - self.w_imag(x.imag)
        res_imag = self.w_real(x.imag) + self.w_imag(x.real)
        return torch.complex(res_real, res_imag)


class ModReLU(nn.Module):
    """Gauge-invariant activation: rescales |z| along the group dimension."""

    def __init__(self, channels: int):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(channels))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: [N, C, G] or [N, C, S, G]; channel is always index 1
        norm = torch.norm(z, dim=-1, keepdim=True)
        bias_shape = [1] * z.dim()
        bias_shape[1] = -1
        bias = self.b.view(*bias_shape)
        scale = torch.relu(norm + bias) / (norm + 1e-8)
        return scale * z


class GaugeTransportConv(MessagePassing):
    """Parallel transport U_e psi_src followed by channel mixing."""

    def __init__(self, channels: int):
        super().__init__(aggr='add', node_dim=0)
        self.lin = ComplexLinear(channels, channels)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, u_gate: torch.Tensor,
    ) -> torch.Tensor:
        out = self.propagate(edge_index, x=x, u_gate=u_gate)
        # swap channel (index 1) with group (last) so the linear map only
        # mixes channels and equivariance in the group index is preserved
        out = out.transpose(1, -1)
        out = self.lin(out)
        return out.transpose(1, -1)

    def message(self, x_j: torch.Tensor, u_gate: torch.Tensor) -> torch.Tensor:
        return torch.einsum('enm,e...m->e...n', u_gate, x_j)


def checkerboard(L: int, dims: int, device: torch.device | str = 'cpu') -> torch.Tensor:
    """Parity (sum of coordinates mod 2) of every site, in get_pbc_edge_index order."""
    idx = torch.arange(L ** dims, device=device)
    coords = torch.stack([(idx // L ** d) % L for d in range(dims)])
    return coords.sum(0) % 2


class GaugeCouplingLayer(nn.Module):
    """Affine coupling on one checkerboard colour: phi_x -> e^{s_x} phi_x + t_x on active sites.

    t is the channel-mixed parallel transport of the frozen neighbours, so it is gauge
    covariant; s is a function of |t|^2, which is gauge invariant, and scales by a real
    factor. Active sites feed neither t nor s, so the Jacobian is triangular and
    log|det J| is exactly the sum of 2G s over active sites and channels.
    """

    def __init__(self, channels: int, active: torch.Tensor):
        super().__init__()
        self.register_buffer('active', active.bool())
        self.transport = GaugeTransportConv(channels)
        self.scale = nn.Sequential(
            nn.Linear(channels, 2 * channels), nn.Tanh(),
            nn.Linear(2 * channels, channels), nn.Tanh(),
        )
        # start at the identity map: an untrained stack of shifts by transported
        # neighbours compounds layer by layer and puts q far from any target
        for w in (self.transport.lin.w_real.weight, self.transport.lin.w_imag.weight,
                  self.scale[2].weight, self.scale[2].bias):
            nn.init.zeros_(w)

    def _shift_scale(
        self, x: torch.Tensor, edge_index: torch.Tensor, u_gate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [N, C, G] or [N, C, S, G]; mask broadcasts over everything but the site
        mask = self.active.view(-1, *[1] * (x.dim() - 1))
        t = self.transport(x.masked_fill(mask, 0), edge_index, u_gate)
        invariant = (t.abs() ** 2).sum(-1)
        s = self.scale(invariant.movedim(1, -1)).movedim(-1, 1).unsqueeze(-1)
        return t, s, mask

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, u_gate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t, s, mask = self._shift_scale(x, edge_index, u_gate)
        y = torch.where(mask, x * torch.exp(s) + t, x)
        # scaling a complex G-vector by a real factor scales 2G real degrees of freedom
        log_det = 2 * x.size(-1) * (s * mask).sum()
        return y, log_det

    def inverse(
        self, y: torch.Tensor, edge_index: torch.Tensor, u_gate: torch.Tensor,
    ) -> torch.Tensor:
        # the frozen sites are unchanged by forward, so t and s are recomputed exactly
        t, s, mask = self._shift_scale(y, edge_index, u_gate)
        return torch.where(mask, (y - t) * torch.exp(-s), y)


class ConditionalMatterFlow(nn.Module):
    """A stack of coupling layers on alternating checkerboard colours: matter given links."""

    def __init__(self, channels: int, parity: torch.Tensor, n_layers: int = 4):
        super().__init__()
        self.layers = nn.ModuleList(
            GaugeCouplingLayer(channels, parity == k % 2) for k in range(n_layers))

    def forward(
        self, z: torch.Tensor, edge_index: torch.Tensor, u_gate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        log_det = torch.zeros((), device=z.device)
        for layer in self.layers:
            z, ld = layer(z, edge_index, u_gate)
            log_det = log_det + ld
        return z, log_det

    def inverse(
        self, phi: torch.Tensor, edge_index: torch.Tensor, u_gate: torch.Tensor,
    ) -> torch.Tensor:
        for layer in reversed(self.layers):
            phi = layer.inverse(phi, edge_index, u_gate)
        return phi


def base_log_prob(z: torch.Tensor) -> torch.Tensor:
    """log p(z) up to a constant for z = x + iy with x, y independent standard normals."""
    return -0.5 * (z.abs() ** 2).sum()


def effective_sample_size(log_w: torch.Tensor) -> torch.Tensor:
    """(sum w)^2 / sum w^2, computed from log-weights without overflow."""
    w = torch.exp(log_w - log_w.max())
    return w.sum() ** 2 / (w ** 2).sum()


class SM_HeteroGNN(nn.Module):
    """Conditional normalizing flows for every Standard Model matter species, given the links.

    Each species has its own exact flow; the Wilson-Dirac layers are not part of the
    sampler, only the operators of the fermion target action.
    """

    def __init__(
        self, hidden_dim: int, kappa_dict: dict, parity: torch.Tensor,
        device: torch.device | str, n_layers: int = 4,
    ):
        super().__init__()
        self.fermions = [k for k in ALL_SPECIES if k != 'higgs']
        # fermion samples are [N, hidden_dim // 4, 4 spins, G], the Higgs is [N, hidden_dim, 2]
        channels = {k: hidden_dim // 4 for k in self.fermions} | {'higgs': hidden_dim}
        self.flows = nn.ModuleDict(
            {k: ConditionalMatterFlow(channels[k], parity, n_layers) for k in ALL_SPECIES})
        self.dirac = nn.ModuleDict(
            {f: WilsonDiracConv(kappa_dict.get(f, 0.1), device) for f in self.fermions})

    def forward(
        self, z_dict: dict, edge_index: torch.Tensor, u_gate_dict: dict,
    ) -> tuple[dict, torch.Tensor]:
        phi_dict = {}
        log_det = torch.zeros((), device=edge_index.device)
        for species, z in z_dict.items():
            gate = u_gate_dict[(species, 'transport', species)]
            phi_dict[species], ld = self.flows[species](z, edge_index, gate)
            log_det = log_det + ld
        return phi_dict, log_det
