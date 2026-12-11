"""The protocol of the 4D quenched SU(3) pilot: the network and training of the 2D study
(src.experiment), on 4^4 training and 8^4 test configurations at beta = 6.0."""
import time
from pathlib import Path

import torch

from src.dirac import WilsonDiracOperator, normal_operator
from src.experiment import BATCH, CHANNELS, LAYERS, LOW_MODE_FRACTION, LR, N_LOW, STEPS
from src.groups import su3_generators
from src.hmc import StandardModelHMC
from src.preconditioner import LearnedPreconditioner, background, preconditioner_loss

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
ENSEMBLES = RESULTS / "ensembles"
WEIGHTS = RESULTS / "preconditioners" / "su3"
DIM = 4
BETA = 6.0
PLAQUETTE_REF = 0.5937
TRAIN_L = 4
TEST_L = 8
N_TRAIN = 16
N_TEST = 6
# the quenched critical mass at beta = 6 is near -0.8 (kappa_c ~ 0.157); fixed by --scout
MASSES = (0.0, -0.4, -0.6, -0.7)
VARIANTS = ("transport", "cnn")
# from a cold start the plaquette needs a few hundred short trajectories to come down to
# equilibrium; the saved history shows whether WARMUP was enough
WARMUP = 1000
CPU = torch.device("cpu")


def ensemble(L: int, n: int) -> tuple[StandardModelHMC, list[torch.Tensor], float]:
    smc = StandardModelHMC(lattice_shape=(L,) * DIM, groups={"su3": 3}, betas={"su3": BETA},
                           eps=0.05, n_leapfrog=10)
    path = ENSEMBLES / f"su3_d{DIM}_L{L}_b{BETA}_n{n}_w{WARMUP}.pt"
    if path.exists():
        saved = torch.load(path)
        return smc, saved["configs"], saved["acceptance"]
    torch.manual_seed(400 + L)
    history = smc.run(n_traj=WARMUP + 20 * n, warmup=WARMUP, sample_every=20, log_every=0)
    configs = [smc.full_links(s)["su3"] for s in history["samples"]][:n]
    ENSEMBLES.mkdir(parents=True, exist_ok=True)
    torch.save({"configs": configs, "acceptance": history["acceptance_rate"],
                "plaquette_history": history["plaquette"]["su3"]}, path)
    return smc, configs, history["acceptance_rate"]


def plaquette(smc: StandardModelHMC, u: torch.Tensor) -> float:
    """The mean of Re tr U_p / 3 over every plaquette, as the product of the transports
    around it; U_e carries the frame of its source to that of its destination."""
    n = smc.lattice_shape[0] ** DIM
    src, dst = smc.edge_index
    # per direction, one edge out of every site, all pointing the same way
    link = torch.empty(DIM, n, 3, 3, dtype=u.dtype)
    step = torch.empty(DIM, n, dtype=torch.long)
    for mu in range(DIM):
        sel = (smc.edge_dirs == mu) & smc.is_fwd
        link[mu, src[sel]] = u[sel]
        step[mu, src[sel]] = dst[sel]
    total, count = 0.0, 0
    x = torch.arange(n)
    for mu in range(DIM):
        for nu in range(mu + 1, DIM):
            x_mu, x_nu = step[mu, x], step[nu, x]
            # x -> x+mu -> x+mu+nu -> x+nu -> x, the last two steps run backwards
            p = (link[nu, x].mH @ link[mu, x_nu].mH
                 @ link[nu, x_mu] @ link[mu, x])
            total += p.diagonal(dim1=-2, dim2=-1).sum(-1).real.mean().item() / 3
            count += 1
    return total / count


def normal_op(smc: StandardModelHMC, u: torch.Tensor, m0: float):
    dirac = WilsonDiracOperator(y=0.0, bare_mass=m0).to(u.dtype)
    num_nodes = smc.lattice_shape[0] ** DIM
    phi = torch.zeros(num_nodes, 2, dtype=u.dtype)
    return normal_operator(dirac, phi, smc.edge_index, smc.edge_dirs, u, smc.is_fwd)


def random_vector(num_nodes: int, dtype: torch.dtype, gen: torch.Generator | None = None):
    return torch.randn(num_nodes, 3, 4, dtype=dtype, generator=gen)


def low_modes(smc: StandardModelHMC, u: torch.Tensor, m0: float) -> torch.Tensor:
    n = smc.lattice_shape[0] ** DIM
    apply_a = normal_op(smc, u.to(torch.complex128), m0)
    basis = torch.eye(12 * n, dtype=torch.complex128).reshape(12 * n, n, 3, 4)
    a = torch.stack([apply_a(e).reshape(-1) for e in basis], dim=1)
    _, vec = torch.linalg.eigh((a + a.mH) / 2)
    return vec[:, :N_LOW].T.reshape(N_LOW, n, 3, 4).to(torch.complex64)


def train(smc: StandardModelHMC, configs: list[torch.Tensor], m0: float,
          equivariant: bool) -> tuple[LearnedPreconditioner, list[float], float]:
    num_nodes = smc.lattice_shape[0] ** DIM
    data = [(background(smc.edge_index, u, equivariant), normal_op(smc, u, m0),
             low_modes(smc, u, m0)) for u in configs]
    torch.manual_seed(0)
    model = LearnedPreconditioner(2 * DIM, CHANNELS, LAYERS, init_scale=1 / (2 * DIM + m0))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    losses = []
    t0 = time.perf_counter()
    f = LOW_MODE_FRACTION
    for _ in range(STEPS):
        loss = torch.zeros(())
        for k in torch.randint(len(data), (BATCH,)).tolist():
            bg, apply_a, low = data[k]
            r = random_vector(num_nodes, torch.complex64)
            w = torch.einsum("i, ixcs -> xcs", torch.randn(N_LOW, dtype=torch.complex64), low)
            v = (1 - f) ** 0.5 * r / r.norm() + f ** 0.5 * w / w.norm()
            loss = loss + preconditioner_loss(model, bg, v, apply_a(v)) / BATCH
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    return model, losses, time.perf_counter() - t0


def random_su3(num_nodes: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(num_nodes, 8, generator=gen, dtype=torch.float64)
    lam = su3_generators("cpu").to(torch.complex128)
    return torch.linalg.matrix_exp(1j * torch.einsum("va, aij -> vij", a.to(torch.complex128),
                                                      lam))


def single_precision_m(model: LearnedPreconditioner, smc: StandardModelHMC, u: torch.Tensor,
                       equivariant: bool):
    bg = background(smc.edge_index, u.to(torch.complex64), equivariant)
    return lambda v: model.M(v.to(torch.complex64), bg).to(v.dtype)
