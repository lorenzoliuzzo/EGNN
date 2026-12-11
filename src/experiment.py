"""The pre-registered protocol of the 2D U(1) preconditioner study, shared by every benchmark
that trains or scores a learned M: the parameters fixed before the first run, the cached
HMC ensembles, the operator, training, timing and scoring.

The ensembles are quenched 2D U(1) at BETA, cached under results/ensembles and regenerated
from their seed when missing; the weights live under results/preconditioners."""
import time
from pathlib import Path

import numpy as np
import torch

from src.dirac import WilsonDiracOperator, normal_operator, pcg
from src.hmc import StandardModelHMC
from src.preconditioner import LearnedPreconditioner, background, preconditioner_loss

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
ENSEMBLES = RESULTS / "ensembles"
WEIGHTS = RESULTS / "preconditioners"

BETA = 2.0
TRAIN_L = 8
N_TRAIN = 20
N_TEST = 10
VOLUMES = (8, 16, 32, 64)
MASSES = (0.2, 0.0, -0.1, -0.15, -0.2)
# chosen on 9 Dec by benchmarks/architecture_sweep.py: depth buys iterations, width does not
CHANNELS = 4
LAYERS = 8
# every training vector puts this weight on a random mix of the N_LOW lowest eigenvectors
# of A on its training configuration, which random vectors almost never probe
# (lowmode_loss.py)
LOW_MODE_FRACTION = 0.5
N_LOW = 16
# the first run's network (8 Dec), which the diagnosis benchmarks keep measuring
V1_CHANNELS = 8
V1_LAYERS = 4
V1_WEIGHTS = WEIGHTS / "v1"
# the architecture sweep scored its candidates on the seed-(200 + L) test ensembles at
# L = 16 and 32, so the rerun tests on fresh ones; L = 8 tests stayed unseen and are kept
TEST_SEED = 300
TIMING_REPEATS = 3
STEPS = 1500
BATCH = 4
LR = 3e-3
RTOL = 1e-8
MAX_ITER = 5000
TIMED_CONFIGS = 3
# the L of training_variants.py's scores and of every benchmark that reuses score()
SCORE_LS = (16, 32)
CPU = torch.device("cpu")


def ensemble(L: int, n: int, seed: int = 200) -> tuple[StandardModelHMC, list[torch.Tensor]]:
    smc = StandardModelHMC(lattice_shape=(L, L), groups={"u1": 1}, betas={"u1": BETA},
                           eps=0.2, n_leapfrog=10)
    tag = "" if seed == 200 else f"_s{seed}"
    path = ENSEMBLES / f"u1_L{L}_b{BETA}_n{n}{tag}.pt"
    if path.exists():
        return smc, torch.load(path)
    # seeds apart from cg_cost.py's (100 + L), so these configurations are new
    torch.manual_seed(seed + L)
    history = smc.run(n_traj=200 + 20 * n, warmup=200, sample_every=20, log_every=0)
    configs = [smc.full_links(s)["u1"] for s in history["samples"]][:n]
    ENSEMBLES.mkdir(parents=True, exist_ok=True)
    torch.save(configs, path)
    return smc, configs


def normal_op(smc: StandardModelHMC, u: torch.Tensor, m0: float, device: torch.device):
    dtype = u.dtype
    dirac = WilsonDiracOperator(y=0.0, bare_mass=m0).to(dtype).to(device)
    phi = torch.zeros(u.shape[0] // 4, 2, dtype=dtype, device=device)
    return normal_operator(dirac, phi, smc.edge_index.to(device), smc.edge_dirs.to(device),
                           u.to(device), smc.is_fwd.to(device))


def low_modes(smc: StandardModelHMC, u: torch.Tensor, m0: float) -> torch.Tensor:
    """The N_LOW lowest eigenvectors of A on one configuration, by a dense eigensolve
    (cheap at the training volume), as [N_LOW, V, 1, 4] in complex64."""
    n = u.shape[0] // 4
    apply_a = normal_op(smc, u.to(torch.complex128), m0, torch.device("cpu"))
    basis = torch.eye(4 * n, dtype=torch.complex128).reshape(4 * n, n, 1, 4)
    a = torch.stack([apply_a(e).reshape(-1) for e in basis], dim=1)
    _, vec = torch.linalg.eigh((a + a.mH) / 2)
    return vec[:, :N_LOW].T.reshape(N_LOW, n, 1, 4).to(torch.complex64)


def train(smc: StandardModelHMC, configs: list[torch.Tensor], m0: float,
          equivariant: bool = True, device: torch.device = CPU, seed: int = 0,
          fraction: float = LOW_MODE_FRACTION, channels: int = CHANNELS, layers: int = LAYERS,
          ) -> tuple[LearnedPreconditioner, list[float], float]:
    """K on ||M A v - v||^2 / ||v||^2, each v a mix of noise and the N_LOW lowest modes of A
    with weight `fraction` on the modes. Returns the model, the loss per step and the
    training time."""
    ei = smc.edge_index.to(device)
    data = [(background(ei, u.to(device), equivariant), normal_op(smc, u.to(device), m0, device),
             low_modes(smc, u, m0).to(device)) for u in configs]
    torch.manual_seed(seed)
    # D's diagonal is m0 + 2r, so K starts near the leading term of D^-1
    model = LearnedPreconditioner(len(data[0][0].src), channels, layers,
                                  init_scale=1 / (2 + m0)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    num_nodes = configs[0].shape[0] // 4
    losses = []
    t0 = time.perf_counter()
    for _ in range(STEPS):
        loss = torch.zeros((), device=device)
        for k in torch.randint(len(data), (BATCH,)).tolist():
            bg, apply_a, low = data[k]
            r = torch.randn(num_nodes, 1, 4, dtype=torch.complex64, device=device)
            c = torch.randn(N_LOW, dtype=torch.complex64, device=device)
            w = torch.einsum("i, ixcs -> xcs", c, low)
            v = (1 - fraction) ** 0.5 * r / r.norm() + fraction ** 0.5 * w / w.norm()
            loss = loss + preconditioner_loss(model, bg, v, apply_a(v)) / BATCH
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    return model, losses, time.perf_counter() - t0


def random_gauge(num_nodes: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    theta = 2 * torch.pi * torch.rand(num_nodes, generator=gen, dtype=torch.float64)
    return torch.exp(1j * theta).view(num_nodes, 1, 1)


def timed_pcg(apply_a, b, apply_m, device: torch.device) -> tuple[torch.Tensor, int, float]:
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    x, n_iter, _ = pcg(apply_a, b, apply_M=apply_m, rtol=RTOL, max_iter=MAX_ITER)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return x, n_iter, time.perf_counter() - t0


def single_precision_m(model: LearnedPreconditioner, edge_index: torch.Tensor,
                       u: torch.Tensor, equivariant: bool):
    """M applied in complex64 to the complex128 vectors of PCG. The residual and the stopping
    test stay in double precision, so the solution is unchanged; only the speed can move."""
    bg = background(edge_index, u.to(torch.complex64), equivariant)
    return lambda v: model.M(v.to(torch.complex64), bg).to(v.dtype)


def best_time(apply_a, b, apply_m, device: torch.device) -> tuple[int, float]:
    # the shortest of a few identical solves: the machine is shared, and noise only adds
    runs = [timed_pcg(apply_a, b, apply_m, device) for _ in range(TIMING_REPEATS)]
    return runs[0][1], min(t for _, _, t in runs)


def load_model(state: dict) -> LearnedPreconditioner:
    model = LearnedPreconditioner(4, CHANNELS, LAYERS)
    model.load_state_dict(state)
    return model.to(torch.complex64)


@torch.no_grad()
def pcg_iterations(model: LearnedPreconditioner, smc, u: torch.Tensor, m0: float,
                   b: torch.Tensor) -> int:
    m = single_precision_m(model, smc.edge_index, u, True)
    return pcg(normal_op(smc, u, m0, CPU), b, apply_M=m, rtol=1e-8, max_iter=MAX_ITER)[1]


def score(models: dict, tests: dict, masses) -> dict:
    """Mean and error over test configurations of the CG / PCG iteration ratio, per model,
    L and mass; models maps a name to {m0: model}."""
    out = {}
    for L in SCORE_LS:
        smc, configs = tests[L]
        for m0 in masses:
            gains = {name: [] for name in models}
            for c, u in enumerate(configs):
                u = u.to(torch.complex128)
                gen = torch.Generator().manual_seed(50_000 + 100 * L + c)
                b = torch.randn(L * L, 1, 4, dtype=torch.complex128, generator=gen)
                with torch.no_grad():
                    cg = pcg(normal_op(smc, u, m0, CPU), b, rtol=1e-8, max_iter=MAX_ITER)[1]
                for name, per_mass in models.items():
                    if m0 in per_mass:
                        gains[name].append(cg / pcg_iterations(per_mass[m0], smc, u, m0, b))
            for name, g in gains.items():
                if g:
                    g = np.array(g)
                    out[f"L{L}.m{m0:+.2f}.{name}"] = [float(g.mean()),
                                                      float(g.std(ddof=1) / np.sqrt(len(g)))]
    return out


def unrolled_log_residual(apply_a, apply_m, b: torch.Tensor, steps: int) -> torch.Tensor:
    """ln(|r_k| / |b|) after k steps of PCG from x0 = 0, differentiable in M."""
    r = b
    z = apply_m(r)
    p = z
    rz = torch.sum(r.conj() * z).real
    for _ in range(steps):
        ap = apply_a(p)
        alpha = rz / torch.sum(p.conj() * ap).real
        r = r - alpha * ap
        z = apply_m(r)
        rz_new = torch.sum(r.conj() * z).real
        p = z + (rz_new / rz) * p
        rz = rz_new
    return torch.log(r.norm() / b.norm())
