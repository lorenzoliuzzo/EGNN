"""Storyboard rows 5-8 (+ the cost of row 9): a gauge-equivariant preconditioner
M = K K^dag for the Dirac normal equation of the 2D U(1) two-flavour Schwinger
model, trained at L = 8 on the loss ||M A v - v||^2 and tested, without
retraining, on held-out quenched configurations at L = 8, 16, 32.

Per (volume, test configuration, bare mass, gauge): plain CG, PCG with the
transport network, PCG with the same network on identity links (a plain CNN),
and that CNN trained and applied in the axial gauge, each on the configuration as
sampled (the CNN in the axial gauge: in the gauge it was trained in) and after a
random gauge rotation of links and source. Iterations are the primary metric; exactness is the PCG solution
against the CG one. Training uses the GPU when there is one; every solve runs in
complex128, and a separate CPU pass times the solves at L = 32."""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.dirac import WilsonDiracOperator, normal_operator, pcg  # noqa: E402
from src.hmc import StandardModelHMC  # noqa: E402
from src.preconditioner import (  # noqa: E402
    LearnedPreconditioner,
    axial_gauge,
    background,
    gauge_transform,
    preconditioner_loss,
)

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
ENSEMBLES = RESULTS / "ensembles"
WEIGHTS = RESULTS / "preconditioners"

BETA = 2.0
TRAIN_L = 8
N_TRAIN = 20
N_TEST = 10
VOLUMES = (8, 16, 32)
MASSES = (0.2, 0.0, -0.1, -0.15, -0.2)
CHANNELS = 8
LAYERS = 4
STEPS = 1500
BATCH = 4
LR = 3e-3
RTOL = 1e-8
MAX_ITER = 5000
TIMED_CONFIGS = 3
# cnn_fixed: the plain CNN trained and tested in the axial gauge, where its links carry
# only gauge-invariant content; on the rotated pass it meets the same links unfixed
VARIANTS = ("transport", "cnn", "cnn_fixed")
SOLVERS = ("cg",) + VARIANTS


def ensemble(L: int, n: int) -> tuple[StandardModelHMC, list[torch.Tensor]]:
    smc = StandardModelHMC(lattice_shape=(L, L), groups={"u1": 1}, betas={"u1": BETA},
                           eps=0.2, n_leapfrog=10)
    path = ENSEMBLES / f"u1_L{L}_b{BETA}_n{n}.pt"
    if path.exists():
        return smc, torch.load(path)
    # seeds apart from cg_cost.py's (100 + L), so these configurations are new
    torch.manual_seed(200 + L)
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


def train(smc: StandardModelHMC, configs: list[torch.Tensor], m0: float, equivariant: bool,
          device: torch.device) -> tuple[LearnedPreconditioner, list[float], float]:
    ei = smc.edge_index.to(device)
    data = [(background(ei, u.to(device), equivariant), normal_op(smc, u.to(device), m0, device))
            for u in configs]
    torch.manual_seed(0)
    # D's diagonal is m0 + 2r, so K starts near the leading term of D^-1
    model = LearnedPreconditioner(len(data[0][0].src), CHANNELS, LAYERS,
                                  init_scale=1 / (2 + m0)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    num_nodes = configs[0].shape[0] // 4
    losses = []
    t0 = time.perf_counter()
    for _ in range(STEPS):
        loss = torch.zeros((), device=device)
        for k in torch.randint(len(data), (BATCH,)).tolist():
            bg, apply_a = data[k]
            v = torch.randn(num_nodes, 1, 4, dtype=torch.complex64, device=device)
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


def equivariance_violation(model: LearnedPreconditioner, smc: StandardModelHMC,
                           u: torch.Tensor, equivariant: bool) -> float:
    ei = smc.edge_index
    g = random_gauge(u.shape[0] // 4, 7)
    gen = torch.Generator().manual_seed(8)
    psi = torch.randn(u.shape[0] // 4, 1, 4, dtype=torch.complex128, generator=gen)
    out = model.K(psi, background(ei, u, equivariant))
    out_rot = model.K(g @ psi, background(ei, gauge_transform(ei, u, g), equivariant))
    return ((out_rot - g @ out).abs().max() / out.abs().max()).item()


def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.perf_counter()
    smc_train, all_8 = ensemble(TRAIN_L, N_TRAIN + N_TEST)
    train_configs = [u.to(torch.complex64) for u in all_8[:N_TRAIN]]
    tests = {TRAIN_L: (smc_train, all_8[N_TRAIN:])}
    for L in VOLUMES:
        if L != TRAIN_L:
            tests[L] = ensemble(L, N_TEST)

    models, training = {}, {}
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    ei8 = smc_train.edge_index
    fixed_train = [gauge_transform(ei8, u, axial_gauge(u, (TRAIN_L, TRAIN_L)))
                   for u in train_configs]
    for m0 in MASSES:
        for variant in VARIANTS:
            configs = fixed_train if variant == "cnn_fixed" else train_configs
            model, losses, secs = train(smc_train, configs, m0, variant == "transport", device)
            model = model.to(torch.complex128)
            models[m0, variant] = model
            torch.save({k: v.cpu() for k, v in model.state_dict().items()},
                       WEIGHTS / f"m{m0:+.2f}_{variant}.pt")
            training[f"m{m0:+.2f}.{variant}"] = {
                "seconds": round(secs, 1), "loss_first": losses[0],
                "loss_final": float(np.mean(losses[-100:])), "curve": losses[::10]}
            print(f"trained m0={m0:+.2f} {variant:9s} | loss {losses[0]:.3f} -> "
                  f"{np.mean(losses[-100:]):.4f} | {secs:.0f} s")

    rows = []
    for L, (smc, configs) in tests.items():
        ei = smc.edge_index.to(device)
        for c, u in enumerate(configs):
            u = u.to(torch.complex128)
            g = random_gauge(L * L, 1000 + c)
            g_fix = axial_gauge(u, (L, L))
            gen = torch.Generator().manual_seed(c)
            b = torch.randn(L * L, 1, 4, dtype=torch.complex128, generator=gen)
            for rotated in (False, True):
                u_c = gauge_transform(smc.edge_index, u, g) if rotated else u
                b_c = (g @ b) if rotated else b
                # per solver: the links and source it sees, and the rotation back to u_c's gauge
                inputs = {v: (u_c, b_c, None) for v in VARIANTS}
                if not rotated:
                    inputs["cnn_fixed"] = (gauge_transform(smc.edge_index, u, g_fix),
                                           g_fix @ b, g_fix.conj())
                u_c, b_c = u_c.to(device), b_c.to(device)
                for m0 in MASSES:
                    apply_a = normal_op(smc, u_c, m0, device)
                    with torch.no_grad():
                        x_cg, n_cg, t_cg = timed_pcg(apply_a, b_c, None, device)
                        s_cg = torch.sum(b_c.conj() * x_cg).real.item()
                        rows.append((L, c, m0, rotated, 0, n_cg, t_cg, 0.0, 0.0, 0.0))
                        for s, variant in enumerate(VARIANTS, start=1):
                            u_s, b_s, back = inputs[variant]
                            u_s, b_s = u_s.to(device), b_s.to(device)
                            apply_a_s = normal_op(smc, u_s, m0, device)
                            bg = background(ei, u_s, variant == "transport")
                            apply_m = models[m0, variant].to(device).apply_M(bg)
                            x_s, n, t = timed_pcg(apply_a_s, b_s, apply_m, device)
                            res = (torch.linalg.vector_norm(apply_a_s(x_s) - b_s)
                                   / torch.linalg.vector_norm(b_s)).item()
                            s_err = abs(torch.sum(b_s.conj() * x_s).real.item() - s_cg) / abs(s_cg)
                            x = x_s if back is None else back.to(device) @ x_s
                            x_err = (torch.linalg.vector_norm(x - x_cg)
                                     / torch.linalg.vector_norm(x_cg)).item()
                            rows.append((L, c, m0, rotated, s, n, t, x_err, res, s_err))
                    print(f"L={L:2d} cfg={c} {'rot' if rotated else 'orig'} m0={m0:+.2f} | "
                          + " ".join(f"{SOLVERS[r[4]]} {r[5]:4d}"
                                     for r in rows[-len(SOLVERS):]))

    # wall time on the CPU, where an iteration is not dominated by kernel launches
    cpu_rows = []
    smc32, configs32 = tests[32]
    for c, u in enumerate(configs32[:TIMED_CONFIGS]):
        u = u.to(torch.complex128)
        gen = torch.Generator().manual_seed(c)
        b = torch.randn(32 * 32, 1, 4, dtype=torch.complex128, generator=gen)
        bg = background(smc32.edge_index, u)
        for m0 in MASSES:
            apply_a = normal_op(smc32, u, m0, torch.device("cpu"))
            with torch.no_grad():
                _, n_cg, t_cg = timed_pcg(apply_a, b, None, torch.device("cpu"))
                apply_m = models[m0, "transport"].to("cpu").apply_M(bg)
                _, n_m, t_m = timed_pcg(apply_a, b, apply_m, torch.device("cpu"))
            cpu_rows.append((c, m0, n_cg, t_cg, n_m, t_m))
            print(f"CPU L=32 cfg={c} m0={m0:+.2f} | CG {n_cg} in {t_cg:.2f} s | "
                  f"PCG {n_m} in {t_m:.2f} s")

    with torch.no_grad():
        u = tests[TRAIN_L][1][0].to(torch.complex128)
        violation = {variant: equivariance_violation(models[MASSES[-1], variant].to("cpu"),
                                                     smc_train, u, variant == "transport")
                     for variant in VARIANTS}

    arr = np.array(rows, dtype=float)
    cpu = np.array(cpu_rows, dtype=float)
    RESULTS.mkdir(exist_ok=True)
    np.savez(RESULTS / "learned_preconditioner.npz",
             L=arr[:, 0], config=arr[:, 1], m0=arr[:, 2], rotated=arr[:, 3], solver=arr[:, 4],
             iterations=arr[:, 5], seconds=arr[:, 6], x_rel_err=arr[:, 7],
             residual=arr[:, 8], spf_rel_err=arr[:, 9],
             cpu_config=cpu[:, 0], cpu_m0=cpu[:, 1], cpu_cg_iters=cpu[:, 2],
             cpu_cg_seconds=cpu[:, 3], cpu_pcg_iters=cpu[:, 4], cpu_pcg_seconds=cpu[:, 5])
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    sidecar = {"beta": BETA, "train_L": TRAIN_L, "n_train": N_TRAIN, "n_test": N_TEST,
               "volumes": VOLUMES, "masses": MASSES, "channels": CHANNELS, "layers": LAYERS,
               "steps": STEPS, "batch": BATCH, "lr": LR, "rtol": RTOL, "max_iter": MAX_ITER,
               "solvers": SOLVERS, "device": str(device), "dtype_solve": "complex128",
               "dtype_train": "complex64", "n_params": sum(
                   p.numel() for p in models[MASSES[0], "transport"].parameters()),
               "equivariance_violation": violation, "training": training,
               "commit": commit, "wall_seconds": round(time.perf_counter() - t_start, 1)}
    (RESULTS / "learned_preconditioner.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    print(f"total {sidecar['wall_seconds']} s")


if __name__ == "__main__":
    main()
