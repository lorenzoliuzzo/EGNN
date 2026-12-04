"""Storyboard row 4: the cost of the Dirac solve in the 2D U(1) two-flavour
Schwinger model. Plain CG iterations on A = D^dag D (relative residual 1e-8)
against the bare mass m0, on a few quenched HMC configurations per volume, plus
the condition number of A where a dense eigensolve is cheap. Ensembles are
generated once and cached under results/ensembles/."""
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

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
ENSEMBLES = RESULTS / "ensembles"

BETA = 2.0
VOLUMES = (8, 16, 32)
N_CONFIGS = 3
MASSES = (0.5, 0.2, 0.1, 0.05, 0.0, -0.05, -0.1, -0.15, -0.2)
RTOL = 1e-8
MAX_ITER = 5000
DENSE_MAX_L = 16  # a dense eigensolve of the 4L^2-dim normal matrix stays under a second


def ensemble(L: int) -> tuple[StandardModelHMC, list[torch.Tensor]]:
    smc = StandardModelHMC(lattice_shape=(L, L), groups={"u1": 1}, betas={"u1": BETA},
                           eps=0.2, n_leapfrog=10)
    path = ENSEMBLES / f"u1_L{L}_b{BETA}.pt"
    if path.exists():
        return smc, torch.load(path)
    torch.manual_seed(100 + L)
    # sample_every=20 keeps the configurations well past tau_int (< 4 for 2D U(1)
    # up to beta = 2 in hmc_plaquette_scan.py)
    history = smc.run(n_traj=200 + 20 * N_CONFIGS, warmup=200, sample_every=20, log_every=0)
    configs = [smc.full_links(s)["u1"] for s in history["samples"]]
    ENSEMBLES.mkdir(parents=True, exist_ok=True)
    torch.save(configs, path)
    return smc, configs


def condition_number(apply_a, dim: int) -> float:
    eye = torch.eye(dim, dtype=torch.complex128).reshape(dim, -1, 1, 4)
    dense = torch.stack([apply_a(e).reshape(-1) for e in eye], dim=1)
    eig = torch.linalg.eigvalsh(dense)
    return (eig[-1] / eig[0]).item()


def main() -> None:
    torch.set_num_threads(4)
    rows = []
    t_start = time.perf_counter()
    for L in VOLUMES:
        smc, configs = ensemble(L)
        num_nodes = L * L
        phi = torch.zeros(num_nodes, 2, dtype=torch.complex128)
        for c, u in enumerate(configs):
            u = u.to(torch.complex128)
            torch.manual_seed(c)
            b = torch.randn(num_nodes, 1, 4, dtype=torch.complex128)
            for m0 in MASSES:
                dirac = WilsonDiracOperator(y=0.0, bare_mass=m0).to(torch.complex128)
                apply_a = normal_operator(dirac, phi, smc.edge_index, smc.edge_dirs, u, smc.is_fwd)
                t0 = time.perf_counter()
                _, n_iter, _ = pcg(apply_a, b, rtol=RTOL, max_iter=MAX_ITER)
                dt = time.perf_counter() - t0
                kappa = condition_number(apply_a, 4 * num_nodes) if L <= DENSE_MAX_L else float("nan")
                rows.append((L, c, m0, n_iter, dt, kappa))
                print(f"L={L:2d} cfg={c} m0={m0:+.2f} | CG iters {n_iter:5d} "
                      f"| {dt * 1e3:7.1f} ms | cond(A) {kappa:10.3e}")

    arr = np.array(rows, dtype=float)
    RESULTS.mkdir(exist_ok=True)
    np.savez(RESULTS / "cg_cost.npz", L=arr[:, 0], config=arr[:, 1], m0=arr[:, 2],
             iterations=arr[:, 3], seconds=arr[:, 4], condition=arr[:, 5])
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    sidecar = {"beta": BETA, "volumes": VOLUMES, "n_configs": N_CONFIGS, "masses": MASSES,
               "rtol": RTOL, "max_iter": MAX_ITER, "dtype": "complex128", "threads": 4,
               "commit": commit, "wall_seconds": round(time.perf_counter() - t_start, 1)}
    (RESULTS / "cg_cost.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    print(f"total {sidecar['wall_seconds']} s")


if __name__ == "__main__":
    main()
