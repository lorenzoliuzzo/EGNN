"""Plan E.6: many right-hand sides on one configuration, the setup cost counted.

A propagator needs one solve per colour and spin of a point source: 12 in SU(3), 4 in
U(1). M depends on the links only, so its setup (gathering the hops and casting the links)
is paid once per configuration and shared by every solve. Per configuration: the time of
the setup, and the total time of the N solves with CG and with PCG, best of
TIMING_REPEATS. The amortised gain is CG's total over setup plus PCG's total.

  4D quenched SU(3), 8^4, m0 = SU3_M0, the pilot's model (12 solves);
  2D U(1), L = 32, m0 = U1_M0, the current model (4 solves)."""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from benchmarks import su3_preconditioner as su3  # noqa: E402
from benchmarks.learned_preconditioner import (  # noqa: E402
    MAX_ITER,
    N_TEST,
    TEST_SEED,
    TIMING_REPEATS,
    WEIGHTS,
    ensemble,
    normal_op,
    single_precision_m,
)
from benchmarks.training_variants import load  # noqa: E402
from src.dirac import WilsonDiracOperator, g5_spin_last, pcg  # noqa: E402
from src.preconditioner import LearnedPreconditioner  # noqa: E402

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
SU3_M0 = -0.7
U1_M0 = -0.2
N_CONFIGS = 3
CPU = torch.device("cpu")


def point_sources(smc, u: torch.Tensor, m0: float, n_c: int) -> list[torch.Tensor]:
    """D^dag e for every colour and spin of a source at the origin: the right-hand sides of
    the normal equation whose solutions are the propagator's columns."""
    num_nodes = u.shape[0] // len(smc.lattice_shape) // 2
    dirac = WilsonDiracOperator(y=0.0, bare_mass=m0).to(u.dtype)
    phi = torch.zeros(num_nodes, 2, dtype=u.dtype)
    out = []
    for c in range(n_c):
        for s in range(4):
            e = torch.zeros(num_nodes, n_c, 4, dtype=u.dtype)
            e[0, c, s] = 1
            out.append(g5_spin_last(dirac.g5, dirac(g5_spin_last(dirac.g5, e), phi,
                                                    smc.edge_index, smc.edge_dirs, u,
                                                    smc.is_fwd)))
    return out


@torch.no_grad()
def timed(apply_a, rhs: list[torch.Tensor], make_m) -> tuple[float, float, int]:
    """(setup seconds, solve seconds, iterations), each the best of TIMING_REPEATS."""
    setups, solves = [], []
    for _ in range(TIMING_REPEATS):
        t0 = time.perf_counter()
        apply_m = make_m() if make_m is not None else None
        t1 = time.perf_counter()
        iters = sum(pcg(apply_a, b, apply_M=apply_m, rtol=1e-8, max_iter=MAX_ITER)[1]
                    for b in rhs)
        setups.append(t1 - t0)
        solves.append(time.perf_counter() - t1)
    return min(setups), min(solves), iters


def run(name: str, smc, configs, m0: float, apply_a_fn, make_m_fn, n_c: int) -> dict:
    rows = []
    for u in configs[:N_CONFIGS]:
        u = u.to(torch.complex128)
        rhs = point_sources(smc, u, m0, n_c)
        apply_a = apply_a_fn(u)
        _, t_cg, it_cg = timed(apply_a, rhs, None)
        setup, t_pcg, it_pcg = timed(apply_a, rhs, lambda u=u: make_m_fn(u))
        rows.append({"cg_seconds": t_cg, "pcg_seconds": t_pcg, "setup_seconds": setup,
                     "cg_iterations": it_cg, "pcg_iterations": it_pcg,
                     "amortised_gain": t_cg / (setup + t_pcg),
                     "setup_share": setup / (setup + t_pcg)})
    summary = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    summary["n_rhs"] = 4 * n_c
    summary["rows"] = rows
    print(f"{name}: {4 * n_c} solves | CG {summary['cg_seconds']:.2f} s, PCG "
          f"{summary['pcg_seconds']:.2f} s + setup {summary['setup_seconds'] * 1e3:.1f} ms "
          f"-> amortised gain {summary['amortised_gain']:.2f}", flush=True)
    return summary


def main() -> None:
    torch.set_num_threads(4)
    t_start = time.perf_counter()
    out = {}
    smc8, test8, _ = su3.ensemble(su3.TEST_L, su3.N_TEST)
    model = LearnedPreconditioner(2 * su3.DIM, su3.CHANNELS, su3.LAYERS)
    model.load_state_dict(torch.load(su3.WEIGHTS / f"m{SU3_M0:+.2f}_transport.pt"))
    model = model.to(torch.complex64)
    out["su3"] = run("4D SU(3) 8^4", smc8, test8, SU3_M0,
                     lambda u: su3.normal_op(smc8, u, SU3_M0),
                     lambda u: su3.single_precision_m(model, smc8, u, True), 3)

    smc32, test32 = ensemble(32, N_TEST, seed=TEST_SEED)
    model2 = load(torch.load(WEIGHTS / f"m{U1_M0:+.2f}_transport.pt"))
    out["u1"] = run("2D U(1) L=32", smc32, test32, U1_M0,
                    lambda u: normal_op(smc32, u, U1_M0, CPU),
                    lambda u: single_precision_m(model2, smc32.edge_index, u, True), 1)
    out["commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                   capture_output=True, text=True).stdout.strip()
    out["wall_seconds"] = round(time.perf_counter() - t_start, 1)
    (RESULTS / "many_rhs.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"total {out['wall_seconds']} s")


if __name__ == "__main__":
    main()
