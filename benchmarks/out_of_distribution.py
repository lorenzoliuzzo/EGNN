"""Plan E.5: the preconditioner on configurations unlike its training data.

  coupling    quenched 2D U(1) at beta in OTHER_BETAS (trained at 2), L = 32, against the
              same models on the beta = 2 test configurations;
  dynamical   configurations of the two-flavour Schwinger ensembles
              (benchmarks/schwinger_dynamical.py, L = 16, beta = 2), which the quenched
              training never saw, against quenched L = 16 at the same mass;
  4D near m_c 8^4 quenched SU(3) at m0 in SU3_MASSES, closer to the critical mass than the
              pilot's lightest -0.7, with models trained there on 4^4 as in the pilot.

Each row is the mean and error over configurations of CG's iterations over PCG's, and the
largest CG count (near m_c a single configuration can dominate)."""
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
    WEIGHTS,
    ensemble,
    normal_op,
    single_precision_m,
)
from benchmarks.training_variants import load  # noqa: E402
from src.dirac import pcg  # noqa: E402
from src.hmc import StandardModelHMC  # noqa: E402
from src.preconditioner import LearnedPreconditioner  # noqa: E402

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
ENSEMBLES = RESULTS / "ensembles"
OTHER_BETAS = (1.5, 3.0)
BETA_L = 32
OOD_MASSES = (0.2, -0.2)
TRAINED_MASSES = (0.2, 0.0, -0.1, -0.15, -0.2)
N_DYNAMICAL = 10
SU3_MASSES = (-0.75, -0.8)
CPU = torch.device("cpu")


def quenched(beta: float, L: int, n: int) -> tuple[StandardModelHMC, list[torch.Tensor]]:
    path = ENSEMBLES / f"u1_L{L}_b{beta}_n{n}_ood.pt"
    smc = StandardModelHMC(lattice_shape=(L, L), groups={"u1": 1}, betas={"u1": beta},
                           eps=0.2, n_leapfrog=10)
    if path.exists():
        return smc, torch.load(path)
    torch.manual_seed(700 + int(10 * beta))
    history = smc.run(n_traj=200 + 20 * n, warmup=200, sample_every=20, log_every=0)
    configs = [smc.full_links(s)["u1"] for s in history["samples"]][:n]
    ENSEMBLES.mkdir(parents=True, exist_ok=True)
    torch.save(configs, path)
    return smc, configs


@torch.no_grad()
def gains(apply_ops, model_fn, configs, seed: int, shape) -> dict:
    ratios, worst = [], 0
    for c, u in enumerate(configs):
        u = u.to(torch.complex128)
        gen = torch.Generator().manual_seed(seed + c)
        b = torch.randn(*shape, dtype=torch.complex128, generator=gen)
        apply_a = apply_ops(u)
        cg = pcg(apply_a, b, rtol=1e-8, max_iter=MAX_ITER)[1]
        learned = pcg(apply_a, b, apply_M=model_fn(u), rtol=1e-8, max_iter=MAX_ITER)[1]
        ratios.append(cg / learned)
        worst = max(worst, cg)
    r = np.array(ratios)
    return {"gain": [float(r.mean()), float(r.std(ddof=1) / np.sqrt(len(r)))],
            "max_cg": int(worst), "n": len(r)}


def nearest(m0: float) -> float:
    return min(TRAINED_MASSES, key=lambda m: abs(m - m0))


def main() -> None:
    torch.set_num_threads(4)
    t_start = time.perf_counter()
    models = {m0: load(torch.load(WEIGHTS / f"m{m0:+.2f}_transport.pt"))
              for m0 in TRAINED_MASSES}
    out = {"coupling": {}, "dynamical": {}, "su3": {}}

    reference = {2.0: ensemble(BETA_L, N_TEST, seed=TEST_SEED)}
    for beta in OTHER_BETAS:
        reference[beta] = quenched(beta, BETA_L, N_TEST)
    for beta, (smc, configs) in reference.items():
        for m0 in OOD_MASSES:
            row = gains(lambda u, smc=smc, m0=m0: normal_op(smc, u, m0, CPU),
                        lambda u, smc=smc, m0=m0: single_precision_m(models[m0],
                                                                    smc.edge_index, u, True),
                        configs, 70_000, (BETA_L ** 2, 1, 4))
            out["coupling"][f"b{beta}.m{m0:+.2f}"] = row
            print(f"beta {beta} m0={m0:+.2f} | gain {row['gain'][0]:.2f} +- "
                  f"{row['gain'][1]:.2f} | max CG {row['max_cg']}", flush=True)

    smc16, quenched16 = ensemble(16, N_TEST, seed=TEST_SEED)
    for path in sorted(ENSEMBLES.glob("schwinger_L16_b2.0_m*.pt")):
        ens = torch.load(path)
        m0, model = ens["m0"], models[nearest(ens["m0"])]
        for name, configs in (("dynamical", ens["configs"][::len(ens["configs"]) // N_DYNAMICAL]
                               [:N_DYNAMICAL]), ("quenched", quenched16)):
            row = gains(lambda u, m0=m0: normal_op(smc16, u, m0, CPU),
                        lambda u, model=model: single_precision_m(model, smc16.edge_index, u,
                                                                  True),
                        configs, 80_000, (256, 1, 4))
            row["model_m0"] = nearest(m0)
            out["dynamical"][f"m{m0:+.2f}.{name}"] = row
            print(f"m0={m0:+.2f} {name:9s} | gain {row['gain'][0]:.2f} +- {row['gain'][1]:.2f}"
                  f" | max CG {row['max_cg']}", flush=True)

    smc4, train4, _ = su3.ensemble(su3.TRAIN_L, su3.N_TRAIN)
    smc8, test8, _ = su3.ensemble(su3.TEST_L, su3.N_TEST)
    train4 = [u.to(torch.complex64) for u in train4]
    for m0 in SU3_MASSES:
        path = su3.WEIGHTS / f"m{m0:+.2f}_transport.pt"
        model = LearnedPreconditioner(2 * su3.DIM, su3.CHANNELS, su3.LAYERS)
        if path.exists():
            model.load_state_dict(torch.load(path))
        else:
            model, _, secs = su3.train(smc4, train4, m0, True)
            torch.save(model.state_dict(), path)
            print(f"trained 4D m0={m0:+.2f} in {secs:.0f} s", flush=True)
        model = model.to(torch.complex64)
        row = gains(lambda u, m0=m0: su3.normal_op(smc8, u, m0),
                    lambda u, model=model: su3.single_precision_m(model, smc8, u, True),
                    test8, 90_000, (su3.TEST_L ** su3.DIM, 3, 4))
        out["su3"][f"m{m0:+.2f}"] = row
        print(f"4D m0={m0:+.2f} | gain {row['gain'][0]:.2f} +- {row['gain'][1]:.2f} | "
              f"max CG {row['max_cg']}", flush=True)

    out["commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                   capture_output=True, text=True).stdout.strip()
    out["wall_seconds"] = round(time.perf_counter() - t_start, 1)
    (RESULTS / "out_of_distribution.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"total {out['wall_seconds']} s")


if __name__ == "__main__":
    main()
