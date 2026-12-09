"""Plan E.2-E.4: how much of the preconditioner's gain survives a harder evaluation.

E.2 Training-seed spread. Every reported gain comes from one trained model per mass. Here
    SEEDS models per mass in SEED_MASSES (the same data, steps and architecture, only the
    initialisation and the training vectors differ) are scored on the same L = 32 test
    configurations. Claim, fixed before the run: the headline is not one lucky run, i.e.
    the spread of the seeds' mean gains is below the configuration error times sqrt(2).

E.3 Break-even. Training seconds over the seconds a solve saves, on the CPU at L = 16 and
    32: the number of solves, and of HMC trajectories at SOLVES_PER_TRAJECTORY each
    (one for the starting action and eleven force evaluations of a ten-step leapfrog),
    after which the network has paid for itself.

E.4 Tolerance and the worst configuration. The gain at relative residuals TOLERANCES, and
    the worst test configuration (most iterations, smallest gain) beside the mean."""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from benchmarks.learned_preconditioner import (  # noqa: E402
    CHANNELS,
    LAYERS,
    MAX_ITER,
    N_TEST,
    N_TRAIN,
    TEST_SEED,
    TIMING_REPEATS,
    TRAIN_L,
    WEIGHTS,
    ensemble,
    normal_op,
    single_precision_m,
    train,
)
from src.dirac import pcg  # noqa: E402
from src.preconditioner import LearnedPreconditioner  # noqa: E402

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
SEED_WEIGHTS = WEIGHTS / "seeds"
SEEDS = (0, 1, 2, 3, 4)
SEED_MASSES = (0.2, -0.2)
SCORE_L = 32
TIMED_LS = (16, 32)
TIMED_CONFIGS = 3
TOLERANCES = (1e-6, 1e-8, 1e-10)
SOLVES_PER_TRAJECTORY = 12
CPU = torch.device("cpu")


def trained(smc8, configs, m0: float, seed: int) -> tuple[LearnedPreconditioner, float]:
    path = SEED_WEIGHTS / f"m{m0:+.2f}_s{seed}.pt"
    if path.exists():
        saved = torch.load(path)
        model = LearnedPreconditioner(4, CHANNELS, LAYERS)
        model.load_state_dict(saved["state"])
        return model.to(torch.complex64), saved["seconds"]
    model, _, seconds = train(smc8, configs, m0, True, CPU, seed=seed)
    SEED_WEIGHTS.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "seconds": seconds}, path)
    print(f"trained m0={m0:+.2f} seed {seed} in {seconds:.0f} s", flush=True)
    return model.to(torch.complex64), seconds


@torch.no_grad()
def iterations(apply_a, b, apply_m, rtol: float) -> int:
    return pcg(apply_a, b, apply_M=apply_m, rtol=rtol, max_iter=MAX_ITER)[1]


@torch.no_grad()
def best_seconds(apply_a, b, apply_m) -> float:
    times = []
    for _ in range(TIMING_REPEATS):
        t0 = time.perf_counter()
        pcg(apply_a, b, apply_M=apply_m, rtol=1e-8, max_iter=MAX_ITER)
        times.append(time.perf_counter() - t0)
    return min(times)


def mean_err(values) -> list[float]:
    v = np.asarray(values, dtype=float)
    return [float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))]


def main() -> None:
    torch.set_num_threads(4)
    t_start = time.perf_counter()
    smc8, all_8 = ensemble(TRAIN_L, N_TRAIN + N_TEST)
    train_configs = [u.to(torch.complex64) for u in all_8[:N_TRAIN]]
    tests = {L: ensemble(L, N_TEST, seed=TEST_SEED) for L in sorted({SCORE_L, *TIMED_LS})}

    out = {"seeds": SEEDS, "masses": SEED_MASSES, "score_L": SCORE_L,
           "tolerances": TOLERANCES, "e2": {}, "e3": {}, "e4": {}}
    for m0 in SEED_MASSES:
        models, seconds = zip(*(trained(smc8, train_configs, m0, s) for s in SEEDS))
        smc, configs = tests[SCORE_L]
        per_seed = []
        tol_iters = {t: {"cg": [], "learned": []} for t in TOLERANCES}
        for c, u in enumerate(configs):
            u = u.to(torch.complex128)
            gen = torch.Generator().manual_seed(20_000 + c)
            b = torch.randn(SCORE_L ** 2, 1, 4, dtype=torch.complex128, generator=gen)
            apply_a = normal_op(smc, u, m0, CPU)
            cg = iterations(apply_a, b, None, 1e-8)
            gains = [cg / iterations(apply_a, b, single_precision_m(m, smc.edge_index, u, True),
                                     1e-8) for m in models]
            per_seed.append(gains)
            m_seed0 = single_precision_m(models[0], smc.edge_index, u, True)
            for t in TOLERANCES:
                tol_iters[t]["cg"].append(iterations(apply_a, b, None, t))
                tol_iters[t]["learned"].append(iterations(apply_a, b, m_seed0, t))
        per_seed = np.array(per_seed)            # [config, seed]
        seed_means = per_seed.mean(axis=0)
        config_err = mean_err(per_seed[:, 0])[1]
        out["e2"][f"m{m0:+.2f}"] = {
            "seed_mean_gains": seed_means.tolist(), "seed_spread": float(seed_means.std(ddof=1)),
            "config_err": config_err, "mean_over_seeds": float(seed_means.mean()),
            "holds": bool(seed_means.std(ddof=1) < config_err * np.sqrt(2)),
            "train_seconds": list(seconds)}
        e4 = {}
        for t in TOLERANCES:
            cg_it = np.array(tol_iters[t]["cg"])
            l_it = np.array(tol_iters[t]["learned"])
            e4[f"{t:.0e}"] = {"gain": mean_err(cg_it / l_it),
                              "worst_cg": int(cg_it.max()), "worst_learned": int(l_it.max()),
                              "smallest_gain": float((cg_it / l_it).min())}
        out["e4"][f"m{m0:+.2f}"] = e4
        print(f"m0={m0:+.2f} | E.2 seed means {np.round(seed_means, 2)} spread "
              f"{seed_means.std(ddof=1):.2f} vs config err {config_err:.2f} | E.4 " + ", ".join(
                  f"{k}: {v['gain'][0]:.2f} (worst {v['smallest_gain']:.2f})"
                  for k, v in e4.items()), flush=True)

        train_seconds = float(np.mean(seconds))
        for L in TIMED_LS:
            smc, configs = tests[L]
            saved = []
            for c, u in enumerate(configs[:TIMED_CONFIGS]):
                u = u.to(torch.complex128)
                gen = torch.Generator().manual_seed(30_000 + c)
                b = torch.randn(L * L, 1, 4, dtype=torch.complex128, generator=gen)
                apply_a = normal_op(smc, u, m0, CPU)
                t_cg = best_seconds(apply_a, b, None)
                t_l = best_seconds(apply_a, b, single_precision_m(models[0], smc.edge_index,
                                                                  u, True))
                saved.append(t_cg - t_l)
            per_solve = float(np.mean(saved))
            solves = train_seconds / per_solve if per_solve > 0 else float("inf")
            out["e3"][f"L{L}.m{m0:+.2f}"] = {
                "seconds_saved_per_solve": per_solve, "train_seconds": train_seconds,
                "break_even_solves": solves,
                "break_even_trajectories": solves / SOLVES_PER_TRAJECTORY}
            print(f"m0={m0:+.2f} L={L} | E.3 saves {per_solve * 1e3:.1f} ms per solve, "
                  f"training {train_seconds:.0f} s -> break-even after {solves:.0f} solves "
                  f"({solves / SOLVES_PER_TRAJECTORY:.0f} trajectories)", flush=True)

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    out["commit"] = commit
    out["wall_seconds"] = round(time.perf_counter() - t_start, 1)
    (RESULTS / "evaluation_checks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"total {out['wall_seconds']} s")


if __name__ == "__main__":
    main()
