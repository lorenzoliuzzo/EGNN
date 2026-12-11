"""Phase 1.2: which width and depth of K buys the most wall time, not the most iterations.

A layer costs ~ c_in c_out per site, so a narrower or shallower K is cheaper per step but
reaches less far and fits less. Each architecture is trained at L = 8 (same seeds, steps and
loss as benchmarks/lowmode_loss.py, low-mode fraction f), then scored at L = 32 on the
held-out configurations: PCG iterations against CG, the true final residual |b - A x| / |b|,
and wall time against CG on the CPU (four threads), with M applied in complex64 to the
complex128 solver vectors. Results are saved after every model, and models already in
results/architecture_sweep.json are skipped, so an interrupted run resumes."""
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.dirac import pcg  # noqa: E402
from src.experiment import (  # noqa: E402
    MAX_ITER,
    N_TEST,
    N_TRAIN,
    RTOL,
    TRAIN_L,
    WEIGHTS,
    ensemble,
    normal_op,
    train,
)
from src.preconditioner import LearnedPreconditioner, background  # noqa: E402

RESULTS = Path(__file__).parent.parent / "results"
OUT = RESULTS / "architecture_sweep.json"
M0 = -0.2
ARCHITECTURES = [(c, n) for c in (4, 8) for n in (2, 3, 4)] + [(2, 4), (2, 6), (2, 8), (4, 6), (4, 8)]
FRACTIONS = (0.0, 0.5)
TEST_L = 32
TIMED = 3
LOW = torch.complex64


def single_precision_m(model: LearnedPreconditioner, smc, u: torch.Tensor):
    low = copy.deepcopy(model).to(LOW)
    bg = background(smc.edge_index, u.to(LOW), True)
    return lambda v: low.M(v.to(LOW), bg).to(torch.complex128)


def score(model: LearnedPreconditioner, smc, configs: list[torch.Tensor]) -> dict:
    iters, cg_iters, residuals, ratios = [], [], [], []
    with torch.no_grad():
        for c, u in enumerate(configs):
            u = u.to(torch.complex128)
            gen = torch.Generator().manual_seed(c)
            b = torch.randn(u.shape[0] // 4, 1, 4, dtype=torch.complex128, generator=gen)
            apply_a = normal_op(smc, u, M0, torch.device("cpu"))
            apply_m = single_precision_m(model, smc, u)
            t0 = time.perf_counter()
            x, n_m, _ = pcg(apply_a, b, apply_M=apply_m, rtol=RTOL, max_iter=MAX_ITER)
            t_m = time.perf_counter() - t0
            t0 = time.perf_counter()
            _, n_cg, _ = pcg(apply_a, b, rtol=RTOL, max_iter=MAX_ITER)
            t_cg = time.perf_counter() - t0
            iters.append(n_m)
            cg_iters.append(n_cg)
            residuals.append((torch.linalg.vector_norm(b - apply_a(x))
                              / torch.linalg.vector_norm(b)).item())
            if c < TIMED:
                ratios.append(t_m / t_cg)
    gain = np.array(cg_iters) / np.array(iters)
    return {"iterations": iters, "cg_iterations": cg_iters, "gain": float(gain.mean()),
            "gain_err": float(gain.std(ddof=1) / np.sqrt(len(gain))),
            "max_true_residual": max(residuals), "time_ratios": ratios,
            "time_ratio": float(np.median(ratios))}


def main() -> None:
    torch.set_num_threads(4)
    rows = json.loads(OUT.read_text()) if OUT.exists() else []
    done = {(r["channels"], r["layers"], r["fraction"]) for r in rows}
    smc_train, train_cfgs = ensemble(TRAIN_L, N_TRAIN + N_TEST)
    smc_test, test_cfgs = ensemble(TEST_L, N_TEST)
    for channels, layers in ARCHITECTURES:
        for f in FRACTIONS:
            if (channels, layers, f) in done:
                continue
            model, _, seconds = train(smc_train, train_cfgs[:N_TRAIN], M0, fraction=f,
                                      channels=channels, layers=layers)
            torch.save(model.state_dict(),
                       WEIGHTS / f"arch_c{channels}_n{layers}_f{f:.1f}_m{M0:+.2f}.pt")
            n_params = sum(p.numel() for p in model.parameters())
            row = {"channels": channels, "layers": layers, "fraction": f,
                   "n_params": n_params, "train_seconds": seconds}
            row |= score(model.to(torch.complex128), smc_test, test_cfgs)
            rows.append(row)
            OUT.write_text(json.dumps(rows, indent=1))
            print(f"C={channels} layers={layers} f={f}: {n_params:6d} weights, trained "
                  f"{seconds:4.0f} s | gain {row['gain']:.2f} ± {row['gain_err']:.2f} | "
                  f"time vs CG {row['time_ratio']:.2f} | residual "
                  f"{row['max_true_residual']:.1e}", flush=True)


if __name__ == "__main__":
    main()
