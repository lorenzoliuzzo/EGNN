"""Plan T.3 and T.4: training at the scale and on the subspace where the preconditioner is used.

T.3 Fine-tune at L = 16. The per-mass models are trained at L = 8, whose lowest modes are
    not those of the larger lattices they are used on. Starting from them, FT_STEPS more
    steps at FT_LR on N_FT fresh L = 16 configurations, with the low-mode probes from a
    Lanczos eigensolver (lanczos_low_modes) in place of the dense one, which stops at
    L = 16. Against the starting model at L = 16 and 32.

T.4 Train on the deflated complement. With the k lowest eigenvectors of A deflated
    exactly (benchmarks/deflation.py), M only needs to act on the rest. A model trained at
    L = 8 on A restricted to the complement of its K_TRAIN lowest modes (probes from the
    next N_LOW modes and noise, both projected) is used with deflation of the K_EVAL lowest
    modes at L = 16, the setting of D.3 (k = 32, about one mode per 8 sites at both
    sizes), against the current model with the same deflation. At m0 = -0.2 only."""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from benchmarks.deflation import deflated_solve  # noqa: E402
from benchmarks.learned_preconditioner import (  # noqa: E402
    BATCH,
    CHANNELS,
    LAYERS,
    LOW_MODE_FRACTION,
    LR,
    MAX_ITER,
    N_LOW,
    N_TEST,
    N_TRAIN,
    STEPS,
    TEST_SEED,
    TRAIN_L,
    WEIGHTS,
    ensemble,
    normal_op,
    single_precision_m,
)
from benchmarks.training_variants import SCORE_LS, load, score  # noqa: E402
from src.dirac import pcg  # noqa: E402
from src.preconditioner import LearnedPreconditioner, background  # noqa: E402

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
FT_MASSES = (0.2, -0.2)
FT_L = 16
N_FT = 8
FT_SEED = 600
FT_STEPS = 300
FT_LR = 1e-3
LANCZOS_STEPS = 200
DEFLATION_M0 = -0.2
K_TRAIN = 8
K_EVAL = 32
CPU = torch.device("cpu")


def lanczos_low_modes(apply_a, shape: tuple[int, ...], k: int, steps: int,
                      seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """The k lowest Ritz pairs of a Hermitian operator from `steps` Lanczos iterations with
    full reorthogonalisation (the basis is small enough to keep): (values [k],
    vectors [k, *shape])."""
    n = int(np.prod(shape))
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(n, dtype=torch.complex128, generator=gen)
    q = q / q.norm()
    basis, alphas, betas = [q], [], []
    for j in range(steps):
        w = apply_a(basis[-1].reshape(shape)).reshape(-1)
        alpha = torch.vdot(basis[-1], w).real
        stack = torch.stack(basis, 1)
        w = w - stack @ (stack.conj().T @ w)
        w = w - stack @ (stack.conj().T @ w)
        alphas.append(alpha)
        beta = w.norm()
        if j == steps - 1 or beta < 1e-12:
            break
        betas.append(beta)
        basis.append(w / beta)
    m = len(alphas)
    t = torch.diag(torch.tensor(alphas, dtype=torch.float64))
    off = torch.tensor(betas[:m - 1], dtype=torch.float64)
    t = t + torch.diag(off, 1) + torch.diag(off, -1)
    values, vectors = torch.linalg.eigh(t)
    ritz = torch.stack(basis[:m], 1) @ vectors[:, :k].to(torch.complex128)
    return values[:k], ritz.T.reshape(k, *shape)


def finetune(model: LearnedPreconditioner, smc, configs, m0: float) -> tuple[LearnedPreconditioner, float]:
    ei = smc.edge_index
    data = []
    for c, u in enumerate(configs):
        apply64 = normal_op(smc, u.to(torch.complex128), m0, CPU)
        _, low = lanczos_low_modes(apply64, (u.shape[0] // 4, 1, 4), N_LOW, LANCZOS_STEPS,
                                   seed=c)
        u32 = u.to(torch.complex64)
        data.append((background(ei, u32), normal_op(smc, u32, m0, CPU),
                     low.to(torch.complex64)))
    torch.manual_seed(1)
    opt = torch.optim.Adam(model.parameters(), lr=FT_LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, FT_STEPS)
    num_nodes = configs[0].shape[0] // 4
    t0 = time.perf_counter()
    for _ in range(FT_STEPS):
        loss = torch.zeros(())
        for k in torch.randint(len(data), (BATCH,)).tolist():
            bg, apply_a, low = data[k]
            r = torch.randn(num_nodes, 1, 4, dtype=torch.complex64)
            coef = torch.randn(N_LOW, dtype=torch.complex64)
            w = torch.einsum("i, ixcs -> xcs", coef, low)
            f = LOW_MODE_FRACTION
            v = (1 - f) ** 0.5 * r / r.norm() + f ** 0.5 * w / w.norm()
            residual = model.M(apply_a(v), bg) - v
            loss = loss + (residual.abs() ** 2).sum() / (v.abs() ** 2).sum() / BATCH
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model, time.perf_counter() - t0


def dense_modes(apply_a, shape: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    n = int(np.prod(shape))
    basis = torch.eye(n, dtype=torch.complex128).reshape(n, *shape)
    a = torch.stack([apply_a(e).reshape(-1) for e in basis], dim=1)
    return torch.linalg.eigh((a + a.mH) / 2)


def train_deflated(smc8, configs, m0: float) -> tuple[LearnedPreconditioner, float]:
    """train() of learned_preconditioner.py on the complement of the K_TRAIN lowest modes:
    probes from noise and the next N_LOW modes, projected, and M seen through P M P."""
    ei = smc8.edge_index
    data = []
    shape = (configs[0].shape[0] // 4, 1, 4)
    for u in configs:
        values, vectors = dense_modes(normal_op(smc8, u.to(torch.complex128), m0, CPU), shape)
        w_low = vectors[:, :K_TRAIN].to(torch.complex64)
        nxt = vectors[:, K_TRAIN:K_TRAIN + N_LOW].T.reshape(N_LOW, *shape).to(torch.complex64)
        u32 = u.to(torch.complex64)
        data.append((background(ei, u32), normal_op(smc8, u32, m0, CPU), w_low, nxt))
    torch.manual_seed(0)
    model = LearnedPreconditioner(4, CHANNELS, LAYERS, init_scale=1 / (2 + m0))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    t0 = time.perf_counter()
    for _ in range(STEPS):
        loss = torch.zeros(())
        for k in torch.randint(len(data), (BATCH,)).tolist():
            bg, apply_a, w_low, nxt = data[k]

            def project(v: torch.Tensor, w_low=w_low) -> torch.Tensor:
                f = v.reshape(-1)
                return (f - w_low @ (w_low.conj().T @ f)).reshape(shape)

            r = project(torch.randn(shape, dtype=torch.complex64))
            coef = torch.randn(N_LOW, dtype=torch.complex64)
            w = torch.einsum("i, ixcs -> xcs", coef, nxt)
            f = LOW_MODE_FRACTION
            v = (1 - f) ** 0.5 * r / r.norm() + f ** 0.5 * w / w.norm()
            residual = project(model.M(project(apply_a(v)), bg)) - v
            loss = loss + (residual.abs() ** 2).sum() / (v.abs() ** 2).sum() / BATCH
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model, time.perf_counter() - t0


def deflation_scores(models: dict, smc, configs, m0: float) -> dict:
    gains = {name: [] for name in ("deflation_only", *models)}
    shape = (configs[0].shape[0] // 4, 1, 4)
    for c, u in enumerate(configs):
        u = u.to(torch.complex128)
        apply_a = normal_op(smc, u, m0, CPU)
        values, vectors = dense_modes(apply_a, shape)
        w, lam = vectors[:, :K_EVAL], values[:K_EVAL].to(torch.complex128)
        gen = torch.Generator().manual_seed(60_000 + c)
        b = torch.randn(shape, dtype=torch.complex128, generator=gen)
        with torch.no_grad():
            cg = pcg(apply_a, b, rtol=1e-8, max_iter=MAX_ITER)[1]
            gains["deflation_only"].append(cg / deflated_solve(apply_a, b, w, lam, None)[1])
            for name, model in models.items():
                m = single_precision_m(model, smc.edge_index, u, True)
                gains[name].append(cg / deflated_solve(apply_a, b, w, lam, m)[1])
    return {name: [float(np.mean(g)), float(np.std(g, ddof=1) / np.sqrt(len(g)))]
            for name, g in gains.items()}


def main() -> None:
    torch.set_num_threads(4)
    t_start = time.perf_counter()
    smc8, all_8 = ensemble(TRAIN_L, N_TRAIN + N_TEST)
    smc16, ft_configs = ensemble(FT_L, N_FT, seed=FT_SEED)
    tests = {L: ensemble(L, N_TEST, seed=TEST_SEED) for L in SCORE_LS}
    out = {"ft_steps": FT_STEPS, "ft_lr": FT_LR, "n_ft": N_FT, "lanczos_steps": LANCZOS_STEPS,
           "k_train": K_TRAIN, "k_eval": K_EVAL, "seconds": {}}

    base, tuned = {}, {}
    for m0 in FT_MASSES:
        path = WEIGHTS / "variants" / f"m{m0:+.2f}_finetuned_L{FT_L}.pt"
        state = torch.load(WEIGHTS / f"m{m0:+.2f}_transport.pt")
        base[m0] = load(state)
        if path.exists():
            saved = torch.load(path)
        else:
            model = LearnedPreconditioner(4, CHANNELS, LAYERS)
            model.load_state_dict(state)
            model, secs = finetune(model.to(torch.complex64), smc16, ft_configs, m0)
            saved = {"state": model.state_dict(), "seconds": secs}
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(saved, path)
        out["seconds"][f"finetune.m{m0:+.2f}"] = saved["seconds"]
        tuned[m0] = load(saved["state"])
        print(f"fine-tuned m0={m0:+.2f} in {saved['seconds']:.0f} s", flush=True)
    out["t3"] = score({"base": base, "finetuned": tuned}, tests, FT_MASSES)

    path = WEIGHTS / "variants" / f"m{DEFLATION_M0:+.2f}_deflated_k{K_TRAIN}.pt"
    if path.exists():
        saved = torch.load(path)
    else:
        model, secs = train_deflated(smc8, [u.to(torch.complex64) for u in all_8[:N_TRAIN]],
                                     DEFLATION_M0)
        saved = {"state": model.state_dict(), "seconds": secs}
        torch.save(saved, path)
    out["seconds"]["deflated"] = saved["seconds"]
    smc, configs = tests[16]
    out["t4"] = deflation_scores({"current": base[DEFLATION_M0], "trained_deflated":
                                  load(saved["state"])}, smc, configs, DEFLATION_M0)
    for section in ("t3", "t4"):
        for key, value in out[section].items():
            print(f"{section} {key:32s} {value[0]:.2f} +- {value[1]:.2f}", flush=True)
    out["commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                   capture_output=True, text=True).stdout.strip()
    out["wall_seconds"] = round(time.perf_counter() - t_start, 1)
    (RESULTS / "finetune_deflated.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"total {out['wall_seconds']} s")


if __name__ == "__main__":
    main()
