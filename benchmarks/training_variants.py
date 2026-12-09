"""Plan T.1, T.5 and the simple form of T.2: can training aim better at what CG needs?

T.1 Unrolled-PCG loss. The standard loss ||M A v - v||^2 / ||v||^2 weights every mode of A
    alike, while CG's iteration count is set by the bottom of the spectrum of M A. The
    unrolled loss runs UNROLL steps of PCG with M from x0 = 0 on b = v (the same mix of noise
    and low modes) and minimises ln(|r_k| / |b|), the convergence rate CG actually sees;
    every step is differentiable in M's weights.

    "mixed" adds the unrolled term, weighted by MIXED_WEIGHT, to the standard loss: alone,
    ten steps can be won by an M that wrecks the convergence after them (short-horizon
    bias), which the standard term forbids.

T.5 Selection by iterations. Every CHECKPOINT_EVERY steps the model is scored by its PCG
    iterations on N_VALIDATION fresh L = 16 configurations (seed VALIDATION_SEED, never used
    for training or testing); "selected" is the best checkpoint, "final" the last.

T.2, simple form. One model, trained at the hardest mass, used at every mass, against the
    per-mass models (any HPD M keeps the solve exact).

Scored on the fresh L = 16 and 32 test configurations at SCORE_MASSES. Claim for T.1,
fixed before the run (plan T.1): the L = 32 gain at m0 = -0.2 rises above the per-mass model's
by more than the spread between training seeds of evaluation_checks.py (E.2)."""
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from benchmarks.learned_preconditioner import (  # noqa: E402
    BATCH,
    CHANNELS,
    LAYERS,
    LOW_MODE_FRACTION,
    LR,
    MASSES,
    MAX_ITER,
    N_LOW,
    N_TEST,
    N_TRAIN,
    STEPS,
    TEST_SEED,
    TRAIN_L,
    WEIGHTS,
    ensemble,
    low_modes,
    normal_op,
    single_precision_m,
)
from src.dirac import pcg  # noqa: E402
from src.preconditioner import LearnedPreconditioner, background, preconditioner_loss  # noqa: E402

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
VARIANT_WEIGHTS = WEIGHTS / "variants"
SCORE_MASSES = (0.2, -0.2)
SCORE_LS = (16, 32)
UNROLL = 10
CHECKPOINT_EVERY = 150
VALIDATION_SEED = 400
N_VALIDATION = 2
LOSSES = ("standard", "unrolled", "mixed")
# the unrolled term's weight in "mixed": its log residual moves by ~0.5 over training, the
# standard loss ends near 0.05, so 0.1 puts the two on one scale
MIXED_WEIGHT = 0.1
CPU = torch.device("cpu")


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


@torch.no_grad()
def pcg_iterations(model: LearnedPreconditioner, smc, u: torch.Tensor, m0: float,
                   b: torch.Tensor) -> int:
    m = single_precision_m(model, smc.edge_index, u, True)
    return pcg(normal_op(smc, u, m0, CPU), b, apply_M=m, rtol=1e-8, max_iter=MAX_ITER)[1]


def validation_score(model, validation, m0: float) -> float:
    smc, configs = validation
    total = 0
    for c, u in enumerate(configs):
        gen = torch.Generator().manual_seed(40_000 + c)
        b = torch.randn(u.shape[0] // 4, 1, 4, dtype=torch.complex128, generator=gen)
        total += pcg_iterations(model, smc, u.to(torch.complex128), m0, b)
    return total


def train_variant(smc8, configs, m0: float, loss_kind: str, validation) -> dict:
    """train() of learned_preconditioner.py with a choice of loss and checkpoints scored on
    the validation configurations."""
    ei = smc8.edge_index
    data = [(background(ei, u), normal_op(smc8, u, m0, CPU), low_modes(smc8, u, m0))
            for u in configs]
    torch.manual_seed(0)
    model = LearnedPreconditioner(len(data[0][0].src), CHANNELS, LAYERS,
                                  init_scale=1 / (2 + m0))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    num_nodes = configs[0].shape[0] // 4
    checkpoints = []
    t0 = time.perf_counter()
    for step in range(1, STEPS + 1):
        loss = torch.zeros(())
        for k in torch.randint(len(data), (BATCH,)).tolist():
            bg, apply_a, low = data[k]
            r = torch.randn(num_nodes, 1, 4, dtype=torch.complex64)
            c = torch.randn(N_LOW, dtype=torch.complex64)
            w = torch.einsum("i, ixcs -> xcs", c, low)
            f = LOW_MODE_FRACTION
            v = (1 - f) ** 0.5 * r / r.norm() + f ** 0.5 * w / w.norm()
            term = torch.zeros(())
            if loss_kind in ("standard", "mixed"):
                term = term + preconditioner_loss(model, bg, v, apply_a(v))
            if loss_kind in ("unrolled", "mixed"):
                weight = MIXED_WEIGHT if loss_kind == "mixed" else 1.0
                term = term + weight * unrolled_log_residual(
                    apply_a, lambda x, bg=bg: model.M(x, bg), v, UNROLL)
            loss = loss + term / BATCH
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % CHECKPOINT_EVERY == 0:
            snapshot = copy.deepcopy(model).to(torch.complex64)
            checkpoints.append((step, validation_score(snapshot, validation, m0),
                                copy.deepcopy(model.state_dict())))
    seconds = time.perf_counter() - t0
    best = min(checkpoints, key=lambda c: c[1])
    return {"final": model.state_dict(), "selected": best[2], "selected_step": best[0],
            "validation": [(s, v) for s, v, _ in checkpoints], "seconds": seconds}


def load(state: dict) -> LearnedPreconditioner:
    model = LearnedPreconditioner(4, CHANNELS, LAYERS)
    model.load_state_dict(state)
    return model.to(torch.complex64)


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


def main() -> None:
    torch.set_num_threads(4)
    t_start = time.perf_counter()
    smc8, all_8 = ensemble(TRAIN_L, N_TRAIN + N_TEST)
    train_configs = [u.to(torch.complex64) for u in all_8[:N_TRAIN]]
    validation = ensemble(16, N_VALIDATION, seed=VALIDATION_SEED)
    tests = {L: ensemble(L, N_TEST, seed=TEST_SEED) for L in SCORE_LS}

    VARIANT_WEIGHTS.mkdir(parents=True, exist_ok=True)
    runs, models = {}, {}
    for m0 in SCORE_MASSES:
        for kind in LOSSES:
            path = VARIANT_WEIGHTS / f"m{m0:+.2f}_{kind}.pt"
            if path.exists():
                run = torch.load(path)
            else:
                run = train_variant(smc8, train_configs, m0, kind, validation)
                torch.save(run, path)
            print(f"m0={m0:+.2f} {kind:8s} | {run['seconds']:.0f} s | selected step "
                  f"{run['selected_step']} | validation {run['validation']}", flush=True)
            runs[f"m{m0:+.2f}.{kind}"] = {k: run[k] for k in ("seconds", "selected_step",
                                                              "validation")}
            for which in ("final", "selected"):
                models.setdefault(f"{kind}_{which}", {})[m0] = load(run[which])
    scores = score(models, tests, SCORE_MASSES)

    # T.2, simple form: the model of the hardest mass at every mass
    per_mass = {m0: load(torch.load(WEIGHTS / f"m{m0:+.2f}_transport.pt")) for m0 in MASSES}
    hardest = min(MASSES)
    shared = {m0: per_mass[hardest] for m0 in MASSES}
    scores.update(score({"per_mass": per_mass, "hardest_mass_model": shared}, tests, MASSES))
    for key, value in sorted(scores.items()):
        print(f"{key:40s} {value[0]:.2f} +- {value[1]:.2f}", flush=True)

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    out = {"unroll": UNROLL, "checkpoint_every": CHECKPOINT_EVERY, "runs": runs,
           "scores": scores, "commit": commit,
           "wall_seconds": round(time.perf_counter() - t_start, 1)}
    (RESULTS / "training_variants.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"total {out['wall_seconds']} s")


if __name__ == "__main__":
    main()
