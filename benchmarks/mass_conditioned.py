"""Plan T.2: one preconditioner for every bare mass (src.preconditioner.
MassConditionedPreconditioner), against the five per-mass models.

Each training step draws, for every element of the batch, a training configuration and a
mass from MASSES, and applies the loss of learned_preconditioner.py at that mass (same
probes, learning rate and schedule). Two budgets: STEPS, the training of one per-mass
model, and len(MASSES) * STEPS, that of all five together. Scored at every mass on the
fresh L = 16 and 32 test configurations (training_variants.score)."""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch  # noqa: E402

from benchmarks.learned_preconditioner import (  # noqa: E402
    BATCH,
    CHANNELS,
    LAYERS,
    LOW_MODE_FRACTION,
    LR,
    MASSES,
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
)
from benchmarks.training_variants import SCORE_LS, load, score  # noqa: E402
from src.preconditioner import MassConditionedPreconditioner, background  # noqa: E402

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
BUDGETS = {"conditioned": STEPS, "conditioned_long": len(MASSES) * STEPS}
CPU = torch.device("cpu")


def train_conditioned(smc8, configs, steps: int) -> tuple[MassConditionedPreconditioner, float]:
    ei = smc8.edge_index
    data = {(c, m0): (background(ei, u), normal_op(smc8, u, m0, CPU), low_modes(smc8, u, m0))
            for c, u in enumerate(configs) for m0 in MASSES}
    torch.manual_seed(0)
    model = MassConditionedPreconditioner(4, CHANNELS, LAYERS)
    model.base.to(torch.complex64)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    num_nodes = configs[0].shape[0] // 4
    t0 = time.perf_counter()
    for _ in range(steps):
        loss = torch.zeros(())
        for _ in range(BATCH):
            c = int(torch.randint(len(configs), ()))
            m0 = MASSES[int(torch.randint(len(MASSES), ()))]
            bg, apply_a, low = data[c, m0]
            r = torch.randn(num_nodes, 1, 4, dtype=torch.complex64)
            coef = torch.randn(N_LOW, dtype=torch.complex64)
            w = torch.einsum("i, ixcs -> xcs", coef, low)
            f = LOW_MODE_FRACTION
            v = (1 - f) ** 0.5 * r / r.norm() + f ** 0.5 * w / w.norm()
            residual = model.M(apply_a(v), bg, m0) - v
            loss = loss + (residual.abs() ** 2).sum() / (v.abs() ** 2).sum() / BATCH
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model, time.perf_counter() - t0


def main() -> None:
    torch.set_num_threads(4)
    t_start = time.perf_counter()
    smc8, all_8 = ensemble(TRAIN_L, N_TRAIN + N_TEST)
    train_configs = [u.to(torch.complex64) for u in all_8[:N_TRAIN]]
    tests = {L: ensemble(L, N_TEST, seed=TEST_SEED) for L in SCORE_LS}

    models = {"per_mass": {m0: load(torch.load(WEIGHTS / f"m{m0:+.2f}_transport.pt"))
                           for m0 in MASSES}}
    seconds = {}
    for name, steps in BUDGETS.items():
        path = WEIGHTS / f"{name}.pt"
        model = MassConditionedPreconditioner(4, CHANNELS, LAYERS)
        if path.exists():
            saved = torch.load(path)
            model.load_state_dict(saved["state"])
            seconds[name] = saved["seconds"]
        else:
            model, seconds[name] = train_conditioned(smc8, train_configs, steps)
            torch.save({"state": model.state_dict(), "seconds": seconds[name]}, path)
        print(f"{name}: {steps} steps, {seconds[name]:.0f} s", flush=True)
        model = model.to(torch.complex64)
        models[name] = {m0: model.at_mass(m0) for m0 in MASSES}
    scores = score(models, tests, MASSES)
    for key, value in sorted(scores.items()):
        print(f"{key:36s} {value[0]:.2f} +- {value[1]:.2f}", flush=True)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    out = {"budgets": BUDGETS, "train_seconds": seconds, "scores": scores, "commit": commit,
           "wall_seconds": round(time.perf_counter() - t_start, 1)}
    (RESULTS / "mass_conditioned.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"total {out['wall_seconds']} s")


if __name__ == "__main__":
    main()
