"""Can the loss see the low modes? Diagnosis D.1 of plans/2026-12-08-cheaper-networks-*.

The loss ||M A v - v||^2 / ||v||^2 on random v weights every eigenvector of A equally, so
the few near-zero modes that set the cost near m_c are a fraction ~2/(4V) of it. Here the
training vectors mix random noise with a random combination of the N_LOW lowest
eigenvectors of A on each training configuration,

    v = sqrt(1 - f) r/|r| + sqrt(f) w/|w|,    w = sum_i c_i e_i,  c_i complex normal,

for low-mode fractions f in FRACTIONS; f = 0 is the current training. Same network, data,
steps and optimiser as benchmarks/learned_preconditioner.py; trained on the CPU (the GPU
is shared). Scored by PCG iterations against plain CG on the held-out configurations at
L = 8, 16, 32, and by the spectrum of K^dag A K on one L = 16 configuration."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from benchmarks.critical_spectrum import dense  # noqa: E402
from benchmarks.learned_preconditioner import (  # noqa: E402
    BATCH,
    CHANNELS,
    LAYERS,
    LR,
    MAX_ITER,
    N_TEST,
    N_TRAIN,
    RTOL,
    STEPS,
    TRAIN_L,
    WEIGHTS,
    ensemble,
    normal_op,
)
from src.dirac import pcg  # noqa: E402
from src.preconditioner import (  # noqa: E402
    LearnedPreconditioner,
    background,
    preconditioner_loss,
)

RESULTS = Path(__file__).parent.parent / "results"
MASSES = (0.2, -0.15, -0.2)
FRACTIONS = (0.5, 0.9)
N_LOW = 16
VOLUMES = (8, 16, 32)
CPU = torch.device("cpu")


def low_modes(smc, u: torch.Tensor, m0: float) -> torch.Tensor:
    n = u.shape[0] // 4
    a = dense(normal_op(smc, u.to(torch.complex128), m0, CPU), n)
    _, vec = torch.linalg.eigh((a + a.conj().T) / 2)
    return vec[:, :N_LOW].T.reshape(N_LOW, n, 1, 4).to(torch.complex64)


def train(smc, configs: list[torch.Tensor], m0: float, fraction: float,
          channels: int = CHANNELS, layers: int = LAYERS) -> tuple[LearnedPreconditioner, float]:
    data = [(background(smc.edge_index, u, True), normal_op(smc, u, m0, CPU),
             low_modes(smc, u, m0)) for u in configs]
    torch.manual_seed(0)
    model = LearnedPreconditioner(data[0][0].n_hops, channels, layers, init_scale=1 / (2 + m0))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    num_nodes = configs[0].shape[0] // 4
    t0 = time.perf_counter()
    for _ in range(STEPS):
        loss = torch.zeros(())
        for k in torch.randint(len(data), (BATCH,)).tolist():
            bg, apply_a, low = data[k]
            r = torch.randn(num_nodes, 1, 4, dtype=torch.complex64)
            c = torch.randn(N_LOW, dtype=torch.complex64)
            w = torch.einsum("i, ixcs -> xcs", c, low)
            v = (1 - fraction) ** 0.5 * r / r.norm() + fraction ** 0.5 * w / w.norm()
            loss = loss + preconditioner_loss(model, bg, v, apply_a(v)) / BATCH
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model, time.perf_counter() - t0


def iterations(model: LearnedPreconditioner | None, smc, u: torch.Tensor, m0: float,
               seed: int) -> int:
    u = u.to(torch.complex128)
    n = u.shape[0] // 4
    gen = torch.Generator().manual_seed(seed)
    b = torch.randn(n, 1, 4, dtype=torch.complex128, generator=gen)
    apply_m = None if model is None else model.apply_M(background(smc.edge_index, u, True))
    _, n_iter, _ = pcg(normal_op(smc, u, m0, CPU), b, apply_M=apply_m, rtol=RTOL,
                       max_iter=MAX_ITER)
    return n_iter


def spectrum(model: LearnedPreconditioner, smc, u: torch.Tensor, m0: float) -> dict:
    u = u.to(torch.complex128)
    n = u.shape[0] // 4
    bg = background(smc.edge_index, u, True)
    with torch.no_grad():
        a = dense(normal_op(smc, u, m0, CPU), n)
        k = dense(lambda v: model.K(v, bg), n)
    h = k.conj().T @ a @ k
    lam = torch.linalg.eigvalsh((h + h.conj().T) / 2).numpy()
    return {"kappa": float(lam[-1] / lam[0]), "lowest": lam[:4].tolist(),
            "highest": float(lam[-1]), "kappa_without_2": float(lam[-1] / lam[2])}


def main() -> None:
    torch.set_num_threads(4)
    smc8, all_8 = ensemble(TRAIN_L, N_TRAIN + N_TEST)
    train_cfgs = [u.to(torch.complex64) for u in all_8[:N_TRAIN]]
    tests = {8: (smc8, all_8[N_TRAIN:])}
    for L in VOLUMES[1:]:
        tests[L] = ensemble(L, N_TEST)
    rows = []
    for m0 in MASSES:
        models = {}
        base = LearnedPreconditioner(4, CHANNELS, LAYERS)
        base.load_state_dict(torch.load(WEIGHTS / f"m{m0:+.2f}_transport.pt"))
        models[0.0] = base.to(torch.complex128)
        for f in FRACTIONS:
            model, seconds = train(smc8, train_cfgs, m0, f)
            torch.save(model.state_dict(), WEIGHTS / f"lowmode_f{f:.1f}_m{m0:+.2f}.pt")
            models[f] = model.to(torch.complex128)
            print(f"m0={m0:+.2f} f={f}: trained in {seconds:.0f} s", flush=True)
        for f, model in models.items():
            smc16, cfg16 = tests[16]
            spec = spectrum(model, smc16, cfg16[-1], m0)
            for L, (smc, cfgs) in tests.items():
                cg = [iterations(None, smc, u, m0, c) for c, u in enumerate(cfgs)]
                pc = [iterations(model, smc, u, m0, c) for c, u in enumerate(cfgs)]
                ratio = np.array(cg) / np.array(pc)
                row = {"m0": m0, "fraction": f, "L": L, "cg": cg, "pcg": pc,
                       "gain": float(ratio.mean()),
                       "gain_err": float(ratio.std(ddof=1) / np.sqrt(len(ratio)))}
                if L == 16:
                    row["spectrum_L16"] = spec
                rows.append(row)
                print(f"m0={m0:+.2f} f={f:.1f} L={L:2d}  gain {row['gain']:.2f} "
                      f"± {row['gain_err']:.2f}  median PCG {np.median(pc):.0f}  "
                      f"CG {np.median(cg):.0f}"
                      + (f"  kappa(K'AK) L16 {spec['kappa']:.0f}, without 2 lowest "
                         f"{spec['kappa_without_2']:.1f}" if L == 16 else ""), flush=True)
            (RESULTS / "lowmode_loss.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
