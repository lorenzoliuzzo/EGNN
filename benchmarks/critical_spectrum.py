"""Why the learned preconditioner's gain shrinks toward the critical mass.

For one held-out configuration per volume and the trained transport models, build the
dense normal operator A = D^dag D and the dense K, then compare the spectrum of A with
that of the preconditioned K^dag A K (the same spectrum as M A, M = K K^dag):
condition numbers, how many eigenvalues sit near the bottom, how many lattice sites the
slowest modes spread over (participation ratio of the mode K z), and the condition
number left after the k lowest modes are taken out exactly, the bound that deflation or
a coarse grid could reach. CG iterations scale like sqrt(kappa)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from benchmarks.learned_preconditioner import (  # noqa: E402
    N_TEST,
    N_TRAIN,
    TRAIN_L,
    V1_CHANNELS,
    V1_LAYERS,
    V1_WEIGHTS,
    ensemble,
    normal_op,
)
from src.preconditioner import LearnedPreconditioner, background  # noqa: E402

RESULTS = Path(__file__).parent.parent / "results"
VOLUMES = (8, 16, 32)
MASSES = (0.2, -0.2)
DEFLATE = (0, 1, 2, 4, 8, 16, 32, 64)


def dense(apply, n: int) -> torch.Tensor:
    eye = torch.eye(4 * n, dtype=torch.complex128)
    cols = [apply(eye[:, j].reshape(n, 1, 4)).reshape(-1) for j in range(4 * n)]
    return torch.stack(cols, dim=1)


def participation(vec: torch.Tensor, n: int) -> float:
    weight = vec.reshape(n, 4).abs().pow(2).sum(dim=1)
    weight = weight / weight.sum()
    return (1.0 / weight.pow(2).sum()).item() / n


def main() -> None:
    torch.set_num_threads(4)
    rows = []
    for L in VOLUMES:
        smc, configs = ensemble(L, N_TRAIN + N_TEST) if L == TRAIN_L else ensemble(L, N_TEST)
        u = configs[-1].to(torch.complex128)
        n = u.shape[0] // 4
        bg = background(smc.edge_index, u, equivariant=True)
        for m0 in MASSES:
            model = LearnedPreconditioner(len(bg.src), V1_CHANNELS, V1_LAYERS)
            model.load_state_dict(torch.load(V1_WEIGHTS / f"m{m0:+.2f}_transport.pt"))
            model = model.to(torch.complex128)
            with torch.no_grad():
                a = dense(normal_op(smc, u, m0, torch.device("cpu")), n)
                k = dense(lambda v: model.K(v, bg), n)
            a = (a + a.conj().T) / 2
            h = k.conj().T @ a @ k
            h = (h + h.conj().T) / 2
            lam_a = torch.linalg.eigvalsh(a).numpy()
            lam_h, vec_h = torch.linalg.eigh(h)
            lam_h = lam_h.numpy()
            slow = k @ vec_h[:, :4]
            row = {
                "L": L, "m0": m0,
                "kappa_A": float(lam_a[-1] / lam_a[0]),
                "kappa_MA": float(lam_h[-1] / lam_h[0]),
                "n_below_10min_A": int((lam_a < 10 * lam_a[0]).sum()),
                "n_below_10min_MA": int((lam_h < 10 * lam_h[0]).sum()),
                "participation_slowest_MA": [participation(slow[:, j], n) for j in range(4)],
                "deflated_kappa_MA": {d: float(lam_h[-1] / lam_h[d]) for d in DEFLATE},
                "deflated_kappa_A": {d: float(lam_a[-1] / lam_a[d]) for d in DEFLATE},
                "lowest_MA": lam_h[:8].tolist(),
                "highest_MA": float(lam_h[-1]),
            }
            rows.append(row)
            print(f"L={L:2d} m0={m0:+.2f}  kappa A {row['kappa_A']:9.1f}  MA "
                  f"{row['kappa_MA']:7.1f}  ratio {row['kappa_A'] / row['kappa_MA']:5.1f}  "
                  f"modes<10min A {row['n_below_10min_A']:3d} MA {row['n_below_10min_MA']:3d}  "
                  f"PR slowest {np.mean(row['participation_slowest_MA']):.2f}  "
                  "deflated kappa MA "
                  + " ".join(f"{d}:{row['deflated_kappa_MA'][d]:.0f}" for d in DEFLATE),
                  flush=True)
    (RESULTS / "critical_spectrum.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
