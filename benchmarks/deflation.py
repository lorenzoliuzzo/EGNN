"""Diagnosis D.3: exact deflation of the lowest modes, with and without the learned M.

With W the k lowest eigenvectors of A = D^dag D (A W = W Lambda, W^dag W = 1) and
P = 1 - W W^dag, the solution splits exactly as x = W Lambda^-1 W^dag b + x_perp, where
x_perp solves A x_perp = P b on the complement. PCG on the complement uses the
preconditioner P M P (Hermitian, positive definite there), so the answer is unchanged;
only the iterations move. Near m_c the few isolated modes are topological (D.2), so a
small k should take most of the slow-down away; the band behind them grows with V (the
critical-spectrum measurement), which bounds what a fixed k can do. The eigenvectors
come from a dense eigensolve, the cheapest exact choice at these volumes; in HMC they
change with every update, a cost this measurement leaves out."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from benchmarks.critical_spectrum import dense  # noqa: E402
from benchmarks.learned_preconditioner import (  # noqa: E402
    MAX_ITER,
    N_TEST,
    N_TRAIN,
    RTOL,
    TRAIN_L,
    V1_CHANNELS,
    V1_LAYERS,
    V1_WEIGHTS,
    ensemble,
    normal_op,
)
from src.dirac import pcg  # noqa: E402
from src.preconditioner import LearnedPreconditioner, background  # noqa: E402

RESULTS = Path(__file__).parent.parent / "results"
M0 = -0.2
KS = (0, 2, 8, 32)
CONFIGS = {8: 10, 16: 10, 32: 5}
CPU = torch.device("cpu")


def deflated_solve(apply_a, b: torch.Tensor, w: torch.Tensor, lam: torch.Tensor,
                   apply_m) -> tuple[torch.Tensor, int]:
    shape = b.shape
    flat = b.reshape(-1)

    def project(v: torch.Tensor) -> torch.Tensor:
        f = v.reshape(-1)
        return (f - w @ (w.conj().T @ f)).reshape(shape)

    low = (w @ ((w.conj().T @ flat) / lam)).reshape(shape)
    m = None if apply_m is None else (lambda v: project(apply_m(project(v))))
    x_perp, n_iter, _ = pcg(apply_a, project(b), apply_M=m, rtol=RTOL, max_iter=MAX_ITER)
    return low + project(x_perp), n_iter


def main() -> None:
    torch.set_num_threads(4)
    model = LearnedPreconditioner(4, V1_CHANNELS, V1_LAYERS)
    model.load_state_dict(torch.load(V1_WEIGHTS / f"m{M0:+.2f}_transport.pt"))
    model = model.to(torch.complex128)
    # resumable: the L = 32 eigensolves are large enough to be stopped under memory
    # pressure, so every finished configuration is saved and skipped on the next run
    out = RESULTS / "deflation.json"
    rows = json.loads(out.read_text()) if out.exists() else []
    done = {(r["L"], r["config"]) for r in rows}
    for L, n_cfg in CONFIGS.items():
        if all((L, c) in done for c in range(n_cfg)):
            continue
        smc, cfgs = ensemble(L, N_TRAIN + N_TEST) if L == TRAIN_L else ensemble(L, N_TEST)
        cfgs = cfgs[N_TRAIN:] if L == TRAIN_L else cfgs
        for c, u in enumerate(cfgs[:n_cfg]):
            if (L, c) in done:
                continue
            u = u.to(torch.complex128)
            n = u.shape[0] // 4
            apply_a = normal_op(smc, u, M0, CPU)
            a = dense(apply_a, n)
            lam_all, vec_all = torch.linalg.eigh((a + a.conj().T) / 2)
            del a
            gen = torch.Generator().manual_seed(c)
            b = torch.randn(n, 1, 4, dtype=torch.complex128, generator=gen)
            x_cg, n_cg, _ = pcg(apply_a, b, rtol=RTOL, max_iter=MAX_ITER)
            apply_m = model.apply_M(background(smc.edge_index, u, True))
            for k in KS:
                w, lam = vec_all[:, :k], lam_all[:k]
                for name, m in (("cg", None), ("transport", apply_m)):
                    x, n_iter = deflated_solve(apply_a, b, w, lam, m)
                    err = ((x - x_cg).norm() / x_cg.norm()).item()
                    rows.append({"L": L, "config": c, "k": k, "solver": name,
                                 "iterations": n_iter, "cg_iterations": n_cg,
                                 "x_rel_err": err})
            line = "  ".join(f"k={k}: CG {r_cg['iterations']}/M {r_m['iterations']}"
                             for k in KS
                             for r_cg, r_m in [[r for r in rows[-2 * len(KS):]
                                                if r["k"] == k]])
            print(f"L={L:2d} cfg {c}  plain CG {n_cg}  {line}", flush=True)
            out.write_text(json.dumps(rows, indent=1))
    for L in CONFIGS:
        for k in KS:
            for name in ("cg", "transport"):
                sel = [r for r in rows if r["L"] == L and r["k"] == k and r["solver"] == name]
                gain = np.array([r["cg_iterations"] / r["iterations"] for r in sel])
                print(f"L={L:2d} k={k:2d} {name:9s} gain over plain CG {gain.mean():5.2f} "
                      f"± {gain.std(ddof=1) / np.sqrt(len(gain)):.2f}  max |x - x_CG| / |x| "
                      f"{max(r['x_rel_err'] for r in sel):.1e}")


if __name__ == "__main__":
    main()
