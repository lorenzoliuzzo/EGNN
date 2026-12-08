"""Are the near-zero modes behind the critical slow-down topological?

For every held-out configuration at L = 8 and 16: the geometric topological charge
Q = sum_p arg(U_p) / 2pi (an integer on the periodic torus), the eigenvalues of the
Wilson-Dirac operator D at m0 = 0, and the lowest eigenvalues of A = D^dag D at
m0 = -0.2. Since D(m0) = D(0) + m0, a real eigenvalue r of D(0) makes D(m0) singular at
m0 = -r: the configuration's own critical mass. The index theorem predicts |Q| real
modes per flavour on the physical branch (Re r < 1, away from the doublers near 2, 4);
the reducible 4x4 spinor carries two flavours, so 2|Q|. Extra real modes may come in pairs
of opposite chirality, so the sharp statement is the chirality-weighted count
sum sign(v^dag gamma5 v) = 2Q (up to an overall sign convention). Near m0 = -0.2 the
smallest eigenvalue of A should then be about (m0 - m_c)^2 for the closest real mode."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from benchmarks.learned_preconditioner import N_TEST, N_TRAIN, TRAIN_L, ensemble  # noqa: E402
from src.dirac import WilsonDiracOperator  # noqa: E402
from src.hmc import StandardModelHMC  # noqa: E402

RESULTS = Path(__file__).parent.parent / "results"
VOLUMES = (8, 16)
M0 = -0.2
# real modes of D: the imaginary part vanishes to rounding (gamma5-hermiticity pairs the
# rest into complex-conjugate pairs)
IMAG_TOL = 1e-8
PHYSICAL_BRANCH = 1.0
# The 2D chirality i gamma_1 gamma_2, not the 4D gamma_5: with only gamma_1, gamma_2 active
# the 4x4 spinor holds two 2D flavours of opposite 4D chirality, so gamma_5 cancels them.
_GAMMAS = WilsonDiracOperator().gammas.to(torch.complex128).numpy()
CHIRALITY = 1j * _GAMMAS[0] @ _GAMMAS[1]


def topological_charge(plaq_idx: torch.Tensor, u: torch.Tensor) -> float:
    u_p = u[plaq_idx][..., 0, 0]
    loop = u_p[:, 0]
    for i in range(1, u_p.shape[1]):
        loop = u_p[:, i] * loop
    return float(torch.angle(loop).sum() / (2 * torch.pi))


def dense_dirac(smc: StandardModelHMC, u: torch.Tensor, m0: float) -> np.ndarray:
    n = u.shape[0] // 4
    dirac = WilsonDiracOperator(y=0.0, bare_mass=m0).to(torch.complex128)
    phi = torch.zeros(n, 2, dtype=torch.complex128)
    eye = torch.eye(4 * n, dtype=torch.complex128)
    cols = [dirac(eye[:, j].reshape(n, 1, 4), phi, smc.edge_index, smc.edge_dirs, u,
                  smc.is_fwd).reshape(-1) for j in range(4 * n)]
    return torch.stack(cols, dim=1).numpy()


def main() -> None:
    torch.set_num_threads(4)
    rows = []
    for L in VOLUMES:
        smc, configs = ensemble(L, N_TRAIN + N_TEST) if L == TRAIN_L else ensemble(L, N_TEST)
        for c, u in enumerate(configs):
            u = u.to(torch.complex128)
            q = topological_charge(smc.plaq_idx, u)
            d0 = dense_dirac(smc, u, 0.0)
            ev, vec = np.linalg.eig(d0)
            keep = (np.abs(ev.imag) < IMAG_TOL) & (ev.real < PHYSICAL_BRANCH)
            order = np.argsort(ev.real[keep])
            real = ev.real[keep][order]
            modes = vec[:, keep][:, order].T.reshape(len(real), d0.shape[0] // 4, 4)
            chirality = np.array([np.einsum("xa,ab,xb->", m.conj(), CHIRALITY, m).real
                                  / np.vdot(m, m).real for m in modes])
            index = int(np.sign(chirality).sum()) if len(real) else 0
            closest = float(np.min(np.abs(M0 + real))) if len(real) else float("nan")
            d = d0 + M0 * np.eye(d0.shape[0])
            lam_a = np.linalg.eigvalsh(d.conj().T @ d)
            row = {"L": L, "config": c, "Q": q, "n_real_physical": int(len(real)),
                   "chirality": chirality.tolist(), "index": index,
                   "closest_mc_distance": closest,
                   "real_physical": real.tolist(), "critical_m0": (-real).tolist(),
                   "lowest_A": lam_a[:6].tolist(),
                   "gap_ratio": float(lam_a[2] / lam_a[0])}
            rows.append(row)
            print(f"L={L:2d} cfg {c:2d}  Q {q:+.0f}  index {index:+d}  real modes {len(real)}  "
                  f"(m0-m_c)^2 {closest ** 2:.2e}  "
                  f"m_c {', '.join(f'{-r:+.3f}' for r in real) or '-'}  "
                  f"lambda_1..3(A) {lam_a[0]:.2e} {lam_a[1]:.2e} {lam_a[2]:.2e}", flush=True)
    (RESULTS / "topology_low_modes.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
