"""Plan E.1 (= 1.3): the learned preconditioner against even-odd preconditioning, the
standard classical trick, alone and combined (src.evenodd).

Even-odd HMC inverts S^dag S on the odd sites in place of D^dag D, so each is "the solve"
of its own simulation, and one application of either costs the same four half-lattice
(two full-lattice) hops. Five solvers, on the test configurations of
learned_preconditioner.py (2D U(1), beta = 2), at every mass:

  cg           CG on D^dag D
  learned      PCG on D^dag D with the existing learned M
  eo           CG on S^dag S
  eo_transfer  PCG on S^dag S with the existing M restricted to the odd sites, P_o M P_o
               (Hermitian positive definite like M, so still exact); no retraining
  eo_learned   PCG on S^dag S with a model of the same architecture trained on S^dag S

Claim, fixed before the run (plan E.1): the learned M still gains over even-odd CG.
Holds if eo_learned / eo exceeds 1 with its error excluding 1 at L = 32, m0 = -0.2.

Jacobi preconditioning is not a baseline: the diagonal of D^dag D is constant for the
Wilson operator, so it only rescales and leaves CG's iterations unchanged."""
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
    BETA,
    CHANNELS,
    LAYERS,
    LOW_MODE_FRACTION,
    LR,
    MASSES,
    MAX_ITER,
    N_LOW,
    N_TEST,
    N_TRAIN,
    RTOL,
    STEPS,
    TEST_SEED,
    TIMED_CONFIGS,
    TIMING_REPEATS,
    TRAIN_L,
    VOLUMES,
    WEIGHTS,
    ensemble,
    normal_op,
    single_precision_m,
)
from src.dirac import WilsonDiracOperator, pcg  # noqa: E402
from src.evenodd import EvenOddWilson  # noqa: E402
from src.preconditioner import LearnedPreconditioner, background  # noqa: E402

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
EO_WEIGHTS = WEIGHTS / "even_odd"
SOLVERS = ("cg", "learned", "eo", "eo_transfer", "eo_learned")
TIMED_L = 32


def even_odd(smc, u: torch.Tensor, m0: float, L: int) -> EvenOddWilson:
    dirac = WilsonDiracOperator(y=0.0, bare_mass=m0).to(u.dtype)
    return EvenOddWilson(dirac, smc.edge_index, smc.edge_dirs, smc.is_fwd, u, (L, L))


def eo_low_modes(eo: EvenOddWilson) -> torch.Tensor:
    m = 4 * len(eo.odd)
    basis = torch.eye(m, dtype=torch.complex128).reshape(m, len(eo.odd), 1, 4)
    a = torch.stack([eo.normal(e).reshape(-1) for e in basis], dim=1)
    _, vec = torch.linalg.eigh((a + a.mH) / 2)
    return vec[:, :N_LOW].T.reshape(N_LOW, len(eo.odd), 1, 4).to(torch.complex64)


def train_eo(smc, configs: list[torch.Tensor], m0: float) -> tuple[LearnedPreconditioner, float]:
    """train() of learned_preconditioner.py with S^dag S in place of D^dag D and M seen
    through the odd sites: same seed, steps, batch, schedule and low-mode fraction."""
    ei = smc.edge_index
    data = []
    for u in configs:
        eo64 = even_odd(smc, u.to(torch.complex64), m0, TRAIN_L)
        low = eo_low_modes(even_odd(smc, u.to(torch.complex128), m0, TRAIN_L))
        data.append((background(ei, u.to(torch.complex64)), eo64, low))
    torch.manual_seed(0)
    model = LearnedPreconditioner(len(data[0][0].src), CHANNELS, LAYERS,
                                  init_scale=1 / (2 + m0))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    n_odd = len(data[0][1].odd)
    t0 = time.perf_counter()
    for _ in range(STEPS):
        loss = torch.zeros(())
        for k in torch.randint(len(data), (BATCH,)).tolist():
            bg, eo, low = data[k]
            r = torch.randn(n_odd, 1, 4, dtype=torch.complex64)
            c = torch.randn(N_LOW, dtype=torch.complex64)
            w = torch.einsum("i, ixcs -> xcs", c, low)
            f = LOW_MODE_FRACTION
            v = (1 - f) ** 0.5 * r / r.norm() + f ** 0.5 * w / w.norm()
            pred = model.M(eo.embed(eo.normal(v)), bg)[eo.odd]
            loss = loss + ((pred - v).abs() ** 2).sum() / (v.abs() ** 2).sum() / BATCH
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model, time.perf_counter() - t0


def load_full_model(m0: float) -> LearnedPreconditioner:
    model = LearnedPreconditioner(4, CHANNELS, LAYERS)
    model.load_state_dict(torch.load(WEIGHTS / f"m{m0:+.2f}_transport.pt"))
    return model.to(torch.complex64)


def restricted(apply_m, eo: EvenOddWilson):
    return lambda v: apply_m(eo.embed(v))[eo.odd]


@torch.no_grad()
def solve(apply_a, b, apply_m, timed: bool) -> tuple[int, float, float | None]:
    runs = TIMING_REPEATS if timed else 1
    best = None
    for _ in range(runs):
        t0 = time.perf_counter()
        x, n_iter, _ = pcg(apply_a, b, apply_M=apply_m, rtol=RTOL, max_iter=MAX_ITER)
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    residual = float((apply_a(x) - b).norm() / b.norm())
    return n_iter, residual, best if timed else None


def main() -> None:
    torch.set_num_threads(4)
    t_start = time.perf_counter()
    smc8, all_8 = ensemble(TRAIN_L, N_TRAIN + N_TEST)
    tests = {TRAIN_L: (smc8, all_8[N_TRAIN:])}
    for L in VOLUMES:
        if L != TRAIN_L:
            tests[L] = ensemble(L, N_TEST, seed=TEST_SEED)

    EO_WEIGHTS.mkdir(parents=True, exist_ok=True)
    full_models, eo_models, train_seconds = {}, {}, {}
    # a rerun loads the cached weights, so it keeps the training times of the run that
    # trained them
    previous = RESULTS / "even_odd.json"
    trained_before = json.loads(previous.read_text()).get("train_seconds", {}) \
        if previous.exists() else {}
    for m0 in MASSES:
        full_models[m0] = load_full_model(m0)
        path = EO_WEIGHTS / f"m{m0:+.2f}_transport.pt"
        if path.exists():
            model = LearnedPreconditioner(4, CHANNELS, LAYERS)
            model.load_state_dict(torch.load(path))
            if str(m0) in trained_before:
                train_seconds[m0] = trained_before[str(m0)]
        else:
            model, train_seconds[m0] = train_eo(smc8, all_8[:N_TRAIN], m0)
            torch.save(model.state_dict(), path)
            print(f"trained even-odd model m0={m0:+.2f} in {train_seconds[m0]:.0f} s",
                  flush=True)
        eo_models[m0] = model.to(torch.complex64)

    rows = []
    for L, (smc, configs) in tests.items():
        for c, u in enumerate(configs):
            u = u.to(torch.complex128)
            gen = torch.Generator().manual_seed(10_000 * L + c)
            b = torch.randn(L * L, 1, 4, dtype=torch.complex128, generator=gen)
            timed = L == TIMED_L and c < TIMED_CONFIGS
            for m0 in MASSES:
                apply_a = normal_op(smc, u, m0, torch.device("cpu"))
                eo = even_odd(smc, u, m0, L)
                m_full = single_precision_m(full_models[m0], smc.edge_index, u, True)
                m_eo = single_precision_m(eo_models[m0], smc.edge_index, u, True)
                b_o = b[eo.odd]
                problems = {"cg": (apply_a, b, None), "learned": (apply_a, b, m_full),
                            "eo": (eo.normal, b_o, None),
                            "eo_transfer": (eo.normal, b_o, restricted(m_full, eo)),
                            "eo_learned": (eo.normal, b_o, restricted(m_eo, eo))}
                for name, (op, rhs, prec) in problems.items():
                    n_iter, residual, seconds = solve(op, rhs, prec, timed)
                    rows.append({"L": L, "config": c, "m0": m0, "solver": name,
                                 "iterations": n_iter, "residual": residual,
                                 "seconds": seconds})
            last = {r["solver"]: r["iterations"] for r in rows[-len(SOLVERS):]}
            print(f"L={L} cfg={c} m0={MASSES[-1]:+.2f} | " + " ".join(
                f"{k} {v}" for k, v in last.items()), flush=True)

    summary = {}
    for L in tests:
        for m0 in MASSES:
            it = {s: np.array([r["iterations"] for r in rows if r["L"] == L
                               and r["m0"] == m0 and r["solver"] == s]) for s in SOLVERS}
            key = f"L{L}.m{m0:+.2f}"
            for name, (num, den) in {"eo_over_cg": ("cg", "eo"),
                                     "learned_over_cg": ("cg", "learned"),
                                     "eo_learned_over_eo": ("eo", "eo_learned"),
                                     "eo_transfer_over_eo": ("eo", "eo_transfer"),
                                     "eo_learned_over_cg": ("cg", "eo_learned")}.items():
                g = it[num] / it[den]
                summary[f"{key}.{name}"] = [float(g.mean()),
                                            float(g.std(ddof=1) / np.sqrt(len(g)))]
            if L == TIMED_L:
                for s in SOLVERS:
                    secs = [r["seconds"] for r in rows if r["L"] == L and r["m0"] == m0
                            and r["solver"] == s and r["seconds"] is not None]
                    summary[f"{key}.{s}.seconds"] = float(np.mean(secs))
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    claim = summary[f"L32.m{-0.2:+.2f}.eo_learned_over_eo"]
    out = {"beta": BETA, "masses": MASSES, "volumes": list(tests), "rtol": RTOL,
           "rows": rows, "summary": summary, "train_seconds": train_seconds,
           "max_residual": max(r["residual"] for r in rows),
           "claim": {"eo_learned_over_eo": claim,
                     "holds": claim[0] - 2 * claim[1] > 1},
           "commit": commit, "wall_seconds": round(time.perf_counter() - t_start, 1)}
    (RESULTS / "even_odd.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"claim: eo_learned / eo at L=32, m0=-0.2 = {claim[0]:.2f} +- {claim[1]:.2f} "
          f"-> {'holds' if out['claim']['holds'] else 'fails'}")
    print(f"total {out['wall_seconds']} s")


if __name__ == "__main__":
    main()
