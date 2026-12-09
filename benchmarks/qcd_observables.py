"""Quenched 2D SU(3) at beta = 6 on a 16 x 16 lattice: the string tension and the pion.

String tension. In two dimensions the plaquettes of the Wilson action are independent, so
a Wilson loop factorises into plaquettes, W(R, T) = w^(R T) with w = <P>, and the string
tension is exactly sigma = -ln <P> (up to exponentially small finite-volume terms). The
check measures it two ways: the Creutz ratio chi(2, 2), in which perimeter and corner
terms cancel, and a straight-line fit of -ln W(R, T) against the area R T over the loops of
area at most 4, whose slope is sigma and whose intercept the area law puts at zero. Larger
loops fall below the noise: W(3, 3) ~ <P>^9 ~ 5e-4.

Pion. The zero-momentum gamma5 correlator from 12 point-source solves per configuration
(src.measure.pion_timeslice_correlator), its mass from the plateau of the cosh effective
mass, at bare masses m0 in MASSES on the same configurations. With Wilson fermions the
quark mass is m0 - m_c, so a straight line m_pi^2 = B (m0 - m_c) gives the critical mass
m_c where the pion becomes massless (the GMOR form; in 2D it is not a Goldstone relation).

This replaces the July version (8 x 8, 20 configurations, a pion from Manhattan-distance
shells of a single summed source, quark mass taken as m0)."""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.dirac import WilsonDiracOperator  # noqa: E402
from src.hmc import StandardModelHMC  # noqa: E402
from src.measure import (  # noqa: E402
    cosh_effective_mass,
    jackknife_columns,
    pion_timeslice_correlator,
    wilson_loop_average,
)

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
ENSEMBLES = RESULTS / "ensembles"
SHAPE = (16, 16)
BETA = 6.0
N_CONFIGS = 40
SAMPLE_EVERY = 10
WARMUP = 200
LOOPS = [(r, t) for r in (1, 2, 3) for t in (1, 2, 3)]
FIT_LOOPS = [(r, t) for r, t in LOOPS if r * t <= 4]
MASSES = (0.3, 0.2, 0.1, 0.0, -0.05, -0.1)
# plateau of the cosh effective mass, t = 3 .. T/2 - 1
T_MIN, T_MAX = 3, SHAPE[-1] // 2 - 1


def ensemble() -> tuple[StandardModelHMC, list[torch.Tensor], float]:
    smc = StandardModelHMC(lattice_shape=SHAPE, groups={"su3": 3}, betas={"su3": BETA},
                           eps=0.15, n_leapfrog=10)
    path = ENSEMBLES / f"su3_d2_L{SHAPE[0]}_b{BETA}_n{N_CONFIGS}.pt"
    if path.exists():
        saved = torch.load(path)
        return smc, saved["configs"], saved["acceptance"]
    torch.manual_seed(500)
    history = smc.run(n_traj=WARMUP + SAMPLE_EVERY * N_CONFIGS, warmup=WARMUP,
                      sample_every=SAMPLE_EVERY, log_every=0)
    configs = [smc.full_links(s)["su3"] for s in history["samples"]][:N_CONFIGS]
    ENSEMBLES.mkdir(parents=True, exist_ok=True)
    torch.save({"configs": configs, "acceptance": history["acceptance_rate"]}, path)
    return smc, configs, history["acceptance_rate"]


def loop_index(r: int, t: int) -> int:
    return LOOPS.index((r, t))


def creutz(w: np.ndarray, r: int, t: int) -> float:
    return -np.log(w[loop_index(r, t)] * w[loop_index(r - 1, t - 1)]
                   / (w[loop_index(r, t - 1)] * w[loop_index(r - 1, t)]))


def area_fit(w: np.ndarray) -> tuple[float, float]:
    """(slope, intercept) of -ln W(R, T) = sigma R T + c over FIT_LOOPS."""
    area = [r * t for r, t in FIT_LOOPS]
    log_w = [-np.log(w[loop_index(r, t)]) for r, t in FIT_LOOPS]
    slope, intercept = np.polyfit(area, log_w, 1)
    return float(slope), float(intercept)


def pion_mass(c: np.ndarray) -> float:
    return float(np.nanmean(cosh_effective_mass(c)[T_MIN - 1:T_MAX]))


def gmor_fit(flat: np.ndarray) -> tuple[float, float]:
    """(m_c, B) of m_pi^2 = B (m0 - m_c) from the concatenated mean correlators."""
    t = SHAPE[-1]
    m2 = [pion_mass(flat[k * t:(k + 1) * t]) ** 2 for k in range(len(MASSES))]
    slope, intercept = np.polyfit(MASSES, m2, 1)
    return float(-intercept / slope), float(slope)


def main() -> None:
    torch.set_num_threads(4)
    t_start = time.perf_counter()
    smc, configs, acceptance = ensemble()
    configs = [u.to(torch.complex128) for u in configs]
    print(f"{len(configs)} configurations, acceptance {acceptance:.2f}")

    w = np.array([[wilson_loop_average(u, SHAPE, smc.edge_index, r, t) for r, t in LOOPS]
                  for u in configs])
    plaq = jackknife_columns(w, lambda m: m[loop_index(1, 1)])
    area_law = jackknife_columns(w, lambda m: -np.log(m[loop_index(1, 1)]))
    chi22 = jackknife_columns(w, lambda m: creutz(m, 2, 2))
    slope = jackknife_columns(w, lambda m: area_fit(m)[0])
    intercept = jackknife_columns(w, lambda m: area_fit(m)[1])
    loops = {f"{r}x{t}": jackknife_columns(w, lambda m, k=loop_index(r, t): -np.log(m[k]))
             for r, t in FIT_LOOPS}
    print(f"<P> = {plaq[0]:.4f}({plaq[1]:.4f}) | -ln<P> = {area_law[0]:.4f} | "
          f"chi(2,2) = {chi22[0]:.4f}({chi22[1]:.4f}) | area fit {slope[0]:.4f}({slope[1]:.4f})"
          f" + {intercept[0]:.4f}({intercept[1]:.4f})")

    cache = ENSEMBLES / f"su3_d2_L{SHAPE[0]}_b{BETA}_n{N_CONFIGS}_pion.npz"
    if cache.exists() and tuple(np.load(cache)["masses"]) == MASSES:
        saved = np.load(cache)
        corr, worst = saved["corr"], dict(zip(MASSES, saved["worst"].tolist()))
    else:
        corr = np.zeros((len(configs), len(MASSES), SHAPE[-1]))
        worst = {}
        for k, m0 in enumerate(MASSES):
            dirac = WilsonDiracOperator(y=0.0, bare_mass=m0).to(torch.complex128)
            worst[m0] = 0
            for c, u in enumerate(configs):
                corr[c, k], n_iter = pion_timeslice_correlator(
                    dirac, u, smc.edge_index, smc.edge_dirs, smc.is_fwd, SHAPE)
                worst[m0] = max(worst[m0], n_iter)
            print(f"m0 = {m0:+.2f} | correlators done, CG at most {worst[m0]} iterations")
        np.savez(cache, corr=corr, masses=np.array(MASSES),
                 worst=np.array([worst[m] for m in MASSES]))
    pion = {}
    for k, m0 in enumerate(MASSES):
        m, e = jackknife_columns(corr[:, k], pion_mass)
        m_eff = [jackknife_columns(corr[:, k], lambda cc, t=t: cosh_effective_mass(cc)[t - 1])
                 for t in range(1, SHAPE[-1] - 1)]
        pion[f"{m0:+.2f}"] = {"m_pi": m, "err": e, "m_eff": m_eff, "max_cg": worst[m0],
                              "correlator": corr[:, k].mean(axis=0).tolist()}
        print(f"m0 = {m0:+.2f} | m_pi = {m:.4f}({e:.4f})")
    flat = corr.reshape(len(configs), -1)
    m_c = jackknife_columns(flat, lambda f: gmor_fit(f)[0])
    b = jackknife_columns(flat, lambda f: gmor_fit(f)[1])
    print(f"m_pi^2 = B (m0 - m_c): m_c = {m_c[0]:.4f}({m_c[1]:.4f}), B = {b[0]:.3f}({b[1]:.3f})")

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    out = {"shape": SHAPE, "beta": BETA, "n_configs": len(configs), "acceptance": acceptance,
           "sample_every": SAMPLE_EVERY, "warmup": WARMUP,
           "plaquette": plaq, "sigma_area_law": area_law, "sigma_creutz22": chi22,
           "sigma_area_fit": slope, "area_fit_intercept": intercept, "minus_log_w": loops,
           "masses": MASSES, "plateau": [T_MIN, T_MAX], "pion": pion,
           "gmor_m_c": m_c, "gmor_slope": b, "commit": commit,
           "wall_seconds": round(time.perf_counter() - t_start, 1)}
    (RESULTS / "qcd_observables.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"total {out['wall_seconds']} s")


if __name__ == "__main__":
    main()
