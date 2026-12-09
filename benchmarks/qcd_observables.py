"""Quenched 2D SU(3) at beta = 6 on a 16 x 16 lattice: the string tension and the pion.

String tension. In two dimensions the plaquettes of the Wilson action are independent, so
a Wilson loop factorises into plaquettes, W(R, T) = w^(R T) with w = <P>, and the string
tension is exactly sigma = -ln <P> (up to exponentially small finite-volume terms). The
check measures it two ways: the Creutz ratio chi(2, 2), in which perimeter and corner
terms cancel, and a straight-line fit of -ln W(R, T) against the area R T over the loops of
area at most 4, whose slope is sigma and whose intercept the area law puts at zero. Larger
loops fall below the noise: W(3, 3) ~ <P>^9 ~ 5e-4.

The plaquette itself is compared with its exact infinite-volume value from the character
expansion (src.measure.exact_plaquette_2d), a test that, unlike the area law, would catch a
sampler at the wrong coupling.

Pion and quark mass. From 12 point-source solves per configuration
(src.measure.pion_timeslice_correlator): the zero-momentum gamma5 correlator, whose cosh
effective mass plateaus at m_pi, and the axial-pseudoscalar correlator, whose ratio to it
is the PCAC quark mass, at bare masses m0 in MASSES on the same configurations. With Wilson
fermions the quark mass vanishes at a critical m_c < 0, found twice: where m_PCAC(m0)
crosses zero and where m_pi^2(m0) does. The masses share configurations, so the fits are
correlated chi^2 fits; but neighbouring masses are so strongly correlated that the
covariance of all eight, estimated from 40 configurations, is too ill-conditioned to invert
(its eigenvalues reach 1e-7 of the largest). The fits therefore use only the n lightest
masses, n in WINDOWS, with polynomials of every degree that leaves a degree of freedom,
and keep those with p >= P_MIN. The quoted m_c is their mean, with the largest jackknife
error as the statistical error and their spread, together with the change over plateau
starts, as the systematic. A straight line through all masses, the July analysis, is kept
for comparison, with the jackknife significance of the curvature it ignores.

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
from scipy.stats import chi2 as chi2_dist  # noqa: E402

from src.dirac import WilsonDiracOperator  # noqa: E402
from src.hmc import StandardModelHMC  # noqa: E402
from src.measure import (  # noqa: E402
    correlated_fit,
    cosh_effective_mass,
    exact_plaquette_2d,
    jackknife_columns,
    jackknife_covariance,
    pcac_mass,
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
MASSES = (0.3, 0.2, 0.1, 0.0, -0.05, -0.1, -0.15, -0.2)
# plateau of the effective masses, t = T_MIN .. T/2 - 1; the other starts for the systematic
T_MIN, T_MAX = 3, SHAPE[-1] // 2 - 1
PLATEAU_STARTS = (2, 3, 4)
WINDOWS = (3, 4, 5)
DEGREES = (1, 2, 3)
P_MIN = 0.05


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


def pion_mass(c: np.ndarray, t_min: int = T_MIN) -> float:
    return float(np.nanmean(cosh_effective_mass(c)[t_min - 1:T_MAX]))


def quark_mass(c_pp: np.ndarray, c_ap: np.ndarray, t_min: int = T_MIN) -> float:
    return float(np.mean(pcac_mass(c_pp, c_ap)[t_min - 1:T_MAX]))


def masses_vector(flat: np.ndarray, t_min: int = T_MIN) -> np.ndarray:
    """[m_pi^2 at every m0, m_PCAC at every m0] from the mean correlators, laid out as
    [C_PP for every m0, C_AP for every m0]."""
    t, k = SHAPE[-1], len(MASSES)
    pp = [flat[i * t:(i + 1) * t] for i in range(k)]
    ap = [flat[(k + i) * t:(k + i + 1) * t] for i in range(k)]
    return np.array([pion_mass(c, t_min) ** 2 for c in pp]
                    + [quark_mass(c, a, t_min) for c, a in zip(pp, ap)])


def zero_crossing(coef: np.ndarray) -> float:
    """The real root of a fitted polynomial in m0 closest to the lightest mass measured."""
    roots = np.roots(coef)
    roots = roots[np.abs(roots.imag) < 1e-9].real
    return float(roots[np.argmin(np.abs(roots - min(MASSES)))]) if len(roots) else np.nan


def fit_specs() -> list[tuple[str, np.ndarray, int]]:
    """(name, indices into masses_vector, degree) of every fit: m_PCAC and m_pi^2 over the
    n lightest masses for n in WINDOWS, at every degree that leaves a degree of freedom."""
    k = len(MASSES)
    lightest = np.argsort(MASSES)
    specs = []
    for name, offset in (("pcac", k), ("pion", 0)):
        for n in WINDOWS:
            for degree in DEGREES:
                if n - degree - 1 >= 1:
                    specs.append((f"{name}.n{n}.d{degree}", offset + lightest[:n], degree))
    return specs


def critical_mass(flat: np.ndarray, cov: np.ndarray, idx: np.ndarray, degree: int,
                  t_min: int) -> float:
    """m_c of one fit, with the covariance held fixed while the jackknife refits each
    subsample."""
    x = np.array(MASSES)[idx % len(MASSES)]
    coef = correlated_fit(x, masses_vector(flat, t_min)[idx], cov[np.ix_(idx, idx)], degree)[0]
    return zero_crossing(coef)


def straight_line(flat: np.ndarray) -> np.ndarray:
    """(m_c, curvature): the July analysis, an unweighted straight line m_pi^2 = B (m0 - m_c)
    through every mass, and the quadratic coefficient a parabola through the same points
    finds."""
    m2 = masses_vector(flat)[:len(MASSES)]
    slope, intercept = np.polyfit(MASSES, m2, 1)
    return np.array([-intercept / slope, np.polyfit(MASSES, m2, 2)[0]])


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
    exact = exact_plaquette_2d(BETA, 3)
    print(f"exact <P> = {exact:.5f}, pull {(plaq[0] - exact) / plaq[1]:+.2f}")
    print(f"<P> = {plaq[0]:.4f}({plaq[1]:.4f}) | -ln<P> = {area_law[0]:.4f} | "
          f"chi(2,2) = {chi22[0]:.4f}({chi22[1]:.4f}) | area fit {slope[0]:.4f}({slope[1]:.4f})"
          f" + {intercept[0]:.4f}({intercept[1]:.4f})")

    cache = ENSEMBLES / f"su3_d2_L{SHAPE[0]}_b{BETA}_n{N_CONFIGS}_pion_axial.npz"
    if cache.exists() and tuple(np.load(cache)["masses"]) == MASSES:
        saved = np.load(cache)
        corr, axial = saved["corr"], saved["axial"]
        worst = dict(zip(MASSES, saved["worst"].tolist()))
    else:
        corr = np.zeros((len(configs), len(MASSES), SHAPE[-1]))
        axial = np.zeros_like(corr)
        worst = {}
        for k, m0 in enumerate(MASSES):
            dirac = WilsonDiracOperator(y=0.0, bare_mass=m0).to(torch.complex128)
            worst[m0] = 0
            for c, u in enumerate(configs):
                corr[c, k], axial[c, k], n_iter = pion_timeslice_correlator(
                    dirac, u, smc.edge_index, smc.edge_dirs, smc.is_fwd, SHAPE)
                worst[m0] = max(worst[m0], n_iter)
            print(f"m0 = {m0:+.2f} | correlators done, CG at most {worst[m0]} iterations")
        np.savez(cache, corr=corr, axial=axial, masses=np.array(MASSES),
                 worst=np.array([worst[m] for m in MASSES]))
    pion = {}
    n_t = SHAPE[-1]
    for k, m0 in enumerate(MASSES):
        both = np.concatenate([corr[:, k], axial[:, k]], axis=1)
        m, e = jackknife_columns(corr[:, k], pion_mass)
        q, qe = jackknife_columns(both, lambda cc: quark_mass(cc[:n_t], cc[n_t:]))
        m_eff = [jackknife_columns(corr[:, k], lambda cc, t=t: cosh_effective_mass(cc)[t - 1])
                 for t in range(1, n_t - 1)]
        m_pcac = [jackknife_columns(both, lambda cc, t=t: pcac_mass(cc[:n_t], cc[n_t:])[t - 1])
                  for t in range(1, n_t - 1)]
        pion[f"{m0:+.2f}"] = {"m_pi": m, "err": e, "m_pcac": q, "m_pcac_err": qe,
                              "m_eff": m_eff, "m_pcac_t": m_pcac, "max_cg": worst[m0],
                              "correlator": corr[:, k].mean(axis=0).tolist()}
        print(f"m0 = {m0:+.2f} | m_pi = {m:.4f}({e:.4f}) | m_PCAC = {q:.4f}({qe:.4f})")

    # [C_PP at every mass, C_AP at every mass], per configuration
    flat = np.concatenate([corr.reshape(len(configs), -1), axial.reshape(len(configs), -1)],
                          axis=1)
    fits = {}
    for t_min in PLATEAU_STARTS:
        v, cov = jackknife_covariance(flat, lambda f, t_min=t_min: masses_vector(f, t_min))
        for name, idx, degree in fit_specs():
            x = np.array(MASSES)[idx % len(MASSES)]
            coef, chi2, dof = correlated_fit(x, v[idx], cov[np.ix_(idx, idx)], degree)
            m_c = jackknife_columns(flat, lambda f, cov=cov, idx=idx, degree=degree,
                                    t_min=t_min: critical_mass(f, cov, idx, degree, t_min))
            fits[f"t{t_min}.{name}"] = {
                "coef": coef.tolist(), "masses": x.tolist(), "chi2": chi2, "dof": dof,
                "p": float(chi2_dist.sf(chi2, dof)), "m_c": m_c}
            print(f"t{t_min}.{name:14s} chi2/dof = {chi2:8.1f}/{dof} "
                  f"p = {fits[f't{t_min}.{name}']['p']:.3f} | m_c = {m_c[0]:+.4f}({m_c[1]:.4f})")

    def summary(prefix: str) -> dict:
        names = [k.split(".", 1)[1] for k, f in fits.items()
                 if k.startswith(f"t{T_MIN}.{prefix}") and f["p"] >= P_MIN]
        values = [fits[f"t{T_MIN}.{n}"]["m_c"][0] for n in names]
        if not values:
            return {"fits": [], "value": None, "stat": None, "sys": None}
        center = float(np.mean(values))
        spread = [fits[f"t{s}.{n}"]["m_c"][0] - center for n in names for s in PLATEAU_STARTS]
        return {"fits": names, "value": center,
                "stat": max(fits[f"t{T_MIN}.{n}"]["m_c"][1] for n in names),
                "sys": float(np.max(np.abs(spread)))}

    critical = {"pcac": summary("pcac"), "pion": summary("pion"), "all": summary("")}
    for name, s in critical.items():
        print(f"m_c ({name}) = {s['value']} stat {s['stat']} sys {s['sys']} from {s['fits']}")
    line_mc = jackknife_columns(flat, lambda f: straight_line(f)[0])
    curvature = jackknife_columns(flat, lambda f: straight_line(f)[1])
    print(f"July straight line: m_c = {line_mc[0]:+.4f}({line_mc[1]:.4f}), curvature "
          f"{curvature[0]:.3f}({curvature[1]:.3f})")

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    out = {"shape": SHAPE, "beta": BETA, "n_configs": len(configs), "acceptance": acceptance,
           "sample_every": SAMPLE_EVERY, "warmup": WARMUP,
           "plaquette": plaq, "sigma_area_law": area_law, "sigma_creutz22": chi22,
           "sigma_area_fit": slope, "area_fit_intercept": intercept, "minus_log_w": loops,
           "plaquette_exact": exact, "masses": MASSES, "plateau": [T_MIN, T_MAX],
           "plateau_starts": PLATEAU_STARTS, "p_min": P_MIN, "pion": pion, "fits": fits,
           "critical_mass": critical, "straight_line_m_c": line_mc,
           "curvature": curvature, "commit": commit,
           "wall_seconds": round(time.perf_counter() - t_start, 1)}
    (RESULTS / "qcd_observables.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"total {out['wall_seconds']} s")


if __name__ == "__main__":
    main()
