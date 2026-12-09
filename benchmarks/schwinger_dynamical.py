"""The two-flavour Schwinger model with dynamical quarks, with and without the learned
preconditioner inside HMC (src.schwinger.SchwingerHMC).

Three questions, at beta = 2:

  Is the dynamical sampler exact? On a 6 x 6 lattice the fermion determinant is cheap
    enough to compute densely, so the dynamical plaquette can be predicted from a quenched
    ensemble reweighted by det(D_P^dag D_P) = |det D|. The dynamical chain must agree.

  Does the preconditioner change the simulation? From the same thermalised state and seed,
    a chain with the learned M (trained on quenched 8 x 8 configurations, never on
    dynamical ones) and a chain without it must accept the same trajectories and give the
    same plaquettes to solver tolerance, in fewer CG iterations.

  Does the physics come out? On 16 x 16 ensembles at several bare masses, the pion mass
    against the PCAC quark mass should follow m_pi = A m^(2/3) e^(1/3), with e = 1/sqrt(beta)
    in lattice units. The exponent is exact for the massive two-flavour model at m << e;
    A is 2.008 (Smilga), 2.066 (mass perturbation theory) or 2.163 (Hosotani), and the
    PCAC mass differs from the continuum mass by a renormalisation factor of order one
    at this coupling, so the exponent is the sharp test.

Every chain starts from a thermalised quenched configuration: on unit links the free
Wilson operator with periodic boundaries has an exact zero mode at m0 = 0."""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from benchmarks.learned_preconditioner import (  # noqa: E402
    CHANNELS,
    LAYERS,
    WEIGHTS,
    single_precision_m,
)
from benchmarks.topology_low_modes import topological_charge  # noqa: E402
from src.dirac import WilsonDiracOperator  # noqa: E402
from src.hmc import StandardModelHMC  # noqa: E402
from src.measure import (  # noqa: E402
    cosh_effective_mass,
    integrated_autocorrelation_time,
    jackknife_columns,
    jackknife_mean,
    pcac_mass,
    pion_timeslice_correlator,
)
from src.preconditioner import LearnedPreconditioner  # noqa: E402
from src.schwinger import SchwingerHMC  # noqa: E402

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
ENSEMBLES = RESULTS / "ensembles"
BETA = 2.0
N_LEAPFROG = 10
EPS = 0.1
QUENCHED_WARMUP = 200

SMALL = (6, 6)
SMALL_M0 = -0.1
N_REWEIGHT = 1000
N_SMALL_DYNAMICAL = 2000

SHAPE = (16, 16)
# a scout put the dynamical critical mass near -0.175 at beta = 2 (m_PCAC = 0.09 at
# m0 = -0.1, negative at -0.2), so these keep the quark mass positive
MASSES = (0.0, -0.05, -0.1, -0.13, -0.15)
TRAINED_MASSES = (0.2, 0.0, -0.1, -0.15, -0.2)
WARMUP = 200
N_TRAJ = 400
SAMPLE_EVERY = 10
TWIN_TRAJ = 40
T_MIN, T_MAX = 3, SHAPE[-1] // 2 - 1
COEFFICIENTS = {"smilga": 2.008, "mass_perturbation": 2.066, "hosotani": 2.163}


def thermal_links(shape: tuple[int, int], seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    quenched = StandardModelHMC(lattice_shape=shape, groups={"u1": 1}, betas={"u1": BETA},
                                eps=0.2, n_leapfrog=10)
    quenched.run(n_traj=QUENCHED_WARMUP, warmup=QUENCHED_WARMUP, log_every=0)
    return quenched.hmc.links["u1"].to(torch.complex128)


def preconditioner(m0: float):
    """The transport model trained at the nearest mass; any of them keeps the chain exact."""
    nearest = min(TRAINED_MASSES, key=lambda m: abs(m - m0))
    model = LearnedPreconditioner(n_hops=4, channels=CHANNELS, n_layers=LAYERS)
    model.load_state_dict(torch.load(WEIGHTS / f"m{nearest:+.2f}_transport.pt"))
    model = model.to(torch.complex64)

    def build(u: torch.Tensor):
        return single_precision_m(model, edge_index, u, True)

    edge_index = StandardModelHMC(lattice_shape=SHAPE, groups={"u1": 1}).edge_index
    return build, nearest


def dense_log_det(smc: SchwingerHMC, u: torch.Tensor) -> float:
    """ln |det D| over all four spin components, which is ln det(D_P^dag D_P): the two
    taste blocks of D have equal real determinants (tests/test_schwinger.py)."""
    n = smc.pf.numel()
    eye = torch.eye(n, dtype=torch.complex128).reshape(n, *smc.pf.shape)
    cols = torch.stack([smc.dirac(e, smc._no_higgs, smc.edge_index, smc.edge_dirs, u,
                                  smc.is_fwd).reshape(-1) for e in eye], 1)
    return float(torch.linalg.slogdet(cols)[1])


def reweighting_check() -> dict:
    path = ENSEMBLES / f"schwinger_reweighting_L{SMALL[0]}_b{BETA}_m{SMALL_M0:+.2f}.json"
    if path.exists():
        return json.loads(path.read_text())
    torch.manual_seed(1000)
    quenched = StandardModelHMC(lattice_shape=SMALL, groups={"u1": 1}, betas={"u1": BETA},
                                eps=0.2, n_leapfrog=10)
    history = quenched.run(n_traj=QUENCHED_WARMUP + 4 * N_REWEIGHT, warmup=QUENCHED_WARMUP,
                           sample_every=4, log_every=0)
    probe = SchwingerHMC(SMALL, BETA, SMALL_M0)
    plaq, log_w = [], []
    for sample in history["samples"][:N_REWEIGHT]:
        u = quenched.full_links(sample)["u1"].to(torch.complex128)
        plaq.append(float(np.mean(_plaquettes(probe, u).real)))
        log_w.append(dense_log_det(probe, u))
    log_w = np.array(log_w)
    w = np.exp(log_w - log_w.max())
    rows = np.stack([np.array(plaq) * w, w], axis=1)
    reweighted = jackknife_columns(rows, lambda m: m[0] / m[1])
    n_eff = float(w.sum() ** 2 / (w ** 2).sum())

    torch.manual_seed(1001)
    dynamical = SchwingerHMC(SMALL, BETA, SMALL_M0, eps=EPS, n_leapfrog=N_LEAPFROG)
    dynamical.hmc.links["u1"] = thermal_links(SMALL, 1002)
    dyn = dynamical.run(n_traj=QUENCHED_WARMUP + N_SMALL_DYNAMICAL, warmup=QUENCHED_WARMUP,
                        log_every=0)
    measured = jackknife_mean(dyn["plaquette"]["u1"])
    quenched_plaq = jackknife_mean(np.array(plaq))
    out = {"shape": SMALL, "m0": SMALL_M0, "n_quenched": len(plaq), "n_eff": n_eff,
           "quenched": list(quenched_plaq), "reweighted": list(reweighted),
           "dynamical": list(measured), "acceptance": dyn["acceptance_rate"],
           "pull": (measured[0] - reweighted[0]) / float(np.hypot(measured[1], reweighted[1])),
           "fermion_effect_sigma": (measured[0] - quenched_plaq[0]) / float(
               np.hypot(measured[1], quenched_plaq[1]))}
    print(f"6x6 m0={SMALL_M0}: quenched {quenched_plaq[0]:.4f}({quenched_plaq[1]:.4f}) | "
          f"reweighted {reweighted[0]:.4f}({reweighted[1]:.4f}), n_eff {n_eff:.0f} | dynamical "
          f"{measured[0]:.4f}({measured[1]:.4f}) | pull {out['pull']:+.2f}", flush=True)
    ENSEMBLES.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out) + "\n")
    return out


def _plaquettes(smc: SchwingerHMC, u: torch.Tensor) -> np.ndarray:
    u_p = u[smc.plaq_idx][..., 0, 0]
    loop = u_p[:, 0]
    for i in range(1, u_p.shape[1]):
        loop = u_p[:, i] * loop
    return loop.numpy()


def ensemble(m0: float, index: int) -> dict:
    path = ENSEMBLES / f"schwinger_L{SHAPE[0]}_b{BETA}_m{m0:+.2f}.pt"
    if path.exists():
        return torch.load(path)
    build, nearest = preconditioner(m0)
    smc = SchwingerHMC(SHAPE, BETA, m0, eps=EPS, n_leapfrog=N_LEAPFROG, preconditioner=build)
    smc.hmc.links["u1"] = thermal_links(SHAPE, 1100 + index)
    torch.manual_seed(1200 + index)
    history = smc.run(n_traj=WARMUP + N_TRAJ, warmup=WARMUP, sample_every=SAMPLE_EVERY,
                      log_every=0)
    out = {"m0": m0, "model_m0": nearest, "eps": smc.hmc.eps,
           "acceptance": history["acceptance_rate"],
           "plaquette": history["plaquette"]["u1"],
           "configs": [smc.full_links(s)["u1"] for s in history["samples"]],
           "iterations": smc.iterations[WARMUP:], "seconds": smc.seconds[WARMUP:],
           "final_links": smc.hmc.links["u1"].clone()}
    out["twin"] = twin_chains(m0, out["final_links"], smc.hmc.eps, build, 1300 + index)
    ENSEMBLES.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return out


def twin_chains(m0: float, links: torch.Tensor, eps: float, build, seed: int) -> dict:
    """The same state and seed with and without M."""
    runs = {}
    for name, prec in (("plain", None), ("learned", build)):
        smc = SchwingerHMC(SHAPE, BETA, m0, eps=eps, n_leapfrog=N_LEAPFROG, preconditioner=prec)
        smc.hmc.links["u1"] = links.clone()
        torch.manual_seed(seed)
        h = smc.run(n_traj=TWIN_TRAJ, warmup=0, log_every=0)
        runs[name] = {"plaquette": h["plaquette"]["u1"], "accept": h["accept"], "dH": h["dH"],
                      "iterations": smc.iterations, "seconds": smc.seconds}
    p, q = (np.array(runs[k]["plaquette"]) for k in ("plain", "learned"))
    runs["max_plaquette_diff"] = float(np.abs(p - q).max())
    runs["max_dh_diff"] = float(np.abs(np.array(runs["plain"]["dH"])
                                       - np.array(runs["learned"]["dH"])).max())
    runs["same_accepts"] = runs["plain"]["accept"] == runs["learned"]["accept"]
    runs["iteration_gain"] = float(np.sum(runs["plain"]["iterations"])
                                   / np.sum(runs["learned"]["iterations"]))
    runs["time_gain"] = float(np.sum(runs["plain"]["seconds"])
                              / np.sum(runs["learned"]["seconds"]))
    print(f"m0={m0:+.2f} twin: plaquettes agree to {runs['max_plaquette_diff']:.1e}, dH to "
          f"{runs['max_dh_diff']:.1e}, same accepts {runs['same_accepts']} | CG iterations "
          f"/{runs['iteration_gain']:.1f}, time /{runs['time_gain']:.2f}", flush=True)
    return runs


def measure(ens: dict) -> dict:
    smc = SchwingerHMC(SHAPE, BETA, ens["m0"])
    dirac = WilsonDiracOperator(y=0.0, bare_mass=ens["m0"]).to(torch.complex128)
    pp, ap, charge = [], [], []
    for u in ens["configs"]:
        c_pp, c_ap, _ = pion_timeslice_correlator(dirac, u, smc.edge_index, smc.edge_dirs,
                                                  smc.is_fwd, SHAPE)
        pp.append(c_pp)
        ap.append(c_ap)
        charge.append(topological_charge(smc.plaq_idx, u))
    n_t = SHAPE[-1]
    both = np.concatenate([np.array(pp), np.array(ap)], axis=1)

    def m_pi(c: np.ndarray) -> float:
        return float(np.nanmean(cosh_effective_mass(c[:n_t])[T_MIN - 1:T_MAX]))

    def m_q(c: np.ndarray) -> float:
        return float(np.mean(pcac_mass(c[:n_t], c[n_t:])[T_MIN - 1:T_MAX]))

    return {"m0": ens["m0"], "n_configs": len(ens["configs"]),
            "acceptance": ens["acceptance"], "eps": ens["eps"],
            "plaquette": list(jackknife_mean(ens["plaquette"])),
            "tau_plaquette": integrated_autocorrelation_time(ens["plaquette"])[0],
            "charge": charge, "tau_charge": integrated_autocorrelation_time(charge)[0],
            "m_pi": list(jackknife_columns(both, m_pi)),
            "m_pcac": list(jackknife_columns(both, m_q)),
            "m_eff": [list(jackknife_columns(both, lambda c, t=t: cosh_effective_mass(
                c[:n_t])[t - 1])) for t in range(1, n_t - 1)],
            "cg_per_trajectory": float(np.mean(ens["iterations"])),
            "seconds_per_trajectory": float(np.mean(ens["seconds"])),
            "model_m0": ens["model_m0"],
            "twin": ens["twin"]}


def power_law(rows: list[dict]) -> dict:
    """ln m_pi = ln(A e^(1/3)) + p ln m_PCAC over the masses with m_PCAC > 0, weighted by
    the errors of ln m_pi (the PCAC mass is far more precise)."""
    good = [r for r in rows if r["m_pcac"][0] > 0]
    x = np.log([r["m_pcac"][0] for r in good])
    y = np.log([r["m_pi"][0] for r in good])
    sy = np.array([r["m_pi"][1] / r["m_pi"][0] for r in good])
    w = 1 / sy ** 2
    a = np.vstack([x, np.ones_like(x)]).T
    cov = np.linalg.inv(a.T @ (a * w[:, None]))
    p, c = cov @ (a.T @ (w * y))
    chi2 = float(np.sum(w * (y - a @ np.array([p, c])) ** 2))
    e = 1 / np.sqrt(BETA)
    # A at the fixed exponent 2/3, from each mass
    a_fixed = [r["m_pi"][0] / (r["m_pcac"][0] ** (2 / 3) * e ** (1 / 3)) for r in good]
    return {"n": len(good), "exponent": [float(p), float(np.sqrt(cov[0, 0]))],
            "chi2": chi2, "dof": len(good) - 2,
            "coefficient_at_two_thirds": [float(np.mean(a_fixed)), float(np.std(a_fixed))],
            "theory_coefficients": COEFFICIENTS}


def main() -> None:
    torch.set_num_threads(4)
    t_start = time.perf_counter()
    check = reweighting_check()
    rows = []
    for k, m0 in enumerate(MASSES):
        rows.append(measure(ensemble(m0, k)))
        r = rows[-1]
        print(f"m0={m0:+.2f} | acc {r['acceptance']:.2f} | <P> {r['plaquette'][0]:.4f} | "
              f"m_pi {r['m_pi'][0]:.4f}({r['m_pi'][1]:.4f}) m_PCAC {r['m_pcac'][0]:.4f}"
              f"({r['m_pcac'][1]:.4f}) | tau_Q {r['tau_charge']:.1f}", flush=True)
    law = power_law(rows)
    print(f"m_pi ~ m_PCAC^p: p = {law['exponent'][0]:.3f}({law['exponent'][1]:.3f}), "
          f"chi2 {law['chi2']:.1f}/{law['dof']} | A at p = 2/3: "
          f"{law['coefficient_at_two_thirds'][0]:.3f}", flush=True)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    out = {"beta": BETA, "shape": SHAPE, "n_leapfrog": N_LEAPFROG, "warmup": WARMUP,
           "n_traj": N_TRAJ, "sample_every": SAMPLE_EVERY, "plateau": [T_MIN, T_MAX],
           "reweighting": check, "ensembles": rows, "power_law": law, "commit": commit,
           "wall_seconds": round(time.perf_counter() - t_start, 1)}
    (RESULTS / "schwinger_dynamical.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"total {out['wall_seconds']} s")


if __name__ == "__main__":
    main()
