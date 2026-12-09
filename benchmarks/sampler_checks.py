"""Can our physics checks fail? Quenched 2D SU(3) on 8 x 8, where the plaquette is known exactly.

Agreement with theory proves something only if a wrong simulation would have disagreed, and
only if the error bars are honest. Three tests:

  beta scan: one chain at each beta in BETAS, the plaquette against its exact value from the
    character expansion (src.measure.exact_plaquette_2d), as a pull (measured - exact) / error;
  replicas: N_REPLICAS independent chains at beta = 6 with different seeds; if the quoted
    errors (jackknife inflated by the autocorrelation time) are honest, the replica means
    scatter about the exact value with chi^2 ~ N_REPLICAS;
  negative controls: samplers broken on purpose, measured by the same tests. With the
    accept/reject step removed the leapfrog error is no longer corrected; at a wrong coupling
    the chain is a perfectly good sample of the wrong theory. Each is also run through the
    area-law consistency test (Creutz chi(2, 2) against -ln <P>), which a wrong coupling
    passes: that test checks the estimators, not the simulation.

Every chain also reports <exp(-dH)>, which is exactly 1 for any reversible, area-preserving
integrator with the right action (Creutz's equality)."""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.hmc import HMC, StandardModelHMC, leapfrog, reunitarize, sample_link_momentum  # noqa: E402
from src.measure import (  # noqa: E402
    exact_plaquette_2d,
    integrated_autocorrelation_time,
    jackknife_columns,
    jackknife_mean,
    wilson_loop_average,
)

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
SHAPE = (8, 8)
N_TRAJ = 3000
WARMUP = 300
SAMPLE_EVERY = 10
BETAS = (1.0, 2.0, 4.0, 6.0, 8.0, 10.0)
REPLICA_BETA = 6.0
N_REPLICAS = 8
WRONG_BETA = 6.3
LOOPS = [(1, 1), (1, 2), (2, 1), (2, 2)]


class NoMetropolisHMC(HMC):
    """The same molecular dynamics with every trajectory accepted, so the integrator's error
    is no longer removed and biases the chain."""

    @torch.no_grad()
    def trajectory(self) -> tuple[bool, float]:
        momenta = {k: sample_link_momentum(v, self.is_su[k]) for k, v in self.links.items()}
        with torch.enable_grad():
            s0 = self.action(self.links, self.scalars).item()
        h0 = self._kinetic(momenta, {}) + s0
        with torch.enable_grad():
            new_links, _, momenta, _, s1 = leapfrog(self.links, self.scalars, momenta, {},
                                                    self.eps, self.n_leapfrog, self._forces)
        self.links = {k: reunitarize(v, self.is_su[k]) for k, v in new_links.items()}
        return True, self._kinetic(momenta, {}) + s1 - h0


def chain(beta: float, seed: int, eps_scale: float = 1.0, metropolis: bool = True,
          loops: bool = False) -> dict:
    """WARMUP trajectories to tune the step size with the accept test on, then N_TRAJ with
    the step size fixed (scaled by eps_scale) and, if not metropolis, the accept test off."""
    torch.manual_seed(seed)
    smc = StandardModelHMC(lattice_shape=SHAPE, groups={"su3": 3}, betas={"su3": beta},
                           eps=0.15, n_leapfrog=10)
    smc.run(n_traj=WARMUP, warmup=WARMUP, log_every=0)
    smc.hmc.eps *= eps_scale
    if not metropolis:
        smc.hmc.__class__ = NoMetropolisHMC
    history = smc.run(n_traj=N_TRAJ, warmup=0, sample_every=SAMPLE_EVERY, log_every=0)
    series = history["plaquette"]["su3"]
    out = {"beta": beta, "seed": seed, "eps": smc.hmc.eps, "metropolis": metropolis,
           "acceptance": history["acceptance_rate"],
           "plaquette": list(jackknife_mean(series)),
           "tau_int": integrated_autocorrelation_time(series)[0],
           "exp_minus_dh": list(jackknife_mean(np.exp(-np.array(history["dH"]))))}
    if loops:
        w = np.array([[wilson_loop_average(u, SHAPE, smc.edge_index, r, t) for r, t in LOOPS]
                      for u in (smc.full_links(s)["su3"] for s in history["samples"])])
        chi22 = jackknife_columns(w, lambda m: -np.log(m[3] * m[0] / (m[1] * m[2])))
        area_law = jackknife_columns(w, lambda m: -np.log(m[0]))
        out["creutz22"] = list(chi22)
        out["minus_log_p"] = list(area_law)
        out["area_law_pull"] = (chi22[0] - area_law[0]) / chi22[1]
    return out


def pull(row: dict, beta: float) -> float:
    m, e = row["plaquette"]
    return (m - exact_plaquette_2d(beta, 3)) / e


def main() -> None:
    torch.set_num_threads(1)
    t_start = time.perf_counter()

    scan = []
    for k, beta in enumerate(BETAS):
        row = chain(beta, seed=600 + k)
        row["exact"] = exact_plaquette_2d(beta, 3)
        row["pull"] = pull(row, beta)
        scan.append(row)
        print(f"beta {beta:5.1f} | <P> {row['plaquette'][0]:.5f}({row['plaquette'][1]:.5f}) "
              f"exact {row['exact']:.5f} pull {row['pull']:+.2f} | tau {row['tau_int']:.1f}")

    replicas = [chain(REPLICA_BETA, seed=700 + k) for k in range(N_REPLICAS)]
    means = np.array([r["plaquette"][0] for r in replicas])
    errs = np.array([r["plaquette"][1] for r in replicas])
    exact = exact_plaquette_2d(REPLICA_BETA, 3)
    replica_summary = {
        "beta": REPLICA_BETA, "means": means.tolist(), "errors": errs.tolist(),
        "pulls": ((means - exact) / errs).tolist(),
        "chi2": float(np.sum(((means - exact) / errs) ** 2)), "dof": N_REPLICAS,
        # the scatter of independent chains against the error each one claims
        "spread_over_error": float(np.std(means, ddof=1) / np.mean(errs))}
    print(f"replicas | chi2 {replica_summary['chi2']:.1f}/{N_REPLICAS} | spread / quoted error "
          f"{replica_summary['spread_over_error']:.2f}")

    controls = {
        "reference": chain(REPLICA_BETA, seed=800, loops=True),
        "no_metropolis": chain(REPLICA_BETA, seed=801, metropolis=False, loops=True),
        "no_metropolis_2eps": chain(REPLICA_BETA, seed=802, eps_scale=2.0, metropolis=False,
                                    loops=True),
        "wrong_beta": chain(WRONG_BETA, seed=803, loops=True),
    }
    for name, row in controls.items():
        row["pull"] = pull(row, REPLICA_BETA)
        print(f"{name:20s} | <P> {row['plaquette'][0]:.5f}({row['plaquette'][1]:.5f}) "
              f"pull vs exact {row['pull']:+.1f} | area-law pull {row['area_law_pull']:+.2f} | "
              f"<exp(-dH)> {row['exp_minus_dh'][0]:.3f}({row['exp_minus_dh'][1]:.3f})")

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    out = {"shape": SHAPE, "n_traj": N_TRAJ, "warmup": WARMUP, "wrong_beta": WRONG_BETA,
           "beta_scan": scan, "replicas": replica_summary, "replica_chains": replicas,
           "controls": controls, "commit": commit,
           "wall_seconds": round(time.perf_counter() - t_start, 1)}
    (RESULTS / "sampler_checks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"total {out['wall_seconds']} s")


if __name__ == "__main__":
    main()
