"""Exam pipeline entry point (modelled on the TFIM project's, renamed so that a process
match on that project's run_all.py cannot reach it).
  --compute  rerun the measurements into results/ (cg_cost: ~45 s on CPU)
  --figures  rebuild results/numbers.json and every exam figure from results/ only
With no flag, --figures."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402

from src.plotting import (  # noqa: E402
    plot_cg_cost,
    plot_learned_preconditioner,
    plot_qcd_observables,
    plot_schwinger,
)

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
PLOTS = ROOT / "plots"

# Electroweak numbers measured in July and recorded in
# plans/2026-07-31-lattice-sm-roadmap.md, not rerun into results/ (the exam work does not
# use the electroweak sector); the summary prints them under keys that say so.
QUOTED = {
    "ew_rho": {"value": 1.0026, "err": 0.0026},                # electroweak_masses.py
    "ew_mw_over_mz": 0.9141,
    "ew_cos_theta_w": 0.9129,
}


def cg_numbers() -> dict:
    data = np.load(RESULTS / "cg_cost.npz")
    out = {}
    for L in np.unique(data["L"]):
        for m0 in np.unique(data["m0"]):
            sel = (data["L"] == L) & (data["m0"] == m0)
            tag = f"L{int(L)}.m{m0:+.2f}"
            out[f"{tag}.iters_median"] = float(np.median(data["iterations"][sel]))
            out[f"{tag}.iters_min"] = float(data["iterations"][sel].min())
            out[f"{tag}.iters_max"] = float(data["iterations"][sel].max())
            if not np.isnan(data["condition"][sel]).all():
                out[f"{tag}.cond_max"] = float(data["condition"][sel].max())
    heavy, light = out["L32.m+0.50.iters_median"], out["L32.m-0.20.iters_median"]
    out["L32.growth"] = light / heavy
    return out


def mean_err(values: np.ndarray) -> dict:
    # spread over independent test configurations; the iteration counts are deterministic
    return {"value": float(values.mean()), "err": float(values.std(ddof=1) / np.sqrt(len(values)))}


def preconditioner_numbers() -> dict:
    data = np.load(RESULTS / "learned_preconditioner.npz")
    side = json.loads((RESULTS / "learned_preconditioner.json").read_text())
    out = {}
    for L in np.unique(data["L"]):
        for m0 in np.unique(data["m0"]):
            tag = f"L{int(L)}.m{m0:+.2f}"
            for rotated, rot_tag in ((0, ""), (1, ".rot")):
                sel = (data["L"] == L) & (data["m0"] == m0) & (data["rotated"] == rotated)
                iters = {s: data["iterations"][sel & (data["solver"] == k)]
                         for k, s in enumerate(side["solvers"])}
                for solver, n in iters.items():
                    out[f"{tag}{rot_tag}.{solver}.iters_median"] = float(np.median(n))
                for solver in side["solvers"][1:]:
                    out[f"{tag}{rot_tag}.{solver}.gain"] = mean_err(iters["cg"] / iters[solver])
    for k, solver in enumerate(side["solvers"][1:], start=1):
        for key in ("x_rel_err", "residual", "spf_rel_err"):
            out[f"{solver}.max_{key}"] = float(data[key][data["solver"] == k].max())
    for variant, value in side["equivariance_violation"].items():
        out[f"equivariance_violation.{variant}"] = value
    out["train_seconds"] = float(np.mean([t["seconds"] for t in side["training"].values()]))
    out["n_params"] = side["n_params"]
    for m0 in np.unique(data["cpu_m0"]):
        sel = data["cpu_m0"] == m0
        out[f"cpu.L32.m{m0:+.2f}.time_gain"] = mean_err(
            data["cpu_cg_seconds"][sel] / data["cpu_pcg_seconds"][sel])
        out[f"cpu.L32.m{m0:+.2f}.iter_gain"] = mean_err(
            data["cpu_cg_iters"][sel] / data["cpu_pcg_iters"][sel])
        out[f"cpu.L32.m{m0:+.2f}.slowdown"] = mean_err(
            data["cpu_pcg_seconds"][sel] / data["cpu_cg_seconds"][sel])
    # one preconditioned iteration in units of one plain CG iteration, wall time on the CPU
    out["cpu.L32.step_cost"] = mean_err(
        (data["cpu_pcg_seconds"] / data["cpu_pcg_iters"])
        / (data["cpu_cg_seconds"] / data["cpu_cg_iters"]))
    return out


def diagnosis_numbers() -> dict:
    """Why the gain shrinks near m_c: the spectrum of K^dag A K, the topological modes,
    the low-mode training loss and exact deflation (benchmarks/critical_spectrum.py,
    topology_low_modes.py, lowmode_loss.py, deflation.py)."""
    out = {}
    for r in json.loads((RESULTS / "critical_spectrum.json").read_text()):
        tag = f"spec.L{r['L']}.m{r['m0']:+.2f}"
        out[f"{tag}.kappa_A"] = r["kappa_A"]
        out[f"{tag}.kappa_MA"] = r["kappa_MA"]
        out[f"{tag}.kappa_ratio"] = r["kappa_A"] / r["kappa_MA"]
        for k, kappa in r["deflated_kappa_MA"].items():
            out[f"{tag}.kappa_MA_defl{k}"] = kappa
    topo = json.loads((RESULTS / "topology_low_modes.json").read_text())
    for L in sorted({r["L"] for r in topo}):
        rows = [r for r in topo if r["L"] == L]
        out[f"topo.L{L}.n_configs"] = len(rows)
        out[f"topo.L{L}.index_matches"] = sum(r["index"] == -2 * round(r["Q"]) for r in rows)
        near = [r for r in rows if r["closest_mc_distance"] is not None
                and np.isfinite(r["closest_mc_distance"])]
        lam = np.log([r["lowest_A"][0] for r in near])
        dist = np.log([r["closest_mc_distance"] ** 2 for r in near])
        out[f"topo.L{L}.log_corr"] = float(np.corrcoef(lam, dist)[0, 1])
        masses = [m for r in rows for m in r["critical_m0"]]
        out[f"topo.L{L}.mc_min"] = min(masses)
        out[f"topo.L{L}.mc_max"] = max(masses)
    for r in json.loads((RESULTS / "lowmode_loss.json").read_text()):
        if "gain" in r:
            out[f"lowmode.L{r['L']}.m{r['m0']:+.2f}.f{r['fraction']:.1f}.gain"] = {
                "value": r["gain"], "err": r["gain_err"]}
    defl = json.loads((RESULTS / "deflation.json").read_text())
    for L in sorted({r["L"] for r in defl}):
        for k in sorted({r["k"] for r in defl}):
            for solver in ("cg", "transport"):
                sel = [r for r in defl if r["L"] == L and r["k"] == k and r["solver"] == solver]
                out[f"defl.L{L}.k{k}.{solver}.gain"] = mean_err(
                    np.array([r["cg_iterations"] / r["iterations"] for r in sel]))
        out[f"defl.L{L}.n_configs"] = len({r["config"] for r in defl if r["L"] == L})
    out["defl.max_x_rel_err"] = max(r["x_rel_err"] for r in defl)
    return out


def qcd_numbers() -> dict:
    """Quenched 2D SU(3): string tension three ways and the pion (benchmarks/qcd_observables.py)."""
    q = json.loads((RESULTS / "qcd_observables.json").read_text())

    def pair(v: list) -> dict:
        return {"value": v[0], "err": v[1]}

    out = {"n_configs": q["n_configs"], "acceptance": q["acceptance"],
           "L": q["shape"][0], "T": q["shape"][1], "beta": q["beta"],
           "plaquette": pair(q["plaquette"]), "sigma_area_law": pair(q["sigma_area_law"]),
           "sigma_creutz22": pair(q["sigma_creutz22"]),
           "sigma_area_fit": pair(q["sigma_area_fit"]),
           "area_fit_intercept": pair(q["area_fit_intercept"]),
           "plaquette_exact": q["plaquette_exact"],
           "plaquette_pull": (q["plaquette"][0] - q["plaquette_exact"]) / q["plaquette"][1],
           "n_masses": len(q["masses"]), "lightest_m0": min(q["masses"])}
    for m0, r in q["pion"].items():
        out[f"m{m0}.m_pi"] = {"value": r["m_pi"], "err": r["err"]}
        out[f"m{m0}.m_pcac"] = {"value": r["m_pcac"], "err": r["m_pcac_err"]}
    for key, f in q["fits"].items():
        out[f"fit.{key}.chi2"] = f["chi2"]
        out[f"fit.{key}.dof"] = f["dof"]
        out[f"fit.{key}.m_c"] = pair(f["m_c"])
    for name, s in q["critical_mass"].items():
        # one error in quadrature for the text, and its two parts
        out[f"m_c.{name}"] = {"value": s["value"], "err": float(np.hypot(s["stat"], s["sys"]))}
        out[f"m_c.{name}.stat"] = s["stat"]
        out[f"m_c.{name}.sys"] = s["sys"]
        out[f"m_c.{name}.n_fits"] = len(s["fits"])
    out["n_fits"] = len([k for k in q["fits"] if k.startswith(f"t{q['plateau'][0]}.")])
    out["straight_line_m_c"] = pair(q["straight_line_m_c"])
    out["curvature"] = pair(q["curvature"])
    out["curvature_sigma"] = q["curvature"][0] / q["curvature"][1]
    out["shift_sigma"] = ((q["straight_line_m_c"][0] - q["critical_mass"]["all"]["value"])
                          / q["straight_line_m_c"][1])
    return out


def sampler_numbers() -> dict:
    """Can the checks fail? Exact 2D SU(3) plaquettes, replica chains and broken samplers
    (benchmarks/sampler_checks.py)."""
    s = json.loads((RESULTS / "sampler_checks.json").read_text())
    pulls = [r["pull"] for r in s["beta_scan"]]
    out = {"n_traj": s["n_traj"], "L": s["shape"][0], "n_betas": len(pulls),
           "beta_min": min(r["beta"] for r in s["beta_scan"]),
           "beta_max": max(r["beta"] for r in s["beta_scan"]),
           "max_abs_pull": max(abs(x) for x in pulls),
           "scan_chi2": float(sum(x ** 2 for x in pulls)),
           "replica.n": s["replicas"]["dof"], "replica.chi2": s["replicas"]["chi2"],
           "replica.spread_over_error": s["replicas"]["spread_over_error"],
           "wrong_beta": s["wrong_beta"]}
    for name, r in s["controls"].items():
        out[f"{name}.pull"] = r["pull"]
        out[f"{name}.area_law_pull"] = r["area_law_pull"]
        out[f"{name}.exp_minus_dh"] = {"value": r["exp_minus_dh"][0],
                                       "err": r["exp_minus_dh"][1]}
        out[f"{name}.plaquette"] = {"value": r["plaquette"][0], "err": r["plaquette"][1]}
        out[f"{name}.acceptance"] = r["acceptance"]
    return out


def plaquette_numbers() -> dict:
    """2D U(1) against its exact finite-volume plaquette, 3D SU(2) against strong coupling
    (benchmarks/hmc_plaquette_scan.py)."""
    s = json.loads((RESULTS / "hmc_plaquette_scan.json").read_text())
    u1 = s["u1"]["points"]
    pulls = [r["pull"] for r in u1]
    out = {"u1.n_betas": len(u1), "u1.n_traj": s["u1"]["n_traj"],
           "u1.L": s["u1"]["shape"][0], "u1.beta_min": min(r["beta"] for r in u1),
           "u1.beta_max": max(r["beta"] for r in u1),
           "u1.max_abs_pull": max(abs(x) for x in pulls),
           "u1.chi2": float(sum(x ** 2 for x in pulls))}
    for r in u1:
        out[f"u1.b{r['beta']:.2f}"] = {"value": r["mean"], "err": r["err"]}
        out[f"u1.b{r['beta']:.2f}.exact"] = r["exact"]
        out[f"u1.b{r['beta']:.2f}.pull"] = r["pull"]
    for r in s["su2"]["points"]:
        out[f"su2.b{r['beta']:.2f}"] = {"value": r["mean"], "err": r["err"]}
    return out


def schwinger_numbers() -> dict:
    """The dynamical two-flavour Schwinger model (benchmarks/schwinger_dynamical.py)."""
    s = json.loads((RESULTS / "schwinger_dynamical.json").read_text())

    def pair(v: list) -> dict:
        return {"value": v[0], "err": v[1]}

    rw = s["reweighting"]
    rows = s["ensembles"]
    twins = [r["twin"] for r in rows]
    out = {"beta": s["beta"], "L": s["shape"][0], "n_masses": len(rows),
           "n_configs": rows[0]["n_configs"], "n_traj": s["n_traj"],
           "rw.L": rw["shape"][0], "rw.m0": rw["m0"], "rw.n_quenched": rw["n_quenched"],
           "rw.n_eff": rw["n_eff"], "rw.quenched": pair(rw["quenched"]),
           "rw.reweighted": pair(rw["reweighted"]), "rw.dynamical": pair(rw["dynamical"]),
           "rw.pull": rw["pull"], "rw.fermion_effect_sigma": rw["fermion_effect_sigma"],
           "twin.n_traj": len(twins[0]["plain"]["plaquette"]),
           "twin.max_plaquette_diff": max(t["max_plaquette_diff"] for t in twins),
           "twin.max_dh_diff": max(t["max_dh_diff"] for t in twins),
           "twin.n_same_accepts": sum(bool(t["same_accepts"]) for t in twins),
           "twin.iteration_gain.min": min(t["iteration_gain"] for t in twins),
           "twin.iteration_gain.max": max(t["iteration_gain"] for t in twins),
           "twin.time_gain.min": min(t["time_gain"] for t in twins),
           "twin.time_gain.max": max(t["time_gain"] for t in twins),
           "m0.max": max(r["m0"] for r in rows), "m0.min": min(r["m0"] for r in rows),
           "acceptance.min": min(r["acceptance"] for r in rows),
           "tau_charge.max": max(r["tau_charge"] for r in rows),
           "exponent": pair(s["power_law"]["exponent"]),
           "exponent_pull": (s["power_law"]["exponent"][0] - 2 / 3)
           / s["power_law"]["exponent"][1],
           "power_law.chi2": s["power_law"]["chi2"], "power_law.dof": s["power_law"]["dof"],
           "power_law.n": s["power_law"]["n"],
           "coefficient": pair(s["power_law"]["coefficient_at_two_thirds"])}
    for r in rows:
        tag = f"m{r['m0']:+.2f}"
        out[f"{tag}.m_pi"] = pair(r["m_pi"])
        out[f"{tag}.m_pcac"] = pair(r["m_pcac"])
        out[f"{tag}.plaquette"] = pair(r["plaquette"])
        out[f"{tag}.iteration_gain"] = r["twin"]["iteration_gain"]
        out[f"{tag}.time_gain"] = r["twin"]["time_gain"]
    return out


def su3_numbers() -> dict:
    """The 4D quenched SU(3) pilot (benchmarks/su3_preconditioner.py): its lightest and
    heaviest bare masses as `light` and `heavy`."""
    s = json.loads((RESULTS / "su3_preconditioner.json").read_text())
    out = {"n_train": s["n_train"], "n_test": s["n_test"], "n_params": s["n_params"],
           "equivariance_violation": s["equivariance_violation"],
           "plaquette_ref": s["plaquette_ref"]}
    for L, p in s["plaquette"].items():
        out[f"plaquette.L{L}"] = mean_err(np.array(p))
    rows = s["rows"]
    out["max_x_rel_err"] = max(r[k]["x_rel_err"] for r in rows
                               for k in ("transport", "transport_rot", "cnn"))
    for tag, m0 in (("light", min(s["masses"])), ("heavy", max(s["masses"]))):
        sel = [r for r in rows if r["m0"] == m0]
        out[f"{tag}.m0"] = m0
        out[f"{tag}.cg_iters"] = float(np.median([r["cg"]["iters"] for r in sel]))
        for key, name in (("transport", "gain"), ("transport_rot", "rot.gain"),
                          ("cnn", "cnn.gain")):
            out[f"{tag}.{name}"] = mean_err(
                np.array([r["cg"]["iters"] / r[key]["iters"] for r in sel]))
        timed = [r for r in s["timing"] if r["m0"] == m0]
        out[f"{tag}.time_ratio"] = mean_err(
            np.array([r["pcg_seconds"] / r["cg_seconds"] for r in timed]))
    return out


# plan Phase 3 results: file stem in results/ -> prefix in numbers.json
PHASE3 = {"even_odd": "eo", "training_variants": "tv", "mass_conditioned": "mc",
          "finetune_deflated": "ft", "out_of_distribution": "ood",
          "evaluation_checks": "ev", "many_rhs": "rhs"}


def flatten(tree: dict, prefix: str = "") -> dict:
    """A result file's numbers as flat dotted keys: a [mean, error] pair becomes
    {"value", "err"}, a number stays a number; per-row lists, strings and the git commit
    are left out, the report quoting only summaries."""
    out = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, f"{name}."))
        elif (isinstance(value, list) and len(value) == 2
              and all(isinstance(x, (int, float)) for x in value) and value[1] >= 0):
            out[name] = {"value": float(value[0]), "err": float(value[1])}
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            out[name] = value
    return out


def figures() -> None:
    # flat dotted keys, the form report/common.typ's num() looks up
    numbers = {f"cg.{k}": v for k, v in cg_numbers().items()}
    if (RESULTS / "learned_preconditioner.npz").exists():
        numbers.update({f"lp.{k}": v for k, v in preconditioner_numbers().items()})
    if (RESULTS / "deflation.json").exists():
        numbers.update({f"dg.{k}": v for k, v in diagnosis_numbers().items()})
    if (RESULTS / "qcd_observables.json").exists():
        numbers.update({f"qcd.{k}": v for k, v in qcd_numbers().items()})
    if (RESULTS / "su3_preconditioner.json").exists():
        numbers.update({f"su3.{k}": v for k, v in su3_numbers().items()})
    if (RESULTS / "schwinger_dynamical.json").exists():
        numbers.update({f"sw.{k}": v for k, v in schwinger_numbers().items()})
    if (RESULTS / "sampler_checks.json").exists():
        numbers.update({f"sc.{k}": v for k, v in sampler_numbers().items()})
    if (RESULTS / "hmc_plaquette_scan.json").exists():
        numbers.update({f"plaq.{k}": v for k, v in plaquette_numbers().items()})
    for stem, prefix in PHASE3.items():
        if (RESULTS / f"{stem}.json").exists():
            tree = json.loads((RESULTS / f"{stem}.json").read_text())
            numbers.update({f"{prefix}.{k}": v for k, v in flatten(tree).items()})
    numbers.update({f"quoted.{k}": v for k, v in QUOTED.items()})
    (RESULTS / "numbers.json").write_text(json.dumps(numbers, indent=2) + "\n")
    for kind in ("report", "slide"):
        print(plot_cg_cost(RESULTS, PLOTS, kind))
        if (RESULTS / "learned_preconditioner.npz").exists():
            print(plot_learned_preconditioner(RESULTS, PLOTS, kind))
        if (RESULTS / "qcd_observables.json").exists():
            print(plot_qcd_observables(RESULTS, PLOTS, kind))
        if (RESULTS / "schwinger_dynamical.json").exists():
            print(plot_schwinger(RESULTS, PLOTS, kind))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compute", action="store_true")
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    if args.compute:
        from benchmarks import (
            cg_cost,
            learned_preconditioner,
            qcd_observables,
            sampler_checks,
            schwinger_dynamical,
            su3_preconditioner,
        )
        cg_cost.main()
        sampler_checks.main()
        qcd_observables.main()
        learned_preconditioner.main()
        su3_preconditioner.main()
        schwinger_dynamical.main()
    if args.figures or not args.compute:
        figures()


if __name__ == "__main__":
    main()
