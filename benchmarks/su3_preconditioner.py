"""A pilot in four dimensions: the learned preconditioner of learned_preconditioner.py, same
architecture and training, for the Wilson-Dirac normal equation on quenched SU(3) at
beta = 6.0, trained on 4^4 and tested on 8^4 configurations it never saw.

Per test configuration and bare mass: CG, PCG with the transport network, PCG with the
same layers on identity links (a plain CNN), and the transport network after a random
SU(3) gauge rotation of links and source. The plaquette of each ensemble is checked
against the known quenched value at beta = 6.0, 0.5937. Run with --scout first to see how
the CG cost grows with -m0 on one test configuration, which fixes MASSES."""
import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.dirac import pcg  # noqa: E402
from src.experiment import (  # noqa: E402
    CHANNELS,
    LAYERS,
    MAX_ITER,
    RTOL,
    STEPS,
    best_time,
    timed_pcg,
)
from src.experiment_su3 import (  # noqa: E402
    BETA,
    CPU,
    DIM,
    MASSES,
    N_TEST,
    N_TRAIN,
    PLAQUETTE_REF,
    RESULTS,
    ROOT,
    TEST_L,
    TRAIN_L,
    VARIANTS,
    WEIGHTS,
    ensemble,
    normal_op,
    plaquette,
    random_su3,
    random_vector,
    single_precision_m,
    train,
)
from src.preconditioner import (  # noqa: E402
    background,
    gauge_transform,
)


def scout() -> None:
    smc, configs, acc = ensemble(TEST_L, N_TEST)
    u = configs[0].to(torch.complex128)
    print(f"L={TEST_L} acceptance {acc:.2f}, plaquette {plaquette(smc, u):.4f}")
    b = random_vector(TEST_L ** DIM, torch.complex128, torch.Generator().manual_seed(0))
    for m0 in (0.0, -0.2, -0.4, -0.5, -0.6, -0.7, -0.75, -0.8):
        with torch.no_grad():
            _, n, _ = pcg(normal_op(smc, u, m0), b, rtol=RTOL, max_iter=MAX_ITER)
        print(f"m0={m0:+.2f} CG {n}")


def main() -> None:
    torch.set_num_threads(4)
    t_start = time.perf_counter()
    smc_tr, train_cfgs, acc_tr = ensemble(TRAIN_L, N_TRAIN)
    smc_te, test_cfgs, acc_te = ensemble(TEST_L, N_TEST)
    plaq = {TRAIN_L: [plaquette(smc_tr, u.to(torch.complex128)) for u in train_cfgs],
            TEST_L: [plaquette(smc_te, u.to(torch.complex128)) for u in test_cfgs]}
    for L, p in plaq.items():
        print(f"L={L} plaquette {np.mean(p):.4f} +- {np.std(p) / np.sqrt(len(p)):.4f}"
              f" (reference {PLAQUETTE_REF})")
    train_cfgs = [u.to(torch.complex64) for u in train_cfgs]

    models, training = {}, {}
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    for m0 in MASSES:
        for variant in VARIANTS:
            model, losses, secs = train(smc_tr, train_cfgs, m0, variant == "transport")
            torch.save(model.state_dict(), WEIGHTS / f"m{m0:+.2f}_{variant}.pt")
            models[m0, variant] = model
            training[f"m{m0:+.2f}.{variant}"] = {
                "seconds": round(secs, 1), "loss_first": losses[0],
                "loss_final": float(np.mean(losses[-100:])), "curve": losses[::10]}
            print(f"trained m0={m0:+.2f} {variant:9s} | loss {losses[0]:.3f} -> "
                  f"{np.mean(losses[-100:]):.4f} | {secs:.0f} s")

    num_nodes = TEST_L ** DIM
    rows = []
    with torch.no_grad():
        for c, u in enumerate(test_cfgs):
            u = u.to(torch.complex128)
            b = random_vector(num_nodes, torch.complex128, torch.Generator().manual_seed(c))
            g = random_su3(num_nodes, 1000 + c)
            u_rot, b_rot = gauge_transform(smc_te.edge_index, u, g), g @ b
            for m0 in MASSES:
                apply_a = normal_op(smc_te, u, m0)
                x_cg, n_cg, t_cg = timed_pcg(apply_a, b, None, CPU)
                runs = {"cg": (n_cg, t_cg, 0.0, 0.0)}
                for name, uu, bb, model, eq in (
                        ("transport", u, b, models[m0, "transport"], True),
                        ("cnn", u, b, models[m0, "cnn"], False),
                        ("transport_rot", u_rot, b_rot, models[m0, "transport"], True)):
                    a_s = normal_op(smc_te, uu, m0)
                    x, n, t = timed_pcg(a_s, bb, single_precision_m(model, smc_te, uu, eq), CPU)
                    res = (torch.linalg.vector_norm(a_s(x) - bb)
                           / torch.linalg.vector_norm(bb)).item()
                    back = g.mH @ x if name == "transport_rot" else x
                    err = (torch.linalg.vector_norm(back - x_cg)
                           / torch.linalg.vector_norm(x_cg)).item()
                    runs[name] = (n, t, err, res)
                rows.append({"config": c, "m0": m0, **{
                    k: {"iters": v[0], "seconds": v[1], "x_rel_err": v[2], "residual": v[3]}
                    for k, v in runs.items()}})
                print(f"cfg={c} m0={m0:+.2f} | " + " ".join(
                    f"{k} {v[0]}" for k, v in runs.items()))

        timing = []
        for c, u in enumerate(test_cfgs[:3]):
            u = u.to(torch.complex128)
            b = random_vector(num_nodes, torch.complex128, torch.Generator().manual_seed(c))
            for m0 in MASSES:
                apply_a = normal_op(smc_te, u, m0)
                n_cg, t_cg = best_time(apply_a, b, None, CPU)
                apply_m = single_precision_m(models[m0, "transport"], smc_te, u, True)
                n_m, t_m = best_time(apply_a, b, apply_m, CPU)
                timing.append({"config": c, "m0": m0, "cg_iters": n_cg, "cg_seconds": t_cg,
                               "pcg_iters": n_m, "pcg_seconds": t_m})
                print(f"CPU cfg={c} m0={m0:+.2f} | CG {n_cg} in {t_cg:.2f} s | "
                      f"PCG {n_m} in {t_m:.2f} s")

        gen = torch.Generator().manual_seed(8)
        psi = random_vector(num_nodes, torch.complex128, gen)
        g = random_su3(num_nodes, 7)
        model = copy.deepcopy(models[MASSES[-1], "transport"]).to(torch.complex128)
        u = test_cfgs[0].to(torch.complex128)
        out = model.K(psi, background(smc_te.edge_index, u))
        out_rot = model.K(g @ psi, background(smc_te.edge_index,
                                              gauge_transform(smc_te.edge_index, u, g)))
        violation = ((out_rot - g @ out).abs().max() / out.abs().max()).item()

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    out = {"dim": DIM, "beta": BETA, "train_L": TRAIN_L, "test_L": TEST_L,
           "n_train": N_TRAIN, "n_test": N_TEST, "masses": MASSES, "channels": CHANNELS,
           "layers": LAYERS, "steps": STEPS, "rtol": RTOL,
           "acceptance": {TRAIN_L: acc_tr, TEST_L: acc_te},
           "plaquette": {str(L): p for L, p in plaq.items()}, "plaquette_ref": PLAQUETTE_REF,
           "n_params": sum(p.numel() for p in models[MASSES[0], "transport"].parameters()),
           "equivariance_violation": violation, "training": training, "rows": rows,
           "timing": timing, "commit": commit,
           "wall_seconds": round(time.perf_counter() - t_start, 1)}
    (RESULTS / "su3_preconditioner.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"total {out['wall_seconds']} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scout", action="store_true")
    if parser.parse_args().scout:
        scout()
    else:
        main()
