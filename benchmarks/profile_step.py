"""Where the time of one preconditioned CG step goes, at L = 32 on the CPU.

A PCG iteration applies A = D^dag D once, M = K K^dag once (eight transport layers) and a few
vector updates; plain CG skips M. Times each piece, and one 8 -> 8 transport layer against
its four hops."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch  # noqa: E402

from benchmarks.learned_preconditioner import (  # noqa: E402
    N_TEST,
    V1_CHANNELS,
    V1_LAYERS,
    V1_WEIGHTS,
    ensemble,
    normal_op,
)
from src.preconditioner import LearnedPreconditioner, background  # noqa: E402

RESULTS = Path(__file__).parent.parent / "results"
L = 32
M0 = -0.2
REPEATS = 50


def timed(fn, *args) -> float:
    for _ in range(3):
        fn(*args)
    t0 = time.perf_counter()
    for _ in range(REPEATS):
        fn(*args)
    return (time.perf_counter() - t0) / REPEATS


def main() -> None:
    torch.set_num_threads(4)
    smc, cfgs = ensemble(L, N_TEST)
    u = cfgs[0].to(torch.complex128)
    model = LearnedPreconditioner(4, V1_CHANNELS, V1_LAYERS)
    model.load_state_dict(torch.load(V1_WEIGHTS / f"m{M0:+.2f}_transport.pt"))
    model = model.to(torch.complex128)
    bg = background(smc.edge_index, u, True)
    apply_a = normal_op(smc, u, M0, torch.device("cpu"))
    v = torch.randn(L * L, 1, 4, dtype=torch.complex128)
    out = {}
    with torch.no_grad():
        out["A"] = timed(apply_a, v)
        out["M"] = timed(lambda w: model.M(w, bg), v)
        out["K"] = timed(lambda w: model.K(w, bg), v)
        out["K_dag"] = timed(lambda w: model.K_dag(w, bg), v)
        # vector work of one CG iteration: two inner products and three axpys
        out["vector_ops"] = timed(lambda w: (torch.sum(w.conj() * w).real, w + 0.1 * w,
                                             w - 0.1 * w, w + 0.1 * w,
                                             torch.sum(w.conj() * w).real), v)
        mid = model.layers[1]
        psi = torch.randn(L * L, V1_CHANNELS, 1, 4, dtype=torch.complex128)
        out["layer8x8"] = timed(lambda w: mid(w, bg), psi)
        out["layer8x8_hops"] = timed(bg.hops, psi)
    cg_step = out["A"] + out["vector_ops"]
    out["step_cost"] = (cg_step + out["M"]) / cg_step
    RESULTS.joinpath("profile_step.json").write_text(json.dumps(out, indent=1))
    for k, t in out.items():
        print(f"{k:20s} {t * 1e3:8.3f} ms" if k != "step_cost" else f"{k:20s} {t:8.2f}")


if __name__ == "__main__":
    main()
