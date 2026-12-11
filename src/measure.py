from collections.abc import Callable

import numpy as np
import torch
from scipy.optimize import fsolve
from scipy.special import iv

from src.dirac import (
    WilsonDiracOperator,
    conjugate_gradient,
    g5_spin_last,
    get_gamma_matrices,
    normal_operator,
    pcg,
)
from src.lattice import find_rectangular_loops

# Observables are split into per-configuration kernels (take explicit field
# tensors) and ensemble_* wrappers that average over HMC samples and attach
# jackknife errors. Single-configuration numbers are for debugging only; the
# ensemble versions are what plans and the report may cite.


# ---------------------------------------------------------------------------
# Autocorrelation and jackknife
# ---------------------------------------------------------------------------
#
# HMC configurations are a Markov chain, so consecutive measurements are
# correlated and the plain jackknife (which assumes independence) underestimates
# every error bar by sqrt(2 tau_int). All three jackknife helpers therefore
# inflate their error by that factor, estimated from the series itself in
# Monte-Carlo-time order. Inflation rather than block-binning because our
# ensembles are O(10-100) configurations, where binning leaves too few blocks to
# estimate a variance from; for a long chain the two agree.

def autocorrelation(values: list[float] | np.ndarray,
                    max_lag: int | None = None) -> np.ndarray:
    """Normalized autocorrelation rho(t), rho(0) = 1, of a Monte-Carlo-ordered
    series."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    if max_lag is None:
        max_lag = n - 1
    max_lag = min(max_lag, n - 1)
    d = v - v.mean()
    var = float(np.dot(d, d)) / n
    if var <= 0.0:
        return np.ones(1)
    rho = np.array([np.dot(d[: n - t], d[t:]) / (n * var)
                    for t in range(max_lag + 1)])
    return rho


def integrated_autocorrelation_time(values: list[float] | np.ndarray,
                                    c: float = 5.0) -> tuple[float, int]:
    """tau_int = 1/2 + sum_{t>=1} rho(t), truncated by the Madras-Sokal
    self-consistent window (smallest W with W >= c tau_int(W)). An independent
    series gives tau_int = 1/2, so the variance inflation 2 tau_int is 1."""
    v = np.asarray(values, dtype=float)
    if len(v) < 4:
        return 0.5, 0
    # lags beyond n/2 are estimated from too few pairs to carry signal
    rho = autocorrelation(v, max_lag=len(v) // 2)
    if len(rho) < 2:
        return 0.5, 0
    tau = 0.5 + np.cumsum(rho[1:])
    satisfied = np.arange(1, len(tau) + 1) >= c * tau
    if not satisfied.any():
        # the chain is too short to resolve its own tau; the full available sum
        # is then a lower bound on the true tau, and the error bar with it
        window = len(tau) - 1
    else:
        window = int(np.argmax(satisfied))
    return max(float(tau[window]), 0.5), int(window + 1)


def autocorrelation_inflation(values: list[float] | np.ndarray) -> float:
    """Factor by which an independence-assuming error bar must be multiplied."""
    tau, _ = integrated_autocorrelation_time(values)
    return float(np.sqrt(2.0 * tau))


def jackknife_mean(values: list[float] | np.ndarray) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n < 2:
        return float(v.mean()), float('nan')
    jk = np.array([np.mean(np.delete(v, i)) for i in range(n)])
    err = np.sqrt((n - 1) / n * np.sum((jk - jk.mean()) ** 2))
    return float(v.mean()), float(err * autocorrelation_inflation(v))


def jackknife_transformed(
    values: list[float] | np.ndarray,
    fn: Callable[[float], float],
) -> tuple[float, float]:
    """Jackknife error of fn(mean(values)) for a nonlinear fn (e.g. -log)."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    center = float(fn(v.mean()))
    if n < 2:
        return center, float('nan')
    jk = np.array([fn(np.mean(np.delete(v, i))) for i in range(n)])
    err = np.sqrt((n - 1) / n * np.sum((jk - jk.mean()) ** 2))
    return center, float(err * autocorrelation_inflation(v))


def jackknife_columns(
    rows: np.ndarray,
    fn: Callable[[np.ndarray], float],
) -> tuple[float, float]:
    """Jackknife for a statistic fn computed from the column-mean of a
    [samples, features] array (e.g. a fit through an averaged correlator)."""
    n = rows.shape[0]
    center = float(fn(rows.mean(axis=0)))
    if n < 2:
        return center, float('nan')
    jk = np.array([fn(np.delete(rows, i, axis=0).mean(axis=0)) for i in range(n)])
    err = np.sqrt((n - 1) / n * np.sum((jk - jk.mean()) ** 2))
    # the statistic mixes all columns, so take the slowest-decorrelating one
    inflation = max(autocorrelation_inflation(rows[:, j])
                    for j in range(rows.shape[1]))
    return center, float(err * inflation)


# ---------------------------------------------------------------------------
# Per-configuration kernels
# ---------------------------------------------------------------------------

@torch.no_grad()
def average_plaquette(u_gates: torch.Tensor, plaq_idx: torch.Tensor,
                      group_dim: int) -> float:
    """Mean Re Tr(U_p)/N over all plaquettes (reverse path composition,
    matching WilsonAction)."""
    u_p = u_gates[plaq_idx]
    loop = u_p[:, 0]
    for i in range(1, u_p.shape[1]):
        loop = torch.matmul(u_p[:, i], loop)
    tr = torch.einsum('pii -> p', loop).real
    return (tr / group_dim).mean().item()


@torch.no_grad()
def wilson_loop_average(
    u_gates: torch.Tensor,
    lattice_shape: tuple[int, ...],
    edge_index: torch.Tensor,
    R: int,
    T: int,
) -> float:
    """Mean Re Tr(W_{RxT})/N over all positions and orientations."""
    loop_idx = find_rectangular_loops(lattice_shape, edge_index, R=R, T=T)
    return average_plaquette(u_gates, loop_idx, u_gates.size(-1))


@torch.no_grad()
def pion_correlator(
    dirac: WilsonDiracOperator,
    phi: torch.Tensor,
    u_su3: torch.Tensor,
    edge_index: torch.Tensor,
    edge_dirs: torch.Tensor,
    is_fwd: torch.Tensor,
    lattice_shape: tuple[int, ...],
    max_dist: int = 8,
    max_iter: int = 300,
) -> dict[int, float]:
    """C(r): point-source quark propagator magnitude, radially averaged over
    Manhattan shells."""
    num_nodes = int(np.prod(lattice_shape))
    source = torch.zeros(num_nodes, 3, 4, dtype=torch.complex64,
                         device=u_su3.device)
    center_coords = [d // 2 for d in lattice_shape]
    center_node = int(np.ravel_multi_index(center_coords, lattice_shape))
    source[center_node] = 1.0 + 0.0j

    x = conjugate_gradient(dirac, source, phi, edge_index, edge_dirs, u_su3,
                           is_fwd, max_iter=max_iter, tol=1e-6)
    correlator = torch.sum(x.abs() ** 2, dim=(-1, -2)).cpu()

    grid = np.indices(lattice_shape)
    center_arr = np.array(center_coords).reshape([-1] + [1] * len(lattice_shape))
    distances = np.sum(np.abs(grid - center_arr), axis=0).flatten()

    C_r = {}
    for r in range(1, max_dist + 1):
        mask = (distances == r)
        if mask.any():
            C_r[r] = correlator[mask].mean().item()
    return C_r


@torch.no_grad()
def pion_timeslice_correlator(
    dirac: WilsonDiracOperator,
    u: torch.Tensor,
    edge_index: torch.Tensor,
    edge_dirs: torch.Tensor,
    is_fwd: torch.Tensor,
    lattice_shape: tuple[int, ...],
    rtol: float = 1e-10,
    max_iter: int = 20000,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Zero-momentum correlators of a point source at the origin, summed over x at each
    time t (the last lattice axis): C_PP(t) = sum_x tr[S S^dag] of the gamma5 pseudoscalar,
    and C_AP(t) = sum_x tr[gamma_t S S^dag], the time component of the axial current
    against it (both by S(0, x) = gamma5 S(x, 0)^dag gamma5). One solve per colour and spin
    of the source, so that the traces are gauge invariant. Returns C_PP, C_AP and the
    largest CG iteration count."""
    num_nodes = int(np.prod(lattice_shape))
    n_c = u.shape[-1]
    phi = torch.zeros(num_nodes, 2, dtype=u.dtype, device=u.device)
    apply_a = normal_operator(dirac, phi, edge_index, edge_dirs, u, is_fwd)
    gamma_t = dirac.gammas[len(lattice_shape) - 1].to(u.dtype)
    total = torch.zeros(num_nodes, dtype=torch.float64)
    axial = torch.zeros(num_nodes, dtype=torch.float64)
    worst = 0
    for c in range(n_c):
        for s in range(4):
            b = torch.zeros(num_nodes, n_c, 4, dtype=u.dtype, device=u.device)
            b[0, c, s] = 1.0
            # D^-1 b = (D^dag D)^-1 D^dag b, with D^dag = g5 D g5
            rhs = g5_spin_last(dirac.g5, dirac(g5_spin_last(dirac.g5, b), phi, edge_index,
                                               edge_dirs, u, is_fwd))
            x, n_iter, _ = pcg(apply_a, rhs, rtol=rtol, max_iter=max_iter)
            worst = max(worst, n_iter)
            total += (x.abs() ** 2).sum(dim=(1, 2)).double().cpu()
            # tr[gamma_t x x^dag], summed over colour
            axial += torch.einsum("ab, vcb, vca -> v", gamma_t, x, x.conj()).real.double().cpu()
    time = np.unravel_index(np.arange(num_nodes), lattice_shape)[-1]
    t_len = lattice_shape[-1]
    return (np.bincount(time, weights=total.numpy(), minlength=t_len),
            np.bincount(time, weights=axial.numpy(), minlength=t_len), worst)


def pcac_mass(c_pp: np.ndarray, c_ap: np.ndarray) -> np.ndarray:
    """m_PCAC(t) for t = 1 .. T-2 from the axial Ward identity d_t A_t = 2 m P, with the
    symmetric derivative; the sign makes it positive above the critical mass."""
    return (c_ap[2:] - c_ap[:-2]) / (4 * c_pp[1:-1])


def exact_plaquette_2d(beta: float, n_c: int, q_max: int = 40) -> float:
    """<Re tr U_p / N> of the 2D SU(N) Wilson action S = beta sum_p (1 - Re tr U_p / N) in
    infinite volume, where the plaquettes are independent: d ln z / d beta of the one-link
    integral z = sum_q det[I_(q + j - i)(beta / N)]_(i, j < N) (Gross and Witten; the sum
    over q enforces det U = 1). Torus corrections fall exponentially with the volume."""

    def ln_z(b: float) -> float:
        i, j = np.indices((n_c, n_c))
        return float(np.log(sum(np.linalg.det(iv(q + j - i, b / n_c))
                                for q in range(-q_max, q_max + 1))))

    h = 1e-5 * max(1.0, beta)
    return (ln_z(beta + h) - ln_z(beta - h)) / (2 * h)


def jackknife_covariance(
    rows: np.ndarray,
    fn: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """A vector statistic fn of the column means and its jackknife covariance, inflated by
    the slowest column's autocorrelation like jackknife_columns."""
    n = rows.shape[0]
    center = np.asarray(fn(rows.mean(axis=0)), dtype=float)
    jk = np.array([fn(np.delete(rows, i, axis=0).mean(axis=0)) for i in range(n)])
    d = jk - jk.mean(axis=0)
    inflation = max(autocorrelation_inflation(rows[:, j]) for j in range(rows.shape[1]))
    return center, (n - 1) / n * d.T @ d * inflation ** 2


def correlated_fit(x: np.ndarray, y: np.ndarray, cov: np.ndarray,
                   degree: int) -> tuple[np.ndarray, float, int]:
    """Generalised least squares for a polynomial of `degree` (coefficients highest power
    first, as np.polyfit) with the full covariance of y; returns the coefficients, chi^2 and
    the degrees of freedom. Points measured on the same configurations are correlated, and
    an uncorrelated chi^2 would misjudge the fit."""
    a = np.vander(np.asarray(x, dtype=float), degree + 1)
    ci = np.linalg.inv(cov)
    coef = np.linalg.solve(a.T @ ci @ a, a.T @ ci @ y)
    r = y - a @ coef
    return coef, float(r @ ci @ r), len(y) - degree - 1


def cosh_effective_mass(c: np.ndarray) -> np.ndarray:
    """m_eff(t) for t = 1 .. T-2 from C(t-1) + C(t+1) = 2 cosh(m) C(t), exact for a single
    state on a periodic lattice; nan where the ratio falls below 1 (noise)."""
    ratio = (c[:-2] + c[2:]) / (2 * c[1:-1])
    with np.errstate(invalid="ignore"):
        return np.where(ratio >= 1, np.arccosh(np.maximum(ratio, 1)), np.nan)


@torch.no_grad()
def chiral_condensate_sample(
    dirac: WilsonDiracOperator,
    phi: torch.Tensor,
    u_su3: torch.Tensor,
    edge_index: torch.Tensor,
    edge_dirs: torch.Tensor,
    is_fwd: torch.Tensor,
    num_noise_vectors: int = 3,
) -> float:
    """<psi_bar psi> on one configuration via a Z2 stochastic trace."""
    num_nodes = phi.size(0)
    total = 0.0
    for _ in range(num_noise_vectors):
        shape = (num_nodes, 3, 4)
        noise = torch.randint(0, 2, shape, device=u_su3.device).float() * 2 - 1
        noise = noise + 1j * (torch.randint(0, 2, shape,
                                            device=u_su3.device).float() * 2 - 1)
        noise = (noise / np.sqrt(2)).to(torch.complex64)

        x = conjugate_gradient(dirac, noise, phi, edge_index, edge_dirs, u_su3,
                               is_fwd, max_iter=200)
        # D^dag x = D^-1 noise, using D^dag = g5 D g5
        g5_x = g5_spin_last(dirac.g5, x)
        d_g5_x = dirac(g5_x, phi, edge_index, edge_dirs, u_su3, is_fwd)
        d_dag_x = g5_spin_last(dirac.g5, d_g5_x)
        total += torch.sum(noise.conj() * d_dag_x).real.item()

    return total / (num_noise_vectors * num_nodes * 3 * 4)


# ---------------------------------------------------------------------------
# Ensemble observables (HMC samples in, central values with errors out)
# ---------------------------------------------------------------------------

def ensemble_cornell_potential(
    u_samples: list[torch.Tensor],
    lattice_shape: tuple[int, ...],
    edge_index: torch.Tensor,
    r_max: int = 4,
    t_fixed: int = 2,
) -> dict[int, tuple[float, float]]:
    """V(R) = -(1/T) ln <W(R,T)> with jackknife errors from the ensemble."""
    potential = {}
    for r in range(1, r_max + 1):
        w_vals = [wilson_loop_average(u, lattice_shape, edge_index, r, t_fixed)
                  for u in u_samples]
        potential[r] = jackknife_transformed(
            w_vals, lambda m: -(1.0 / t_fixed) * np.log(max(m, 1e-12)))
    return potential


def fit_string_tension(
    potential: dict[int, tuple[float, float]],
) -> tuple[float, float]:
    """Linear fit V(R) = c + sigma R; the naive error propagates the V errors."""
    rs = np.array(sorted(potential.keys()), dtype=float)
    vs = np.array([potential[int(r)][0] for r in rs])
    errs = np.array([potential[int(r)][1] for r in rs])
    sigma, _ = np.polyfit(rs, vs, 1)
    denom = np.sqrt(np.sum((rs - rs.mean()) ** 2))
    sigma_err = float(np.sqrt(np.mean(errs ** 2)) / max(denom, 1e-12))
    return float(sigma), sigma_err


def ensemble_pion_mass(
    correlators: list[dict[int, float]],
    fit_start: int = 1,
    fit_stop: int = 5,
) -> tuple[dict[int, float], float, float]:
    """Effective mass from the log-slope of the ensemble-averaged correlator,
    jackknifed over configurations."""
    rs = sorted(set.intersection(*(set(c.keys()) for c in correlators)))
    rows = np.array([[c[r] for r in rs] for c in correlators])
    sl = slice(fit_start, min(fit_stop, len(rs)))
    rs_arr = np.array(rs, dtype=float)

    def fit(mean_c: np.ndarray) -> float:
        slope, _ = np.polyfit(rs_arr[sl], np.log(np.maximum(mean_c[sl], 1e-30)), 1)
        return -slope

    mass, err = jackknife_columns(rows, fit)
    mean_correlator = dict(zip(rs, rows.mean(axis=0)))
    return mean_correlator, mass, err


def ensemble_chiral_condensate(values: list[float]) -> tuple[float, float]:
    return jackknife_mean(values)


def ensemble_gmor(
    u_samples: list[torch.Tensor],
    phi: torch.Tensor,
    lattice_shape: tuple[int, ...],
    edge_index: torch.Tensor,
    edge_dirs: torch.Tensor,
    is_fwd: torch.Tensor,
    quark_masses: list[float],
    yukawa: float = 0.0,
    max_dist: int = 6,
) -> list[tuple[float, float, float]]:
    """GMOR check on a fixed (quenched) ensemble: m_pi(m_q) with errors,
    measured with the same configurations at every quark mass."""
    results = []
    for mq in quark_masses:
        dirac = WilsonDiracOperator(y=yukawa, bare_mass=mq)
        correlators = [
            pion_correlator(dirac, phi, u, edge_index, edge_dirs, is_fwd,
                            lattice_shape, max_dist=max_dist)
            for u in u_samples
        ]
        _, m_pi, err = ensemble_pion_mass(correlators)
        results.append((mq, m_pi, err))
    return results


def ensemble_electroweak_masses(
    phi_samples: list[torch.Tensor],
    u_su2_samples: list[torch.Tensor],
    u_u1_samples: list[torch.Tensor],
    edge_index: torch.Tensor,
    is_fwd: torch.Tensor,
    higgs_calc,
    g_su2: float = 1.0,
    g_u1: float = 0.5,
) -> dict:
    """Align every configuration to unitary gauge, measure W/Z/photon masses
    on each, and jackknife over the ensemble."""
    per_sample = {'W Boson': [], 'Z Boson': [], 'Photon': [], 'rho': [], 'vev': []}

    for phi, u2, u1 in zip(phi_samples, u_su2_samples, u_u1_samples):
        phi_a, u2_a, u1_a = align_to_unitary_gauge(phi, edge_index, u2, u1)
        stats = measure_electroweak_masses(
            phi_a, u2_a, u1_a, edge_index, is_fwd, higgs_calc,
            g_su2=g_su2, g_u1=g_u1, verbose=False)
        for name in ('W Boson', 'Z Boson', 'Photon'):
            per_sample[name].append(stats['masses'][name])
        per_sample['rho'].append(stats['rho'])
        per_sample['vev'].append(torch.norm(phi, dim=-1).mean().item())

    return {key: jackknife_mean(vals) for key, vals in per_sample.items()}


# ---------------------------------------------------------------------------
# Electroweak sector
# ---------------------------------------------------------------------------

@torch.no_grad()
def align_to_unitary_gauge(
    phi: torch.Tensor,
    edge_index: torch.Tensor,
    u_su2: torch.Tensor,
    u_u1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rotate phi to [0, |phi|] at every node and co-rotate the SU(2) links,
    leaving the action invariant (unitary gauge)."""
    norm = torch.norm(phi, dim=-1)
    a, b = phi[:, 0], phi[:, 1]

    # G = [[b, -a], [conj(a), conj(b)]] / |phi| sends [a, b] to [0, |phi|]
    g_mats = torch.stack([
        torch.stack([b, -a], dim=-1),
        torch.stack([a.conj(), b.conj()], dim=-1),
    ], dim=-2) / norm.clamp_min(1e-8).view(-1, 1, 1)

    eye = torch.eye(2, dtype=torch.complex64, device=phi.device)
    degenerate = (norm < 1e-8).view(-1, 1, 1)
    g_mats = torch.where(degenerate, eye, g_mats)

    phi_aligned = torch.zeros_like(phi)
    phi_aligned[:, 1] = norm.to(torch.complex64)

    # U'_e = G_dst U_e G_src^dag keeps every gauge-invariant quantity unchanged
    g_src = g_mats[edge_index[0]]
    g_tgt = g_mats[edge_index[1]]
    u_su2_aligned = torch.einsum('eij, ejk, ekl -> eil', g_tgt, u_su2, g_src.adjoint())

    # U(1) commutes with SU(2) rotations
    return phi_aligned, u_su2_aligned, u_u1


def measure_electroweak_masses(
    phi_vac: torch.Tensor,
    u_su2_vac: torch.Tensor,
    u_u1_vac: torch.Tensor,
    edge_index: torch.Tensor,
    is_fwd: torch.Tensor,
    higgs_calc,
    g_su2: float = 1.0,
    g_u1: float = 0.5,
    eps: float = 1e-3,
    verbose: bool = True,
) -> dict:
    device = phi_vac.device
    num_edges = u_su2_vac.shape[0]

    theta_w_theory = np.arctan(g_u1 / g_su2)

    tau_1 = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64, device=device)
    tau_3 = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex64, device=device)
    I_su2 = torch.eye(2, dtype=torch.complex64, device=device)

    gen_W = tau_1
    # the photon generator annihilates phi = [0, v]: exactly massless if the
    # vacuum is aligned
    gen_A = tau_3 + I_su2
    gen_Z = (g_su2 ** 2 * tau_3 - g_u1 ** 2 * I_su2) / (g_su2 ** 2 + g_u1 ** 2) ** 0.5

    u_su2_pure = I_su2.expand(num_edges, -1, -1)
    u_u1_pure = torch.ones((num_edges, 1, 1), dtype=torch.complex64, device=device)
    num_fwd_edges = int(is_fwd.sum().item())

    masses = {}
    for name, generator in [("W Boson", gen_W), ("Z Boson", gen_Z), ("Photon", gen_A)]:
        with torch.no_grad():
            s_base = higgs_calc(phi_vac, edge_index, is_fwd, u_su2_pure, u_u1_pure).item()

        u_eps_all = torch.matrix_exp(1j * eps * generator).expand(num_edges, -1, -1)
        with torch.no_grad():
            s_new = higgs_calc(phi_vac, edge_index, is_fwd, u_eps_all, u_u1_pure).item()

        # the kinetic action only sums forward edges, so normalize per forward edge
        delta_s_per_edge = (s_new - s_base) / num_fwd_edges
        mass = np.sqrt(max(0, 2 * delta_s_per_edge) / (eps ** 2))
        masses[name] = mass
        if verbose:
            print(f"{name:8} Mass: {mass:.4f}")

    mw, mz, ma = masses["W Boson"], masses["Z Boson"], masses["Photon"]

    if mz > 1e-6:
        rho_measured = (mw ** 2) / ((mz ** 2) * (np.cos(theta_w_theory) ** 2))
    else:
        rho_measured = 0.0

    if mz > 1e-6 and mw <= mz:
        sin2 = 1.0 - (mw ** 2 / mz ** 2)
        theta_w_measured = np.arcsin(np.sqrt(sin2))
    else:
        theta_w_measured = 0.0

    if verbose:
        print(f"Measured Rho parameter:  {rho_measured:.6f} (Theory: 1.0)")
        print(f"Measured Weinberg Angle: {np.degrees(theta_w_measured):.2f} deg "
              f"(Theory: {np.degrees(theta_w_theory):.2f} deg)")
        if abs(rho_measured - 1.0) < 0.05 and ma < 1e-2:
            print("SUCCESS: custodial symmetry preserved (rho ~ 1), photon massless.")
        else:
            print("WARNING: significant deviation in rho or the photon mass.")

    return {
        "masses": masses,
        "theta_w_theory": theta_w_theory,
        "theta_w_measured": theta_w_measured,
        "rho": rho_measured,
    }


# ---------------------------------------------------------------------------
# Miscellaneous ensemble statistics
# ---------------------------------------------------------------------------

@torch.no_grad()
def calculate_polyakov_loop(
    u_gates: torch.Tensor,
    L: int,
    dimensions: int,
    edge_index: torch.Tensor,
    temporal_dim: int | None = None,
) -> float:
    """Confinement order parameter: mean Re Tr(P)/N of the ordered product of
    forward links around the periodic temporal cycle, averaged over the spatial
    sites of one temporal slice. Assumes the interleaved get_pbc_edge_index
    layout, where node n's forward link in direction d is edge n*2*dims + 2*d."""
    t_dim = dimensions - 1 if temporal_dim is None else temporal_dim
    group_dim = u_gates.size(-1)
    device = u_gates.device

    stride = L ** t_dim
    nodes = torch.arange(L ** dimensions, device=device)
    nodes = nodes[(nodes // stride) % L == 0]

    loop = torch.eye(group_dim, dtype=u_gates.dtype, device=device)
    loop = loop.expand(nodes.numel(), group_dim, group_dim)
    for _ in range(L):
        e = nodes * (2 * dimensions) + 2 * t_dim
        # transport acts on column vectors, so each further link multiplies
        # from the left (same convention as find_rectangular_loops)
        loop = torch.matmul(u_gates[e], loop)
        nodes = edge_index[1, e]

    tr = torch.einsum('pii -> p', loop).real
    return (tr / group_dim).mean().item()


def calculate_susceptibility(samples: list[dict]) -> tuple[float, float]:
    mags = np.array([torch.norm(s['phi'], dim=-1).mean().item() for s in samples])
    chi = np.var(mags)
    # Binder cumulant: ~2/3 at a second-order transition
    u4 = 1 - np.mean(mags ** 4) / (3 * np.mean(mags ** 2) ** 2)
    return chi, u4


def jackknife_effective_mass(samples: list[dict], L: int) -> None:
    """Cosh-ratio effective mass with jackknife error bars from an ensemble of
    field configurations."""
    print(f"\nJACKKNIFE ENSEMBLE ANALYSIS ({len(samples)} configs)")
    n_samples = len(samples)
    t_half = L // 2
    individual_Ct = []

    for s in samples:
        phi = s['phi']
        phi_sq = torch.norm(phi, dim=-1) ** 2
        C_raw = np.mean(phi_sq.mean(dim=1).view(L, L).numpy(), axis=1)
        C_raw -= np.mean(C_raw)
        individual_Ct.append(np.array([np.mean(C_raw * np.roll(C_raw, -t))
                                       for t in range(L)]))

    individual_Ct = np.array(individual_Ct)
    jack_m_eff = np.zeros((n_samples, t_half - 1))

    for i in range(n_samples):
        block_Ct = np.mean(np.delete(individual_Ct, i, axis=0), axis=0)
        for t in range(1, t_half):
            ratio = block_Ct[t] / block_Ct[t + 1]

            def root_func(m: float) -> float:
                return (np.cosh(m * (t - t_half))
                        / np.cosh(m * (t + 1 - t_half)) - ratio)

            try:
                jack_m_eff[i, t - 1] = fsolve(root_func, x0=0.5)[0]
            except Exception:
                jack_m_eff[i, t - 1] = np.nan

    for t_idx in range(t_half - 1):
        masses = jack_m_eff[:, t_idx]
        valid = masses[~np.isnan(masses)]
        if len(valid) > n_samples // 2:
            avg_m = np.mean(valid)
            err_m = np.sqrt((n_samples - 1) / n_samples * np.sum((valid - avg_m) ** 2))
            print(f"  m_eff(t={t_idx + 1}): {avg_m:.4f} +/- {err_m:.4f}")


def exact_u1_plaquette(beta: float, n_plaquettes: int, n_max: int = 30) -> float:
    """<Re U_p> on a periodic 2D torus, from Z = sum_n I_n(beta)^N_p: unlike I1/I0, which
    is the infinite-volume limit, this includes the constraint that the total flux is an
    integer."""
    n = np.arange(-n_max, n_max + 1)
    i_n = iv(n, beta)
    d_i_n = 0.5 * (iv(n - 1, beta) + iv(n + 1, beta))
    # weights I_n^N_p, normalised by the n = 0 term to avoid overflow
    w = (i_n / i_n[n_max]) ** (n_plaquettes - 1)
    return float(np.sum(w * d_i_n) / np.sum(w * i_n))


def topological_charge(plaq_idx: torch.Tensor, u: torch.Tensor) -> float:
    """Q = sum_p arg(U_p) / 2pi of U(1) links, each angle in (-pi, pi]: the lattice flux
    1/2pi int F, an integer on the periodic torus."""
    u_p = u[plaq_idx][..., 0, 0]
    loop = u_p[:, 0]
    for i in range(1, u_p.shape[1]):
        loop = u_p[:, i] * loop
    return float(torch.angle(loop).sum() / (2 * torch.pi))


# The 2D chirality i gamma_1 gamma_2, not the 4D gamma_5: with only gamma_1, gamma_2 active
# the 4x4 spinor holds two 2D flavours of opposite 4D chirality, so gamma_5 cancels them.
_GAMMAS = get_gamma_matrices()[0].to(torch.complex128)
CHIRALITY_2D = (1j * _GAMMAS[0] @ _GAMMAS[1]).numpy()
