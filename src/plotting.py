import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def _smooth(data: list[float], window: int = 10) -> np.ndarray | list[float]:
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window) / window, mode='same')


def plot_sm_action_landscape(history: dict, save_path: str, smooth: bool = False) -> None:
    """Dual-axis view of the heterogeneous SM sector actions and the Higgs VEV."""
    epochs = np.arange(len(history['total']))
    sm = _smooth if smooth else (lambda d: d)

    fig, ax1 = plt.subplots(figsize=(12, 7))
    ax1.set_yscale('log')
    ax1.set_xlabel("Langevin Sampling Steps", fontsize=12)
    ax1.set_ylabel("Action Energy ($S$)", fontsize=12)

    ax1.plot(epochs, history['total'], 'k-', alpha=0.3, linewidth=1)
    ax1.plot(epochs, sm(history['total']), 'k-', linewidth=2, label='Total Action ($S_{tot}$)')
    ax1.plot(epochs, sm(history['su3']), 'r--', label='SU(3) Strong', alpha=0.8)
    ax1.plot(epochs, sm(history['su2']), 'g--', label='SU(2) Weak', alpha=0.8)
    ax1.plot(epochs, sm(history['u1']), 'b--', label='U(1) Hypercharge', alpha=0.8)
    ax1.plot(epochs, sm(history['higgs']), 'm-.', label='Higgs Sector', alpha=0.8)
    ax1.plot(epochs, sm(history['fermion']), 'c:', label='Fermion Action', linewidth=2)

    ax2 = ax1.twinx()
    ax2.set_ylabel(r"Higgs VEV $\langle \phi \rangle$", color='darkorange', fontsize=12)
    ax2.plot(epochs, history['vev'], color='orange', alpha=0.2)
    ax2.plot(epochs, sm(history['vev']), color='darkorange', linewidth=2.5,
             label='VEV (Order Parameter)')
    ax2.tick_params(axis='y', labelcolor='darkorange')

    plt.title("Heterogeneous Standard Model: Vacuum Equilibrium & Phase Transition")
    ax1.grid(True, which="both", ls="-", alpha=0.15)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right', frameon=True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_qcd_action_landscape(history: dict, save_path: str) -> None:
    """Per-sector action decomposition for the standalone vacuum finders."""
    epochs = range(len(history['total']))

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['total'], 'k-', linewidth=2, label='Total Action ($S_{tot}$)')
    plt.plot(epochs, history['gauge_su3'], 'r--', alpha=0.8, label='SU(3) Strong')
    plt.plot(epochs, history['gauge_su2'], 'g--', alpha=0.8, label='SU(2) Weak')
    plt.plot(epochs, history['gauge_u1'], 'b--', alpha=0.8, label='U(1) Hypercharge')
    plt.plot(epochs, history['higgs'], 'm-.', alpha=0.8, label=r'Higgs ($V(\phi)$)')
    plt.plot(epochs, history['fermion'], 'c:', linewidth=2,
             label=r'Fermion ($\overline{\psi} D \psi$)')

    plt.title("Vacuum Loss Landscape (Action Contributions over Time)")
    plt.xlabel("Cooling Steps")
    plt.ylabel("Action Energy")
    plt.yscale('log')
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_cooling_landscape(history: dict, save_path: str) -> None:
    """Action minimization and VEV condensation for the electroweak simulator."""
    epochs = range(len(history['total']))

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.set_xlabel('Cooling Steps (Optimizer Epochs)')
    ax1.set_ylabel('Euclidean Action $S$', color='tab:red')
    ax1.plot(epochs, history['total'], 'k-', label='Total Action', linewidth=2)
    ax1.plot(epochs, history['gauge'], 'r--', label='Gauge Action $S_W$', alpha=0.7)
    ax1.plot(epochs, history['higgs'], 'm-.', label='Higgs Action $S_H$', alpha=0.7)
    ax1.tick_params(axis='y', labelcolor='tab:red')
    ax1.set_yscale('log')
    ax1.legend(loc='upper left')

    ax2 = ax1.twinx()
    ax2.set_ylabel(r'Higgs VEV $\langle |\phi| \rangle$', color='tab:blue')
    ax2.plot(epochs, history['vev'], color='tab:blue', linewidth=2, label='Measured VEV')
    ax2.tick_params(axis='y', labelcolor='tab:blue')

    plt.title("Vacuum Search: Action Minimization and VEV Condensation")
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_sm_training_dynamics(history: dict, save_dir: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    axes[0].plot(history['kl_per_dof'], color='black')
    axes[0].set_title("Reverse KL per degree of freedom (up to log Z)")
    axes[0].set_xlabel("Epoch")

    axes[1].plot(history['ess_fraction'], color='#1F77B4', lw=2)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title(f"ESS / N (final: {history['ess_fraction'][-1]:.3f})")
    axes[1].set_xlabel("Epoch")

    axes[2].plot(history['vev'], color='#1F77B4', lw=2, label='reweighted')
    axes[2].plot(history['vev_raw'], color='gray', lw=1, ls='--', label='flow samples, unweighted')
    axes[2].set_title(f"Higgs |Φ| (reweighted, final: {history['vev'][-1]:.4f})")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(Path(save_dir) / "training_dynamics.png")
    plt.close(fig)


def plot_matter_spatial_distribution(out_dict: dict, L: int, dims: int, save_dir: str) -> None:
    species_to_plot = ['quark_left_g1', 'lepton_left_g1', 'higgs']
    fig, axes = plt.subplots(1, len(species_to_plot), figsize=(18, 5))

    for i, name in enumerate(species_to_plot):
        if name not in out_dict:
            continue
        phi = out_dict[name].detach().cpu()
        # field norm per site over every internal index: fermions also carry spin
        mag = phi.abs().pow(2).flatten(1).sum(1).sqrt()

        mag_nd = mag.view(*([L] * dims))
        # 2D cross-section of the 4D grid at z = t = L/2
        mag_map = mag_nd[:, :, L // 2, L // 2].numpy() if dims == 4 else mag_nd.numpy()

        im = axes[i].imshow(mag_map, cmap='magma', origin='lower')
        axes[i].set_title(f"Density: {name.replace('_', ' ').title()}")
        fig.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)

    plt.suptitle("Lattice Matter Field Configurations (2D Slice)", fontsize=16)
    plt.tight_layout()
    plt.savefig(Path(save_dir) / "matter_spatial.png")
    plt.close(fig)


def plot_gauge_topology(u_dict: dict, save_dir: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = {'su3': '#D62728', 'su2': '#1F77B4', 'u1': '#2CA02C'}

    for i, (group, u) in enumerate(u_dict.items()):
        u_cpu = u.detach().cpu()
        n_dim = u_cpu.shape[-1]
        traces = torch.real(torch.einsum('...ii->...', u_cpu)).numpy() / n_dim

        axes[i].hist(traces, bins=60, color=colors[group], alpha=0.7, edgecolor='black')
        axes[i].set_title(f"{group.upper()} Link Trace Distribution")
        axes[i].set_xlabel("Re[Tr(U)] / N")
        axes[i].set_xlim([-1.1, 1.1])
        axes[i].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(Path(save_dir) / "gauge_topology.png")
    plt.close(fig)


def plot_higgs_phase_map(out_dict: dict, L: int, dims: int, save_dir: str) -> None:
    if 'higgs' not in out_dict:
        return

    phi = out_dict['higgs'].detach().cpu()
    phase = torch.angle(phi[:, 0, 0])

    phase_nd = phase.view(*([L] * dims))
    phase_map = phase_nd[:, :, L // 2, L // 2].numpy() if dims == 4 else phase_nd.numpy()

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(phase_map, cmap='hsv', origin='lower', vmin=-np.pi, vmax=np.pi)
    ax.set_title("Higgs Field Phase Map (Symmetry Angle)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_ticks([-np.pi, 0, np.pi])
    cbar.set_ticklabels([r'$-\pi$', '0', r'$\pi$'])

    plt.savefig(Path(save_dir) / "higgs_phase.png")
    plt.close(fig)


def generate_sm_report(history: dict, out_dict: dict, u_dict: dict,
                       L: int, dims: int, epoch: int, folder: str = "plots") -> None:
    Path(folder).mkdir(exist_ok=True)
    plot_sm_training_dynamics(history, folder)
    plot_matter_spatial_distribution(out_dict, L, dims, folder)
    plot_gauge_topology(u_dict, folder)
    plot_higgs_phase_map(out_dict, L, dims, folder)
    print(f"--- Dashboard Updated at Epoch {epoch} ---")


# ---------------------------------------------------------------------------
# Exam figures: the style of ~/projects/tfim/src/core/plotting.py, so figures,
# slides and the summary share one palette (the deck's colours) and one look.
# Figures read only results/, never recompute.
# ---------------------------------------------------------------------------

INK = "#1B1F1C"
MUTED = "#6E7A70"
RULE = "#D3DCD5"
ACCENT = "#B4552F"
GRID = "#E8EDE9"

# summary: one column of a two-column A4 page; slides are 16:9
FIGSIZES = {
    "report": (3.3, 2.3),
    "report-wide": (6.9, 2.1),
    "slide": (9.0, 4.4),
}
_FONT_SIZES = {"report": 8.0, "report-wide": 8.0, "slide": 17.0}

# lattice size L from 8 to 64 on a log scale; light ends left out for contrast on white
_L_RANGE = (8, 64)
_L_SPAN = (0.05, 0.80)


def setup_style(kind: str = "report") -> None:
    import matplotlib as mpl
    size = _FONT_SIZES[kind]
    report = kind.startswith("report")
    mpl.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "font.size": size, "axes.titlesize": size, "axes.labelsize": size,
        "legend.fontsize": size * 0.85,
        "xtick.labelsize": size * 0.9, "ytick.labelsize": size * 0.9,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "lines.linewidth": 1.5 if report else 2.4,
        "lines.markersize": 4 if report else 7,
        "legend.frameon": False,
        # Computer Modern, to match the report set in New Computer Modern (TFIM d3-statics);
        # cmr10 has no unicode minus, so tick labels go through mathtext
        "mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"],
        "axes.formatter.use_mathtext": True,
        "pdf.fonttype": 42,
    })


def figure(kind: str = "report", nrows: int = 1, ncols: int = 1, **kwargs) -> tuple:
    setup_style(kind)
    kwargs.setdefault("figsize", FIGSIZES[kind])
    kwargs.setdefault("layout", "constrained")
    return plt.subplots(nrows, ncols, **kwargs)


def color_for_l(L: int) -> tuple:
    import matplotlib as mpl
    lo, hi = (np.log2(v) for v in _L_RANGE)
    t = min(max((np.log2(L) - lo) / (hi - lo), 0.0), 1.0)
    return mpl.colormaps["viridis"](_L_SPAN[0] + t * (_L_SPAN[1] - _L_SPAN[0]))


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.02, 1.02, f"({label})", transform=ax.transAxes, ha="right", va="bottom",
            fontweight="bold")


def plot_cg_cost(results_dir: Path, plots_dir: Path, kind: str = "report") -> Path:
    """Row 4: CG iterations and cond(D^dag D) against m0, median and range over
    the configurations of each volume (benchmarks/cg_cost.py)."""
    data = np.load(results_dir / "cg_cost.npz")
    fig, (ax_it, ax_k) = figure("report-wide" if kind == "report" else kind, 1, 2)
    for L in np.unique(data["L"]):
        color = color_for_l(int(L))
        sel = data["L"] == L
        masses = np.unique(data["m0"][sel])[::-1]
        for ax, key in ((ax_it, "iterations"), (ax_k, "condition")):
            per_m = [data[key][sel & (data["m0"] == m)] for m in masses]
            if np.isnan(per_m[0]).all():
                continue
            med = np.array([np.median(v) for v in per_m])
            lo = np.array([v.min() for v in per_m])
            hi = np.array([v.max() for v in per_m])
            ax.fill_between(masses, lo, hi, color=color, alpha=0.18, lw=0)
            ax.plot(masses, med, "o-", color=color, label=f"$L = {int(L)}$")
    ax_it.set_xlabel(r"bare mass $m_0$")
    ax_it.set_ylabel("CG iterations to $10^{-8}$")
    ax_k.set_xlabel(r"bare mass $m_0$")
    ax_k.set_ylabel(r"cond$(D^\dagger D)$")
    ax_k.set_yscale("log")
    for ax in (ax_it, ax_k):
        ax.invert_xaxis()
    ax_it.legend()
    ax_k.legend()
    panel_label(ax_it, "a")
    panel_label(ax_k, "b")
    plots_dir.mkdir(exist_ok=True)
    out = plots_dir / ("cg_cost.pdf" if kind == "report" else "cg_cost_slide.pdf")
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_learned_preconditioner(results_dir: Path, plots_dir: Path, kind: str = "report") -> Path:
    """Rows 5-7: (a) iterations against m0, CG dashed and the learned M solid, median over
    the test configurations; (b) the gain at the lightest mass in the training gauge (solid)
    and after a gauge rotation (hatched): transport network, plain CNN, CNN in the axial
    gauge; (c) the gain against L, trained at L = 8 only
    (benchmarks/learned_preconditioner.py)."""
    data = np.load(results_dir / "learned_preconditioner.npz")
    fig, (ax_it, ax_rot, ax_l) = figure("report-wide" if kind == "report" else kind, 1, 3)
    volumes = np.unique(data["L"]).astype(int)
    masses = np.unique(data["m0"])[::-1]
    light = masses[-1]

    def iters(L: int, m0: float, solver: int, rotated: int = 0) -> np.ndarray:
        sel = ((data["L"] == L) & (data["m0"] == m0) & (data["solver"] == solver)
               & (data["rotated"] == rotated))
        return data["iterations"][sel]

    def gain(L: int, m0: float, solver: int, rotated: int = 0) -> tuple[float, float]:
        ratio = iters(L, m0, 0, rotated) / iters(L, m0, solver, rotated)
        return ratio.mean(), ratio.std(ddof=1) / np.sqrt(len(ratio))

    for L in volumes:
        color = color_for_l(L)
        ax_it.plot(masses, [np.median(iters(L, m, 0)) for m in masses], "o--", color=color,
                   alpha=0.6, mfc="none")
        ax_it.plot(masses, [np.median(iters(L, m, 1)) for m in masses], "o-", color=color,
                   label=f"$L = {L}$")
    ax_it.set_xlabel(r"bare mass $m_0$")
    ax_it.set_ylabel("iterations to $10^{-8}$")
    ax_it.invert_xaxis()
    ax_it.legend(title="dashed: CG")

    # solid: the gauge each model was trained in; hatched: after a random gauge rotation
    width, group = 0.3, 2.2
    models = ((1, "equivariant", ACCENT), (2, "plain CNN", MUTED), (3, "CNN, axial gauge", INK))
    for k, (solver, name, color) in enumerate(models):
        for j, L in enumerate(volumes):
            for rotated, hatch in ((0, None), (1, "///")):
                g, e = gain(L, light, solver, rotated)
                x = j * group + k * 2 * width + rotated * width
                ax_rot.bar(x, g, width, yerr=e, color=color if not rotated else "none",
                           edgecolor=color, hatch=hatch, lw=1,
                           label=name if j == 0 and not rotated else None)
    ax_rot.axhline(1.0, color=INK, lw=0.8)
    ax_rot.set_xticks([j * group + 2.5 * width for j in range(len(volumes))],
                      [f"$L = {L}$" for L in volumes])
    ax_rot.set_ylabel(f"gain over CG at $m_0 = {light:g}$")
    # headroom above the tallest bar keeps the legend off the bars
    ax_rot.set_ylim(0, 1.7 * ax_rot.get_ylim()[1])
    ax_rot.legend(loc="upper left")
    ax_rot.grid(axis="x", visible=False)

    ends = []
    for m0 in masses:
        shade = 0.25 + 0.75 * (masses[0] - m0) / (masses[0] - masses[-1])
        g = np.array([gain(L, m0, 1) for L in volumes])
        ax_l.errorbar(volumes, g[:, 0], g[:, 1], fmt="o-", color=ACCENT, alpha=shade)
        ends.append((g[-1, 0], m0, shade))
    # labelled at the line's end, since a legend has nowhere to go that misses the data;
    # lines that end close together get their labels pushed apart
    ends.sort()
    gap = 0.11 * (max(e[0] for e in ends) - min(e[0] for e in ends) or 1.0)
    placed = []
    for y, m0, shade in ends:
        y_text = max(y, placed[-1] + gap) if placed else y
        placed.append(y_text)
        ax_l.annotate(f"${m0:g}$", (volumes[-1], y), xytext=(6, y_text),
                      textcoords=("offset points", "data"), va="center", color=ACCENT,
                      alpha=shade)
    ax_l.set_xscale("log", base=2)
    ax_l.set_xticks(volumes, [str(L) for L in volumes])
    ax_l.set_xlabel("lattice size $L$")
    ax_l.set_ylabel("gain over CG")
    ax_l.set_xlim(volumes[0] / 1.25, volumes[-1] * 1.9)
    bottom, top = ax_l.get_ylim()
    ax_l.set_ylim(bottom, top + 0.12 * (top - bottom))
    ax_l.annotate("$m_0$", (volumes[-1], ax_l.get_ylim()[1]), xytext=(6, 0),
                  textcoords="offset points", va="top", color=MUTED)
    for ax, tag in ((ax_it, "a"), (ax_rot, "b"), (ax_l, "c")):
        panel_label(ax, tag)
    plots_dir.mkdir(exist_ok=True)
    out = plots_dir / ("learned_preconditioner.pdf" if kind == "report"
                       else "learned_preconditioner_slide.pdf")
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_qcd_observables(results_dir: Path, plots_dir: Path, kind: str = "report") -> Path:
    """Quenched 2D SU(3): (a) the static potential at T = 2 against the exact area law
    V(R) = -ln<P> R; (b) the cosh effective mass of the pion at each bare mass, with its
    plateau; (c) m_pi^2 and the PCAC quark mass against m0 with the accepted correlated fits
    over the lightest masses, which both vanish near m_c, and the July straight line through
    every m_pi^2 (benchmarks/qcd_observables.py)."""
    q = json.loads((results_dir / "qcd_observables.json").read_text())
    fig, (ax_v, ax_m, ax_g) = figure("report-wide" if kind == "report" else kind, 1, 3)

    loops = q["minus_log_w"]
    area = np.array([int(k[0]) * int(k[2]) for k in loops])
    v = np.array(list(loops.values()))
    sigma = q["sigma_area_law"][0]
    grid = np.linspace(0, 4.4, 50)
    ax_v.plot(grid, sigma * grid, "--", color=MUTED,
              label=r"area law $-A \ln\langle P\rangle$")
    ax_v.errorbar(area, v[:, 0], v[:, 1], fmt="o", color=ACCENT,
                  label=r"$-\ln W(R, T)$")
    ax_v.set_xlabel("loop area $A = R T$")
    ax_v.set_ylabel(r"$-\ln W$")
    ax_v.set_xlim(0, 4.5)
    ax_v.set_ylim(0, None)
    ax_v.legend(loc="upper left")

    masses = q["masses"]
    t_min, t_max = q["plateau"]
    ends = []
    for m0 in masses:
        r = q["pion"][f"{m0:+.2f}"]
        shade = 0.25 + 0.75 * (masses[0] - m0) / (masses[0] - masses[-1])
        eff = np.array(r["m_eff"])
        t = np.arange(1, len(eff) + 1)
        keep = t <= t_max
        ax_m.errorbar(t[keep], eff[keep, 0], eff[keep, 1], fmt="o", ms=3, color=ACCENT,
                      alpha=shade)
        ax_m.hlines(r["m_pi"], t_min, t_max, color=ACCENT, alpha=shade, lw=1.5)
        ends.append((r["m_pi"], m0, shade))
    ends.sort()
    gap = 0.09 * (ends[-1][0] - ends[0][0])
    placed = []
    for y, m0, shade in ends:
        y_text = max(y, placed[-1] + gap) if placed else y
        placed.append(y_text)
        ax_m.annotate(f"${m0:g}$", (t_max, y), xytext=(14, y_text),
                      textcoords=("offset points", "data"), va="center", color=ACCENT,
                      alpha=shade)
    ax_m.set_xlim(None, t_max + 2.2)
    ax_m.set_xlabel("$t$")
    ax_m.set_ylabel(r"$m_\mathrm{eff}(t)$")

    rows = [q["pion"][f"{m0:+.2f}"] for m0 in masses]
    m_pi = np.array([r["m_pi"] for r in rows])
    err = np.array([r["err"] for r in rows])
    pcac = np.array([[r["m_pcac"], r["m_pcac_err"]] for r in rows])
    m_c = q["critical_mass"]["all"]["value"]
    line = np.polyfit(masses, m_pi ** 2, 1)
    grid = np.linspace(-line[1] / line[0], max(masses) + 0.02, 80)
    ax_g.plot(grid, np.polyval(line, grid), "--", color=MUTED, lw=1,
              label="straight line (July)")
    for name in q["critical_mass"]["all"]["fits"]:
        f = q["fits"][f"t{t_min}.{name}"]
        grid = np.linspace(f["m_c"][0], max(f["masses"]), 50)
        ax_g.plot(grid, np.polyval(f["coef"], grid), "-", lw=1,
                  color=INK if name.startswith("pcac") else ACCENT)
    ax_g.errorbar(masses, m_pi ** 2, 2 * m_pi * err, fmt="o", ms=3.5, color=ACCENT,
                  label=r"$m_\pi^2$")
    ax_g.errorbar(masses, pcac[:, 0], pcac[:, 1], fmt="s", ms=3, color=INK,
                  label=r"$m_\mathrm{PCAC}$")
    ax_g.axhline(0, color=MUTED, lw=0.6)
    ax_g.axvline(m_c, color=MUTED, lw=0.8, ls=":")
    ax_g.annotate("$m_c$", (m_c, 0), xytext=(3, -12), textcoords="offset points",
                  color=MUTED)
    ax_g.set_xlabel(r"bare mass $m_0$")
    ax_g.set_ylabel("lattice units")
    ax_g.legend(loc="upper left")
    for ax, tag in ((ax_v, "a"), (ax_m, "b"), (ax_g, "c")):
        panel_label(ax, tag)
    plots_dir.mkdir(exist_ok=True)
    out = plots_dir / ("qcd_observables.pdf" if kind == "report" else "qcd_observables_slide.pdf")
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_schwinger(results_dir: Path, plots_dir: Path, kind: str = "report") -> Path:
    """The dynamical two-flavour Schwinger model (benchmarks/schwinger_dynamical.py):
    (a) the plaquette along twin chains from one state and seed, with and without the
    learned preconditioner; (b) CG iterations per trajectory with and without it, at every
    bare mass; (c) the pion mass against the PCAC quark mass, with the fitted power law and
    the m^(2/3) law for the range of theoretical coefficients."""
    s = json.loads((results_dir / "schwinger_dynamical.json").read_text())
    fig, (ax_t, ax_i, ax_p) = figure("report-wide" if kind == "report" else kind, 1, 3)
    rows = s["ensembles"]

    lightest = min(rows, key=lambda r: r["m0"])
    twin = lightest["twin"]
    n = np.arange(1, len(twin["plain"]["plaquette"]) + 1)
    ax_t.plot(n, twin["plain"]["plaquette"], "-", color=MUTED, lw=2.5, alpha=0.6,
              label="CG")
    ax_t.plot(n, twin["learned"]["plaquette"], "o", ms=2.5, color=ACCENT,
              label="learned $M$")
    ax_t.set_xlabel("trajectory")
    ax_t.set_ylabel(r"$\langle P \rangle$")
    # headroom above the traces for the legend, which the data would otherwise cover
    low, high = ax_t.get_ylim()
    ax_t.set_ylim(low, high + 0.45 * (high - low))
    ax_t.legend(loc="upper center", ncol=2, handlelength=1.2, columnspacing=0.8,
                title=rf"$m_0 = {lightest['m0']:g}$")

    m0 = np.array([r["m0"] for r in rows])
    plain = np.array([np.mean(r["twin"]["plain"]["iterations"]) for r in rows])
    learned = np.array([np.mean(r["twin"]["learned"]["iterations"]) for r in rows])
    ax_i.plot(m0, plain, "o-", color=MUTED, label="CG")
    ax_i.plot(m0, learned, "o-", color=ACCENT, label="learned $M$")
    ax_i.set_yscale("log")
    ax_i.set_xlabel(r"bare mass $m_0$")
    ax_i.set_ylabel("CG iterations per trajectory")
    ax_i.legend(loc="center right")  # between the two curves, which fill top and bottom

    good = [r for r in rows if r["m_pcac"][0] > 0]
    mq = np.array([r["m_pcac"][0] for r in good])
    mq_err = np.array([r["m_pcac"][1] for r in good])
    mp = np.array([r["m_pi"][0] for r in good])
    mp_err = np.array([r["m_pi"][1] for r in good])
    e = 1 / np.sqrt(s["beta"])
    grid = np.geomspace(mq.min() * 0.7, mq.max() * 1.4, 50)
    coefs = s["power_law"]["theory_coefficients"].values()
    ax_p.fill_between(grid, min(coefs) * grid ** (2 / 3) * e ** (1 / 3),
                      max(coefs) * grid ** (2 / 3) * e ** (1 / 3), color=RULE,
                      label=r"theory, $m^{2/3}$")
    p_fit = s["power_law"]["exponent"][0]
    anchor = np.exp(np.mean(np.log(mp) - p_fit * np.log(mq)))
    ax_p.plot(grid, anchor * grid ** p_fit, "--", color=INK, lw=1,
              label=rf"fit, $p = {p_fit:.2f}$")
    ax_p.errorbar(mq, mp, mp_err, mq_err, fmt="o", color=ACCENT, label=r"$m_\pi$")
    ax_p.set_xscale("log")
    ax_p.set_yscale("log")
    # the data span less than a decade, where log axes label every minor tick and overlap
    for axis, ticks in ((ax_p.xaxis, (0.05, 0.1, 0.2)), (ax_p.yaxis, (0.2, 0.3, 0.5))):
        axis.set_major_locator(plt.FixedLocator(ticks))
        axis.set_major_formatter(plt.FixedFormatter([f"{x:g}" for x in ticks]))
        axis.set_minor_formatter(plt.NullFormatter())
    ax_p.set_xlabel(r"quark mass $m_\mathrm{PCAC}$")
    ax_p.set_ylabel(r"$m_\pi$")
    ax_p.legend(loc="upper left", handlelength=1.2)  # the data rise left to right
    for ax, tag in ((ax_t, "a"), (ax_i, "b"), (ax_p, "c")):
        panel_label(ax, tag)
    plots_dir.mkdir(exist_ok=True)
    out = plots_dir / ("schwinger.pdf" if kind == "report" else "schwinger_slide.pdf")
    fig.savefig(out)
    plt.close(fig)
    return out
