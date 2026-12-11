"""One visual language for every exam figure: the summary, the slides and the notebook.

Modelled on ~/projects/tfim/src/core/plotting.py, so the two projects' reports share a look.
The colours are the deck's (report/slides_conf.typ), so a figure sits on a slide without
clashing. Every figure follows the same grammar:

    plain CG, the baseline          dashed line, hollow markers     `plot_cg`
    preconditioned CG, learned M    solid line, filled markers      `plot_learned`
    exact value, theory, discarded  dashed muted line               `plot_reference`
    a fit                           thin solid line                 `plot_fit`
    zero, one, m_c                  thin muted line                 `mark_reference`

Colour encodes the lattice size L through `color_for_l`, the same L the same colour in every
figure and in the video; the bare mass m0 is encoded by opacity through `shade_for_mass`,
light for the heaviest quark and full for the lightest. Error bars are one standard error.

Figures read results/ only and never recompute: benchmarks/exam_pipeline.py --figures
draws every one of them from the cached results. Each is drawn twice, for the report and
for the slides (`figure_name`), and saved as PDF for Typst and PNG for review
(`contact_sheet`).
"""
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

PLOTS_DIR = Path(__file__).resolve().parent.parent / "plots"

INK = "#1B1F1C"
MUTED = "#6E7A70"
RULE = "#D3DCD5"
ACCENT = "#B4552F"
# lighter than RULE, so reference lines stand out from the grid
GRID = "#E8EDE9"

# colorblind-safe cycle harmonised with the deck (teal, terracotta, sage, violet, ochre, slate)
_CYCLE = ["#24747A", "#B4552F", "#3B6E4C", "#7C5295", "#C48B22", "#4C72B0"]

# lattice size L from 8 to 64 on a log scale; the light ends of viridis are left out so the
# extremes stay readable on white. video/style.py copies the resulting colours.
_L_RANGE = (8, 64)
_L_CMAP = mpl.colormaps["viridis"]
_L_SPAN = (0.05, 0.80)

Kind = Literal["report", "report-wide", "slide"]

# width x height in inches: one column of the two-column A4 summary, its full width, and a
# 16:9 slide; the summary and the deck are laid out around these
FIGSIZES: dict[Kind, tuple[float, float]] = {
    "report": (3.3, 2.3),
    "report-wide": (6.9, 2.1),
    "slide": (9.0, 4.4),
}
_FONT_SIZES: dict[Kind, float] = {"report": 8.0, "report-wide": 8.0, "slide": 17.0}
# (line width, marker size)
_LINE_STYLE: dict[Kind, tuple[float, float]] = {
    "report": (1.5, 4.0),
    "report-wide": (1.5, 4.0),
    "slide": (2.4, 7.0),
}


def setup_style(kind: Kind = "report") -> None:
    """Apply the project-wide matplotlib style for a figure of the given kind."""
    size = _FONT_SIZES[kind]
    linewidth, markersize = _LINE_STYLE[kind]
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "font.size": size,
        "axes.titlesize": size,
        "axes.labelsize": size,
        "legend.fontsize": size * 0.85,
        "xtick.labelsize": size * 0.9,
        "ytick.labelsize": size * 0.9,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.9,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linestyle": ":",
        "grid.alpha": 0.75,
        "grid.linewidth": 0.6,
        "axes.prop_cycle": mpl.cycler(color=_CYCLE),
        "lines.linewidth": linewidth,
        "lines.markersize": markersize,
        # a white box only where a legend crosses data; invisible elsewhere
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.framealpha": 0.88,
        "legend.edgecolor": "none",
        # Computer Modern, to match the summary set in New Computer Modern; cmr10 has no
        # unicode minus, so tick labels go through mathtext
        "mathtext.fontset": "cm",
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "axes.formatter.use_mathtext": True,
        "pdf.fonttype": 42,
    })


def figure(kind: Kind = "report", nrows: int = 1, ncols: int = 1,
           **kwargs) -> tuple[Figure, Axes | np.ndarray]:
    """A styled figure sized for its medium; extra kwargs go to `plt.subplots`."""
    setup_style(kind)
    kwargs.setdefault("figsize", FIGSIZES[kind])
    kwargs.setdefault("layout", "constrained")
    return plt.subplots(nrows, ncols, **kwargs)


def wide(kind: Kind) -> Kind:
    """The medium of a multi-panel figure: the full text width in the report."""
    return "report-wide" if kind == "report" else kind


def figure_name(base: str, kind: Kind) -> str:
    """`base` for the report's figure, `base_slide` for the slide version of the same one."""
    return base if kind.startswith("report") else f"{base}_slide"


def color_for_l(lattice_size: int) -> str:
    """Colour for lattice size L: a fixed function of L, so it matches across figures."""
    lo, hi = (math.log2(v) for v in _L_RANGE)
    t = min(max((math.log2(lattice_size) - lo) / (hi - lo), 0.0), 1.0)
    return mpl.colors.to_hex(_L_CMAP(_L_SPAN[0] + t * (_L_SPAN[1] - _L_SPAN[0])))


def shade_for_mass(m0: float, masses: Sequence[float]) -> float:
    """Opacity for bare mass m0 among `masses`: 0.25 for the heaviest, 1 for the lightest,
    so the curves darken toward the critical mass."""
    heavy, light = max(masses), min(masses)
    if heavy == light:
        return 1.0
    return 0.25 + 0.75 * (heavy - m0) / (heavy - light)


def plot_cg(ax: Axes, x, y, **kwargs) -> None:
    kwargs.setdefault("color", MUTED)
    ax.plot(x, y, "o--", mfc="none", **kwargs)


def plot_learned(ax: Axes, x, y, **kwargs) -> None:
    kwargs.setdefault("color", ACCENT)
    ax.plot(x, y, "o-", **kwargs)


def plot_reference(ax: Axes, x, y, **kwargs) -> None:
    kwargs.setdefault("color", MUTED)
    kwargs.setdefault("lw", 1.2)
    ax.plot(x, y, "--", **kwargs)


def plot_fit(ax: Axes, x, y, **kwargs) -> None:
    kwargs.setdefault("color", INK)
    kwargs.setdefault("lw", 1.0)
    ax.plot(x, y, "-", **kwargs)


def mark_reference(ax: Axes, *, x: float | None = None, y: float | None = None,
                   **kwargs) -> None:
    """A thin muted line across the axes at x (vertical) or y (horizontal)."""
    kwargs.setdefault("color", MUTED)
    kwargs.setdefault("lw", 0.8)
    kwargs.setdefault("zorder", 1)
    if x is not None:
        ax.axvline(x, **kwargs)
    if y is not None:
        ax.axhline(y, **kwargs)


def label_panels(axes: Sequence[Axes] | np.ndarray) -> None:
    """Label panels (a), (b), ... in the top-left corner, outside the data."""
    for k, ax in enumerate(np.ravel(axes)):
        ax.text(-0.02, 1.02, f"({chr(ord('a') + k)})", transform=ax.transAxes, ha="right",
                va="bottom", fontweight="bold")


def label_line_ends(ax: Axes, x: float, ends: Sequence[tuple[float, str, float]], *,
                    dx: float = 6.0, gap: float = 0.11, color: str = ACCENT) -> list[float]:
    """Label each line at its right end x (data units), dx points to the right: `ends` are
    (y, text, alpha). A legend has nowhere to go that misses the data; labels closer than
    `gap` times their spread are pushed apart upwards. Returns the label heights."""
    ends = sorted(ends)
    spread = (ends[-1][0] - ends[0][0]) or 1.0
    placed: list[float] = []
    for y, text, alpha in ends:
        y_text = max(y, placed[-1] + gap * spread) if placed else y
        placed.append(y_text)
        ax.annotate(text, (x, y), xytext=(dx, y_text), textcoords=("offset points", "data"),
                    va="center", color=color, alpha=alpha)
    return placed


def save_fig(fig: Figure, name: str, kind: Kind, out_dir: Path = PLOTS_DIR) -> Path:
    """Save `fig` as `<out_dir>/<figure_name>.pdf` (for Typst) and `.png` (for review), close
    it and return the PDF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = figure_name(name, kind)
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png")
    plt.close(fig)
    return out_dir / f"{stem}.pdf"


def contact_sheet(paths: Sequence[Path], out_path: Path, *, columns: int = 2) -> Path:
    """Every figure on one page, titled by file name: the review tool for consistency."""
    import matplotlib.image as mpimg

    rows = max(1, math.ceil(len(paths) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(6.0 * columns, 2.4 * rows),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, path in zip(axes.ravel(), paths, strict=False):
        ax.imshow(mpimg.imread(path))
        # cmr10 has no underscore: file names in a sans font
        ax.set_title(path.stem, fontsize=9, color=INK, fontfamily="DejaVu Sans")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    # the whole page, not cropped to its content: one cell per figure, a fixed grid
    with mpl.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# The exam figures. Each reads one benchmark's cached results.
# ---------------------------------------------------------------------------

def plot_plaquette_scan(results_dir: Path, plots_dir: Path = PLOTS_DIR,
                        kind: Kind = "report") -> Path:
    """The sampler against exact results (benchmarks/hmc_plaquette_scan.py): (a) the 2D U(1)
    plaquette against beta with the exact finite-volume value, (b) the pulls, (c) 3D SU(2)
    against the strong-coupling I_2/I_1, valid at small beta."""
    from scipy.special import iv

    from src.measure import exact_u1_plaquette

    s = json.loads((results_dir / "hmc_plaquette_scan.json").read_text())
    fig, (ax_u, ax_pull, ax_s) = figure(wide(kind), 1, 3)
    u1 = s["u1"]["points"]
    beta = np.array([p["beta"] for p in u1])
    grid = np.linspace(0.05, beta.max() * 1.07, 120)
    n_plaq = s["u1"]["shape"][0] * s["u1"]["shape"][1]
    plot_reference(ax_u, grid, [exact_u1_plaquette(b, n_plaq) for b in grid], color=INK,
                   label=rf"exact, ${s['u1']['shape'][0]}^2$ torus")
    ax_u.errorbar(beta, [p["mean"] for p in u1], [p["err"] for p in u1], fmt="o",
                  color=ACCENT, label="HMC")
    ax_u.set_xlabel(r"$\beta$")
    ax_u.set_ylabel(r"$\langle \mathrm{Re}\, U_p \rangle$")
    ax_u.legend(loc="lower right")

    pulls = np.array([p["pull"] for p in u1])
    ax_pull.fill_between([0, beta.max() * 1.07], -1, 1, color=RULE, alpha=0.6, lw=0)
    mark_reference(ax_pull, y=0)
    ax_pull.plot(beta, pulls, "o", color=ACCENT)
    ax_pull.set_xlim(0, beta.max() * 1.07)
    ax_pull.set_ylim(-3.5, 3.5)
    ax_pull.set_xlabel(r"$\beta$")
    ax_pull.set_ylabel(r"pull, $(P - P_\mathrm{exact}) / \sigma$")
    ax_pull.annotate(rf"$\chi^2 = {np.sum(pulls ** 2):.1f}$ for {len(pulls)}", (0.97, 0.06),
                     xycoords="axes fraction", ha="right", color=MUTED)

    su2 = s["su2"]["points"]
    beta2 = np.array([p["beta"] for p in su2])
    grid2 = np.linspace(0.05, beta2.max() * 1.05, 120)
    plot_reference(ax_s, grid2, iv(2, grid2) / iv(1, grid2),
                   label=r"strong coupling $I_2 / I_1$")
    ax_s.errorbar(beta2, [p["mean"] for p in su2], [p["err"] for p in su2], fmt="o",
                  color=ACCENT, label="HMC")
    ax_s.set_ylim(0, 1)
    ax_s.set_xlabel(r"$\beta$")
    ax_s.set_ylabel(r"$\langle \mathrm{Re\,tr}\, U_p / 2 \rangle$")
    ax_s.legend(loc="lower right")
    label_panels((ax_u, ax_pull, ax_s))
    return save_fig(fig, "hmc_plaquette_scan", kind, plots_dir)


def plot_cg_cost(results_dir: Path, plots_dir: Path = PLOTS_DIR, kind: Kind = "report") -> Path:
    """Row 4: CG iterations and cond(D^dag D) against m0, median and range over the
    configurations of each volume (benchmarks/cg_cost.py)."""
    data = np.load(results_dir / "cg_cost.npz")
    fig, (ax_it, ax_k) = figure(wide(kind), 1, 2)
    for L in np.unique(data["L"]):
        color = color_for_l(int(L))
        sel = data["L"] == L
        masses = np.unique(data["m0"][sel])[::-1]
        for ax, key in ((ax_it, "iterations"), (ax_k, "condition")):
            per_m = [data[key][sel & (data["m0"] == m)] for m in masses]
            if np.isnan(per_m[0]).all():
                continue
            ax.fill_between(masses, [v.min() for v in per_m], [v.max() for v in per_m],
                            color=color, alpha=0.18, lw=0)
            # only CG here, nothing to contrast it with: solid lines, one per L
            ax.plot(masses, [np.median(v) for v in per_m], "o-", color=color,
                    label=f"$L = {int(L)}$")
    ax_it.set_ylabel("CG iterations to $10^{-8}$")
    ax_k.set_ylabel(r"cond$(D^\dagger D)$")
    ax_k.set_yscale("log")
    for ax in (ax_it, ax_k):
        ax.set_xlabel(r"bare mass $m_0$")
        ax.invert_xaxis()
        ax.legend()
    label_panels((ax_it, ax_k))
    return save_fig(fig, "cg_cost", kind, plots_dir)


def plot_learned_preconditioner(results_dir: Path, plots_dir: Path = PLOTS_DIR,
                                kind: Kind = "report") -> Path:
    """Rows 5-7: (a) iterations against m0, CG dashed and the learned M solid, median over
    the test configurations; (b) the gain at the lightest mass in the training gauge (solid)
    and after a gauge rotation (hatched): transport network, plain CNN, CNN in the axial
    gauge; (c) the gain against L, trained at L = 8 only
    (benchmarks/learned_preconditioner.py)."""
    data = np.load(results_dir / "learned_preconditioner.npz")
    fig, (ax_it, ax_rot, ax_l) = figure(wide(kind), 1, 3)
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
        plot_cg(ax_it, masses, [np.median(iters(L, m, 0)) for m in masses], color=color,
                alpha=0.6)
        plot_learned(ax_it, masses, [np.median(iters(L, m, 1)) for m in masses], color=color,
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
    mark_reference(ax_rot, y=1.0, color=INK)
    ax_rot.set_xticks([j * group + 2.5 * width for j in range(len(volumes))],
                      [f"$L = {L}$" for L in volumes])
    ax_rot.set_ylabel(f"gain over CG at $m_0 = {light:g}$")
    # headroom above the tallest bar keeps the legend off the bars
    ax_rot.set_ylim(0, 1.7 * ax_rot.get_ylim()[1])
    ax_rot.legend(loc="upper left")
    ax_rot.grid(axis="x", visible=False)

    ends = []
    for m0 in masses:
        shade = shade_for_mass(m0, masses)
        g = np.array([gain(L, m0, 1) for L in volumes])
        ax_l.errorbar(volumes, g[:, 0], g[:, 1], fmt="o-", color=ACCENT, alpha=shade)
        ends.append((g[-1, 0], f"${m0:g}$", shade))
    label_line_ends(ax_l, volumes[-1], ends)
    ax_l.set_xscale("log", base=2)
    ax_l.set_xticks(volumes, [str(L) for L in volumes])
    ax_l.set_xlabel("lattice size $L$")
    ax_l.set_ylabel("gain over CG")
    ax_l.set_xlim(volumes[0] / 1.25, volumes[-1] * 1.9)
    bottom, top = ax_l.get_ylim()
    ax_l.set_ylim(bottom, top + 0.12 * (top - bottom))
    ax_l.annotate("$m_0$", (volumes[-1], ax_l.get_ylim()[1]), xytext=(6, 0),
                  textcoords="offset points", va="top", color=MUTED)
    label_panels((ax_it, ax_rot, ax_l))
    return save_fig(fig, "learned_preconditioner", kind, plots_dir)


def plot_qcd_observables(results_dir: Path, plots_dir: Path = PLOTS_DIR,
                         kind: Kind = "report") -> Path:
    """Quenched 2D SU(3): (a) -ln W of the Wilson loops against their area, with the exact
    area law; (b) the cosh effective mass of the pion at each bare mass, with its plateau;
    (c) m_pi^2 and the PCAC quark mass against m0 with the accepted correlated fits over the
    lightest masses, which both vanish near m_c, and the July straight line through every
    m_pi^2 (benchmarks/qcd_observables.py)."""
    q = json.loads((results_dir / "qcd_observables.json").read_text())
    fig, (ax_v, ax_m, ax_g) = figure(wide(kind), 1, 3)

    loops = q["minus_log_w"]
    area = np.array([int(k[0]) * int(k[2]) for k in loops])
    v = np.array(list(loops.values()))
    grid = np.linspace(0, 4.4, 50)
    plot_reference(ax_v, grid, q["sigma_area_law"][0] * grid,
                   label=r"area law $-A \ln\langle P\rangle$")
    ax_v.errorbar(area, v[:, 0], v[:, 1], fmt="o", color=ACCENT, label=r"$-\ln W(R, T)$")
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
        shade = shade_for_mass(m0, masses)
        eff = np.array(r["m_eff"])
        t = np.arange(1, len(eff) + 1)
        keep = t <= t_max
        ax_m.errorbar(t[keep], eff[keep, 0], eff[keep, 1], fmt="o", ms=3, color=ACCENT,
                      alpha=shade)
        ax_m.hlines(r["m_pi"], t_min, t_max, color=ACCENT, alpha=shade, lw=1.5)
        ends.append((r["m_pi"], f"${m0:g}$", shade))
    label_line_ends(ax_m, t_max, ends, dx=14, gap=0.09)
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
    plot_reference(ax_g, grid, np.polyval(line, grid), lw=1, label="straight line (July)")
    for name in q["critical_mass"]["all"]["fits"]:
        f = q["fits"][f"t{t_min}.{name}"]
        grid = np.linspace(f["m_c"][0], max(f["masses"]), 50)
        plot_fit(ax_g, grid, np.polyval(f["coef"], grid),
                 color=INK if name.startswith("pcac") else ACCENT)
    ax_g.errorbar(masses, m_pi ** 2, 2 * m_pi * err, fmt="o", ms=3.5, color=ACCENT,
                  label=r"$m_\pi^2$")
    ax_g.errorbar(masses, pcac[:, 0], pcac[:, 1], fmt="s", ms=3, color=INK,
                  label=r"$m_\mathrm{PCAC}$")
    mark_reference(ax_g, y=0, lw=0.6)
    mark_reference(ax_g, x=m_c, ls=":")
    ax_g.annotate("$m_c$", (m_c, 0), xytext=(3, -12), textcoords="offset points", color=MUTED)
    ax_g.set_xlabel(r"bare mass $m_0$")
    ax_g.set_ylabel("lattice units")
    ax_g.legend(loc="upper left")
    label_panels((ax_v, ax_m, ax_g))
    return save_fig(fig, "qcd_observables", kind, plots_dir)


def plot_schwinger(results_dir: Path, plots_dir: Path = PLOTS_DIR, kind: Kind = "report") -> Path:
    """The dynamical two-flavour Schwinger model (benchmarks/schwinger_dynamical.py):
    (a) the plaquette along twin chains from one state and seed, with and without the
    learned preconditioner; (b) CG iterations per trajectory with and without it, at every
    bare mass; (c) the pion mass against the PCAC quark mass, with the fitted power law and
    the m^(2/3) law for the range of theoretical coefficients."""
    s = json.loads((results_dir / "schwinger_dynamical.json").read_text())
    fig, (ax_t, ax_i, ax_p) = figure(wide(kind), 1, 3)
    rows = s["ensembles"]

    lightest = min(rows, key=lambda r: r["m0"])
    twin = lightest["twin"]
    n = np.arange(1, len(twin["plain"]["plaquette"]) + 1)
    # CG drawn wide and pale under the learned chain's points: the two coincide
    ax_t.plot(n, twin["plain"]["plaquette"], "-", color=MUTED, lw=2.5, alpha=0.6, label="CG")
    ax_t.plot(n, twin["learned"]["plaquette"], "o", ms=2.5, color=ACCENT, label="learned $M$")
    ax_t.set_xlabel("trajectory")
    ax_t.set_ylabel(r"$\langle P \rangle$")
    # headroom above the traces for the legend, which the data would otherwise cover
    low, high = ax_t.get_ylim()
    ax_t.set_ylim(low, high + 0.45 * (high - low))
    ax_t.legend(loc="upper center", ncol=2, handlelength=1.2, columnspacing=0.8,
                title=rf"$m_0 = {lightest['m0']:g}$")

    m0 = np.array([r["m0"] for r in rows])
    plot_cg(ax_i, m0, [np.mean(r["twin"]["plain"]["iterations"]) for r in rows], label="CG")
    plot_learned(ax_i, m0, [np.mean(r["twin"]["learned"]["iterations"]) for r in rows],
                 label="learned $M$")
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
    plot_reference(ax_p, grid, anchor * grid ** p_fit, color=INK, lw=1,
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
    label_panels((ax_t, ax_i, ax_p))
    return save_fig(fig, "schwinger", kind, plots_dir)


EXAM_FIGURES = {
    "hmc_plaquette_scan.json": plot_plaquette_scan,
    "cg_cost.npz": plot_cg_cost,
    "learned_preconditioner.npz": plot_learned_preconditioner,
    "qcd_observables.json": plot_qcd_observables,
    "schwinger_dynamical.json": plot_schwinger,
}


def draw_all(results_dir: Path, plots_dir: Path = PLOTS_DIR) -> list[Path]:
    """Every exam figure whose results exist, for the report and the slides, and a contact
    sheet of the report versions (plots/contact_sheet.png). Returns the PDFs."""
    pdfs = []
    for source, plot in EXAM_FIGURES.items():
        if (results_dir / source).exists():
            for kind in ("report", "slide"):
                pdfs.append(plot(results_dir, plots_dir, kind))
    report = [p.with_suffix(".png") for p in pdfs if not p.stem.endswith("_slide")]
    if report:
        contact_sheet(report, plots_dir / "contact_sheet.png")
    return pdfs
