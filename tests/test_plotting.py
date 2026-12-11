import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.plotting import (
    _L_RANGE,
    ACCENT,
    EXAM_FIGURES,
    FIGSIZES,
    INK,
    MUTED,
    RULE,
    color_for_l,
    contact_sheet,
    draw_all,
    figure,
    figure_name,
    label_line_ends,
    label_panels,
    plot_cg,
    plot_learned,
    plot_reference,
    save_fig,
    shade_for_mass,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def test_colour_is_a_stable_function_of_l() -> None:
    assert color_for_l(16) == color_for_l(16)
    colours = [color_for_l(L) for L in (8, 16, 32, 64)]
    assert len(set(colours)) == len(colours)


def test_colour_clamps_outside_the_range() -> None:
    assert color_for_l(4) == color_for_l(_L_RANGE[0])
    assert color_for_l(128) == color_for_l(_L_RANGE[1])


def test_shade_darkens_toward_the_lightest_quark() -> None:
    masses = (0.2, 0.0, -0.2)
    shades = [shade_for_mass(m, masses) for m in masses]
    assert shades == sorted(shades)
    assert shades[0] == pytest.approx(0.25) and shades[-1] == pytest.approx(1.0)
    assert shade_for_mass(0.1, (0.1,)) == 1.0


@pytest.mark.parametrize("kind", ["report", "report-wide", "slide"])
def test_figure_has_the_size_of_its_medium(kind: str) -> None:
    fig, _ = figure(kind)  # type: ignore[arg-type]
    assert tuple(fig.get_size_inches()) == pytest.approx(FIGSIZES[kind])  # type: ignore[index]
    plt.close(fig)


def test_slide_fonts_are_larger_than_report_fonts() -> None:
    figure("report")
    report = mpl.rcParams["font.size"]
    figure("slide")
    assert mpl.rcParams["font.size"] > report
    plt.close("all")


def test_grammar_cg_dashed_hollow_learned_solid_accent() -> None:
    fig, ax = figure()
    x = np.arange(3.0)
    plot_cg(ax, x, x)
    plot_learned(ax, x, x)
    plot_reference(ax, x, x)
    cg, learned, reference = ax.get_lines()
    assert cg.get_linestyle() == "--" and cg.get_markerfacecolor() == "none"
    assert cg.get_color() == MUTED
    assert learned.get_linestyle() == "-" and learned.get_color() == ACCENT
    assert reference.get_linestyle() == "--" and reference.get_marker() == "None"
    plt.close(fig)


def test_panels_are_labelled_in_order() -> None:
    fig, axes = figure("report-wide", 1, 3)
    label_panels(axes)
    assert [ax.texts[0].get_text() for ax in axes] == ["(a)", "(b)", "(c)"]
    plt.close(fig)


def test_close_line_end_labels_are_pushed_apart() -> None:
    fig, ax = figure()
    placed = label_line_ends(ax, 1.0, [(1.0, "a", 1.0), (1.01, "b", 1.0), (2.0, "c", 1.0)],
                             gap=0.2)
    assert placed[0] == 1.0
    assert placed[1] - placed[0] == pytest.approx(0.2)  # pushed to the minimum gap
    assert placed[2] == 2.0  # far enough already: left where it is
    assert [t.get_text() for t in ax.texts] == ["a", "b", "c"]
    plt.close(fig)


def test_figure_name_by_medium() -> None:
    assert figure_name("cg_cost", "report") == "cg_cost"
    assert figure_name("cg_cost", "report-wide") == "cg_cost"
    assert figure_name("cg_cost", "slide") == "cg_cost_slide"


def test_save_fig_writes_pdf_and_png_and_closes(tmp_path: Path) -> None:
    fig, ax = figure()
    plot_learned(ax, np.arange(3.0), np.arange(3.0))
    pdf = save_fig(fig, "demo", "slide", tmp_path)
    assert pdf == tmp_path / "demo_slide.pdf"
    assert pdf.exists() and (tmp_path / "demo_slide.png").exists()
    assert not plt.fignum_exists(fig.number)


def test_contact_sheet_lays_out_every_figure(tmp_path: Path) -> None:
    paths = []
    for k in range(3):
        fig, ax = figure()
        plot_learned(ax, np.arange(3.0), np.arange(3.0) * k)
        paths.append(save_fig(fig, f"f{k}", "report", tmp_path).with_suffix(".png"))
    one_row = mpl.image.imread(contact_sheet(paths[:2], tmp_path / "one.png", columns=2))
    two_rows = mpl.image.imread(contact_sheet(paths, tmp_path / "two.png", columns=2))
    assert two_rows.shape[1] == one_row.shape[1]
    assert two_rows.shape[0] > 1.5 * one_row.shape[0]  # the third figure starts a row


@pytest.mark.parametrize("source", sorted(EXAM_FIGURES))
def test_every_exam_figure_draws_from_the_cached_results(source: str, tmp_path: Path) -> None:
    if not (RESULTS / source).exists():
        pytest.skip(f"results/{source} not computed")
    for kind in ("report", "slide"):
        pdf = EXAM_FIGURES[source](RESULTS, tmp_path, kind)
        assert pdf.exists() and pdf.with_suffix(".png").exists()
    plt.close("all")


def test_draw_all_writes_a_contact_sheet(tmp_path: Path) -> None:
    pdfs = draw_all(RESULTS, tmp_path)
    assert pdfs and (tmp_path / "contact_sheet.png").exists()


def test_the_video_copies_the_figure_palette() -> None:
    # video/style.py copies the colours so the video needs no matplotlib; keep the copy true
    style = (ROOT / "video" / "style.py").read_text()
    # the light theme's line, not the dark one, which assigns PAPER first
    light = re.search(r'^\s*INK, MUTED, RULE, ACCENT = ("#\w+"), ("#\w+"), ("#\w+"), ("#\w+")',
                      style, flags=re.MULTILINE)
    assert light, "the light palette line of video/style.py moved"
    assert [g.strip('"') for g in light.groups()] == [INK, MUTED, RULE, ACCENT]
    copied = dict(re.findall(r'(\d+): "(#\w+)"', re.search(r"_L_COLORS = \{(.*?)\}",
                                                            style).group(1)))
    assert copied, "_L_COLORS of video/style.py moved"
    for size, colour in copied.items():
        assert colour.lower() == color_for_l(int(size)).lower(), size
