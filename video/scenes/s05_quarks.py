import json

import numpy as np
from manim import (
    DOWN,
    LEFT,
    UP,
    Arrow,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    Indicate,
    LaggedStart,
    NumberLine,
    VGroup,
)

from video.style import (
    ACCENT,
    INK,
    MUTED,
    RESULTS,
    Narrated,
    axes,
    label,
    polyline,
    show_axes,
    tex,
)

R = 1.0  # the Wilson parameter r
TICKS = {-2: "$-pi$", -1: "$-pi\\/2$", 0: "$0$", 1: "$pi\\/2$", 2: "$pi$"}


def naive(p: np.ndarray) -> np.ndarray:
    return np.abs(np.sin(p))


def wilson(p: np.ndarray) -> np.ndarray:
    # |D(p)| a for one massless direction: sin p a, plus the Wilson mass r (1 - cos p a)
    return np.sqrt(np.sin(p) ** 2 + (R * (1 - np.cos(p))) ** 2)


def critical_masses() -> list[list[float]]:
    """Per L = 8 configuration, its distinct critical masses (minus its real eigenvalues)."""
    rows = json.loads((RESULTS / "topology_low_modes.json").read_text())
    return [sorted({round(m, 6) for m in r["critical_m0"]}) for r in rows if r["L"] == 8]


def place(m, y):
    return m.move_to([1.3 + m.width / 2, y, 0])


class S05Quarks(Narrated):
    SCENE = "s05"

    def construct(self) -> None:
        p = np.linspace(-np.pi, np.pi, 241)
        ax, labels = axes([-np.pi, np.pi, np.pi / 2], [0, 2.5, 1], "momentum $p a$",
                          "$|D(p)| thin a$", x_length=6.4, y_length=4.2,
                          x_tick=lambda v: TICKS[round(2 * v / np.pi)])
        VGroup(ax, labels).move_to(3.2 * LEFT + 0.25 * UP)

        with self.beat():
            self.play(show_axes(ax, labels), run_time=self.segment_seconds())
            self.cue()
            free = polyline(ax, p, naive(p), MUTED, 4)
            quark = Dot(ax.c2p(0, 0), radius=0.1, color=ACCENT)
            copies = VGroup(Dot(ax.c2p(-np.pi, 0), radius=0.1, color=INK),
                            Dot(ax.c2p(np.pi, 0), radius=0.1, color=INK))
            q_tag = place(label("$bullet$ the quark, at $p = 0$", 0.8, ACCENT), 2.7)
            c_tag = place(label("$bullet$ its copy, at $p = plus.minus pi\\/a$", 0.8, INK), 2.15)
            self.play(Create(free), run_time=1.4)
            self.play(FadeIn(quark), FadeIn(q_tag), FadeIn(copies), FadeIn(c_tag))
            self.cue()
            count = place(label("$2^d$ species: 4 in 2D, 16 in 4D", 0.85, INK), 1.4)
            self.play(FadeIn(count))
            self.cue()
            lifted = polyline(ax, p, wilson(p), ACCENT, 4)
            term = place(label("Wilson term $r (1 - cos p a) \\/ a$", 0.85, ACCENT), 0.4)
            self.play(Create(lifted), FadeIn(term), run_time=1.6)
            self.play(*[c.animate.move_to(ax.c2p(x, wilson(np.array(x)))) for c, x in
                        zip(copies, (-np.pi, np.pi), strict=True)])
            self.cue()
            heavy = place(label("copies: mass $2r\\/a -> infinity$", 0.85, MUTED),
                          -0.6)
            self.play(FadeIn(heavy), *[Indicate(c, color=ACCENT) for c in copies])

        line = NumberLine(x_range=[-1.0, 0.2, 0.2], length=10.0, color=MUTED,
                          include_numbers=False, stroke_width=2).move_to(1.0 * DOWN)
        ticks = VGroup(*[label(f"${v + 0.0:g}$", 0.6, MUTED).next_to(line.n2p(v), DOWN, 0.2)
                         for v in np.round(np.arange(-1.0, 0.21, 0.2), 1)])
        axis_tag = label("bare mass $m_0$", 0.75, MUTED).next_to(line, DOWN, 0.75)
        masses = critical_masses()
        with self.beat():
            self.play(*[FadeOut(m) for m in self.mobjects])
            price = label("the price: chiral symmetry", 1.0, INK).to_edge(UP, 0.6)
            self.play(FadeIn(price), run_time=self.segment_seconds())
            self.cue()
            zero = Dot(line.n2p(0), radius=0.09, color=INK)
            zero_tag = label("naive massless point", 0.75, MUTED).next_to(zero, UP, 0.3)
            self.play(Create(line), FadeIn(ticks), FadeIn(axis_tag))
            self.play(FadeIn(zero), FadeIn(zero_tag))
            self.cue()
            centre = float(np.median([m for ms in masses for m in ms]))
            moved = Arrow(line.n2p(0) + 1.15 * UP, line.n2p(centre) + 1.15 * UP, buff=0.05,
                          color=ACCENT, stroke_width=4, tip_length=0.18)
            mc = Dot(line.n2p(centre), radius=0.11, color=ACCENT)
            mc_tag = label("$m_c$", 0.9, ACCENT).next_to(moved.get_end(), LEFT, 0.15)
            self.play(Create(moved), FadeIn(mc), FadeIn(mc_tag), run_time=1.4)
            self.cue()
            singular = label("near $m_c$: smallest eigenvalue of $D^dagger D -> 0$", 0.85, INK)
            singular.move_to(1.9 * UP)
            self.play(FadeIn(singular))
            self.cue()
            rows = VGroup()
            for n, ms in enumerate(masses):
                for m in ms:
                    rows.add(Dot(line.n2p(m) + (0.35 + 0.075 * n) * UP, radius=0.045,
                                 color=ACCENT).set_opacity(0.8))
            per = label("each configuration its own: one row each, $L = 8$", 0.8, MUTED)
            per.move_to(singular)
            self.play(FadeOut(moved), FadeOut(mc_tag), FadeOut(mc), FadeOut(zero_tag),
                      FadeOut(singular),
                      LaggedStart(*[FadeIn(d) for d in rows], lag_ratio=0.03), run_time=2.0)
            self.play(FadeIn(per))
            self.cue()
            zero_mode = tex("D(m_0) = D(0) + m_0 => "
                            "\"zero mode at\" m_0 = -lambda_\"real\"", 0.85, INK)
            zero_mode.move_to(2.9 * UP)
            self.play(FadeOut(price), FadeIn(zero_mode))
            self.cue()
            topo = label("how many: fixed by the topological charge $Q$", 0.9, ACCENT)
            topo.move_to(2.6 * DOWN)
            self.play(FadeOut(axis_tag), FadeIn(topo), Indicate(rows, color=ACCENT,
                                                               scale_factor=1.05))
        self.play(*[FadeOut(m) for m in self.mobjects])
