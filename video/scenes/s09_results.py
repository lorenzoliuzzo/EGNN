import numpy as np
from manim import DOWN, LEFT, UP, Create, DoubleArrow, FadeIn, FadeOut, Indicate, VGroup

from video.style import (
    ACCENT,
    INK,
    MUTED,
    Narrated,
    axes,
    color_for_l,
    fmt,
    label,
    load_result,
    number,
    polyline,
    show_axes,
)


def median_iters(size: int, masses: list[float], solver: str) -> np.ndarray:
    return np.array([number(f"lp.L{size}.m{m:+.2f}.{solver}.iters_median") for m in masses])


def place(m, y):
    return m.move_to([2.6 + m.width / 2, y, 0])


class S09Results(Narrated):
    SCENE = "s09"

    def construct(self) -> None:
        masses = load_result("learned_preconditioner")["masses"]
        light = min(masses)
        x = 0.2 - np.array(masses)  # the mass decreases to the right, toward criticality
        cg, learned = median_iters(32, masses, "cg"), median_iters(32, masses, "transport")

        with self.beat():
            question = label("does it work?", 1.1, INK).to_edge(UP, 0.6)
            self.play(FadeIn(question), run_time=self.segment_seconds())
            self.cue()
            ax, labels = axes([0, 0.4, 0.1], [0, 800, 200], "bare mass $m_0$",
                              "iterations, $L = 32$", x_length=7.0, y_length=4.1,
                              x_tick=lambda v: f"{0.2 - v:.1f}".replace("-", "−"))
            VGroup(ax, labels).move_to(2.6 * LEFT + 0.05 * DOWN)
            cg_line = polyline(ax, x, cg, MUTED, 4)
            cg_tag = place(label("plain CG", 0.85, MUTED), 1.4)
            self.play(show_axes(ax, labels))
            self.play(Create(cg_line), FadeIn(cg_tag), run_time=1.4)
            self.cue()
            m_line = polyline(ax, x, learned, ACCENT, 4)
            m_tag = place(label("learned $M = K K^dagger$", 0.85, ACCENT), 0.8)
            self.play(Create(m_line), FadeIn(m_tag), run_time=1.4)
            self.cue()
            span = DoubleArrow(ax.c2p(x[-1] + 0.015, cg[-1]), ax.c2p(x[-1] + 0.015, learned[-1]),
                               buff=0, color=ACCENT, stroke_width=3, tip_length=0.15)
            gain = place(label(f"$times$ {fmt(f'lp.L32.m{light:+.2f}.transport.gain', 'pm.1f')} "
                               "fewer", 0.95, ACCENT), -0.2)
            self.play(Create(span), FadeIn(gain))
            self.cue()
            held = place(label("mean over 10 held-out \\ configurations, unseen \\ in training",
                               0.72, MUTED), -1.3)
            self.play(FadeIn(held))

        with self.beat():
            self.play(FadeOut(VGroup(held, question)))
            rows = VGroup()
            for k, size in enumerate((8, 16, 32, 64)):
                row = label(f"$L = {size}$: $times$ "
                            f"{fmt(f'lp.L{size}.m{light:+.2f}.transport.gain', '.1f')}",
                            0.85, color_for_l(size))
                rows.add(place(row, -1.2 - 0.55 * k))
            self.play(FadeIn(rows[0]), run_time=self.segment_seconds())
            self.cue()
            self.play(FadeIn(rows[1]))
            self.cue()
            self.play(FadeIn(rows[2]))
            self.cue()
            self.play(FadeIn(rows[3]))
            self.play(Indicate(rows[3], color=color_for_l(64)))
            self.cue()
            heavy = place(label(f"at $m_0 = {max(masses):g}$: $times$ "
                                f"{fmt(f'lp.L32.m{max(masses):+.2f}.transport.gain', '.1f')}",
                                0.75, MUTED), 2.2)
            self.play(FadeIn(heavy))
        self.play(*[FadeOut(m) for m in self.mobjects])
