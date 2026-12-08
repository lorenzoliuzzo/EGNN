import numpy as np
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Create,
    DoubleArrow,
    FadeIn,
    FadeOut,
    Indicate,
    VGroup,
)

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
    tex,
)

VOLUMES = (8, 16, 32)


def iterations(size: int, masses: list[float]) -> np.ndarray:
    return np.array([number(f"cg.L{size}.m{m:+.2f}.iters_median") for m in masses])


def place(m, y):
    return m.move_to([2.9 + m.width / 2, y, 0])


class S04Cost(Narrated):
    SCENE = "s04"

    def construct(self) -> None:
        masses = load_result("cg_cost")["masses"]
        x = 0.5 - np.array(masses)  # the mass decreases to the right, toward criticality

        with self.beat():
            quarks = label("add quarks:", 0.95, INK).move_to(2.2 * UP + 3.0 * LEFT)
            self.play(FadeIn(quarks), run_time=self.segment_seconds())
            self.cue()
            eq = tex("D^dagger D x = b", 1.4).next_to(quarks, RIGHT, 0.4)
            every = label("at every step of every trajectory", 0.8, MUTED)
            every.next_to(VGroup(quarks, eq), DOWN, 0.25)
            self.play(FadeIn(eq), FadeIn(every))
            self.cue()
            cg = label("solved by conjugate gradient", 0.85, ACCENT).next_to(every, DOWN, 0.25)
            self.play(FadeIn(cg))
            self.cue()
            self.play(FadeOut(VGroup(quarks, eq, every, cg)))
            ax, labels = axes([0, 0.7, 0.1], [0, 800, 200], "bare mass $m_0$",
                              "CG iterations", x_length=7.2, y_length=4.6,
                              x_tick=lambda v: f"{0.5 - v:.1f}".replace("-", "−"))
            VGroup(ax, labels).move_to(2.3 * LEFT + 0.1 * DOWN)
            self.play(show_axes(ax, labels))
            self.cue()
            curves = {}
            tags = VGroup()
            for k, size in enumerate(VOLUMES):
                curve = polyline(ax, x, iterations(size, masses), color_for_l(size), 4)
                tag = label(f"$L = {size}$", 0.8, color_for_l(size))
                tag.move_to([2.9 + tag.width / 2, 1.2 - 0.6 * k, 0])
                curves[size] = curve
                tags.add(tag)
                self.play(Create(curve), FadeIn(tag), run_time=1.3)

        with self.beat():
            self.play(Indicate(curves[8], color=color_for_l(8)), Indicate(tags[0]))
            self.cue()
            top = iterations(32, masses)
            span = DoubleArrow(ax.c2p(x[-1] + 0.04, top[0]), ax.c2p(x[-1] + 0.04, top[-1]),
                               buff=0, color=ACCENT, stroke_width=3, tip_length=0.15)
            grow = place(label(f"$times$ {fmt('cg.L32.growth', '.1f')} at $L = 32$", 0.95,
                               ACCENT), -0.8)
            self.play(Create(span), FadeIn(grow))
            self.cue()
            where = place(label("the solve is where \\ the time goes", 0.85, MUTED), -1.9)
            self.play(FadeIn(where))

        with self.beat():
            self.play(*[FadeOut(m) for m in self.mobjects])
            k_ax, k_labels = axes([0, 0.7, 0.1], [1, 5, 1], "bare mass $m_0$",
                                  "condition number $kappa$", x_length=7.2, y_length=4.6,
                                  log_y=True, x_tick=lambda v: f"{0.5 - v:.1f}".replace("-", "−"))
            VGroup(k_ax, k_labels).move_to(2.3 * LEFT + 0.1 * DOWN)
            self.play(show_axes(k_ax, k_labels), run_time=self.segment_seconds())
            self.cue()
            ratio = place(tex("kappa = lambda_max / lambda_min", 1.0), 1.6)
            k_curves = VGroup()
            for size in (8, 16):
                kappa = np.array([number(f"cg.L{size}.m{m:+.2f}.cond_max") for m in masses])
                k_curves.add(polyline(k_ax, x, np.log10(kappa), color_for_l(size), 4))
            self.play(FadeIn(ratio), Create(k_curves[0]), run_time=1.5)
            self.cue()
            self.play(Create(k_curves[1]), run_time=1.5)
            self.cue()
            worst = place(label(f"$kappa$ up to {fmt('cg.L16.m-0.20.cond_max', 'sig2')} at "
                                "$L = 16$", 0.85, color_for_l(16)), 0.5)
            self.play(FadeIn(worst), Indicate(k_curves[1], color=color_for_l(16)))
            self.cue()
            law = place(tex("\"iterations\" prop sqrt(kappa)", 1.1, ACCENT), -0.7)
            self.play(FadeIn(law))
        self.play(*[FadeOut(m) for m in self.mobjects])
