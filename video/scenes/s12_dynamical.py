import numpy as np
from manim import DOWN, LEFT, UP, Create, FadeIn, FadeOut, VGroup

from video.style import (
    ACCENT,
    INK,
    MUTED,
    Narrated,
    axes,
    error_bars,
    fmt,
    label,
    load_result,
    number,
    polyline,
    show_axes,
)


def place(m, y):
    return m.move_to([1.6 + m.width / 2, y, 0])


class S12Dynamical(Narrated):
    SCENE = "s12"

    def construct(self) -> None:
        result = load_result("schwinger_dynamical")
        lightest = min(result["ensembles"], key=lambda r: r["m0"])
        twin = lightest["twin"]
        plain, learned = twin["plain"], twin["learned"]
        steps = np.arange(len(plain["plaquette"]))

        with self.beat():
            title = label("inside the simulation", 1.05, INK).to_edge(UP, 0.6)
            self.play(FadeIn(title), run_time=self.segment_seconds())
            self.cue()
            solves = place(label("12 solves \\ per trajectory", 0.8, MUTED), 1.3)
            self.play(FadeIn(solves))
            self.cue()
            ax, labels = axes([0, 40, 10], [0.70, 0.80, 0.05], "trajectory",
                              "plaquette", x_length=6.4, y_length=3.8, tick_format="{:.2f}",
                              x_tick=lambda v: f"{v:.0f}")
            labels[2].shift(0.35 * LEFT)  # two-decimal ticks are wider than the default gap
            VGroup(ax, labels).move_to(2.6 * LEFT + 0.4 * DOWN)
            self.play(show_axes(ax, labels))
            self.cue()
            same = place(label("same start, \\ same random numbers", 0.75, MUTED), 0.0)
            self.play(FadeIn(same))
            self.cue()
            cg_line = polyline(ax, steps, plain["plaquette"], MUTED, 11)
            m_line = polyline(ax, steps, learned["plaquette"], ACCENT, 3)
            cg_tag = label("plain CG", 0.7, MUTED).next_to(ax, UP, 0.1).align_to(ax, LEFT)
            m_tag = label("learned $M$", 0.7, ACCENT).next_to(cg_tag, LEFT * -1, 0.5)
            self.play(Create(cg_line), FadeIn(cg_tag), run_time=1.5)
            self.play(Create(m_line), FadeIn(m_tag), run_time=1.5)

        with self.beat():
            self.play(FadeOut(VGroup(solves, same)), run_time=0.4)
            accepts = place(label("same accept / reject \\ at every trajectory", 0.75, ACCENT),
                            1.3)
            self.play(FadeIn(accepts), run_time=self.segment_seconds())
            self.cue()
            agree = place(label("plaquettes agree \\ to $10^(-10)$", 0.75, ACCENT), 0.1)
            self.play(FadeIn(agree))
            self.cue()
            cg_iters = place(label(f"CG: {np.mean(plain['iterations']):.0f} iterations",
                                   0.7, MUTED), -1.0)
            m_iters = place(label(f"$M$: {np.mean(learned['iterations']):.0f} iterations",
                                  0.7, ACCENT), -1.55)
            gain_key = f"sw.m{lightest['m0']:+.2f}.iteration_gain"
            gain = place(label(f"$times$ {fmt(gain_key, '.1f')} fewer", 0.85, ACCENT), -2.2)
            self.play(FadeIn(cg_iters), FadeIn(m_iters))
            self.play(FadeIn(gain))

        rows = sorted(result["ensembles"], key=lambda r: r["m0"])
        quark = np.array([r["m_pcac"][0] for r in rows])
        pion = np.array([r["m_pi"][0] for r in rows])
        pion_err = np.array([r["m_pi"][1] for r in rows])
        with self.beat():
            self.play(*[FadeOut(m) for m in self.mobjects])
            physics = label("and the physics", 1.05, INK).to_edge(UP, 0.6)
            self.play(FadeIn(physics), run_time=self.segment_seconds())
            self.cue()
            ax, labels = axes([0, 0.25, 0.05], [0, 0.8, 0.2], "quark mass $m_\"PCAC\"$",
                              "pion mass $m_pi$", x_length=6.4, y_length=3.8,
                              tick_format="{:.2f}")
            labels[2].shift(0.35 * LEFT)  # two-decimal ticks are wider than the default gap
            VGroup(ax, labels).move_to(2.6 * LEFT + 0.4 * DOWN)
            points = error_bars(ax, quark, pion, pion_err, ACCENT, k=1.0)
            self.play(show_axes(ax, labels))
            self.play(FadeIn(points, lag_ratio=0.3), run_time=1.2)
            self.cue()
            coef, e = number("sw.coefficient"), 1 / np.sqrt(result["beta"])
            grid = np.linspace(0.002, 0.25, 120)
            curve = polyline(ax, grid, coef * grid ** (2 / 3) * e ** (1 / 3), MUTED, 3)
            law = place(label("theory: $m_pi prop m^(2\\/3)$", 0.8, MUTED), 1.0)
            self.play(Create(curve), FadeIn(law), run_time=1.5)
            self.cue()
            fit = place(label(f"fit: $p =$ {fmt('sw.exponent', 'pm.2f')}", 0.8, ACCENT), 0.0)
            caveat = place(label("$1\\/2$ not yet excluded", 0.75, MUTED), -0.7)
            self.play(FadeIn(fit))
            self.play(FadeIn(caveat))
        self.play(*[FadeOut(m) for m in self.mobjects])
