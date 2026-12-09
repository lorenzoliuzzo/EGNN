from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Create,
    DashedLine,
    FadeIn,
    FadeOut,
    GrowFromEdge,
    Indicate,
    Polygon,
    VGroup,
)

from video.style import ACCENT, INK, MUTED, Narrated, axes, label, number, show_axes

MASS = "+0.20"  # the heaviest mass, where the gauge-fixed CNN does best
MODELS = (("transport", "equivariant", ACCENT), ("cnn", "plain CNN", MUTED),
          ("cnn_fixed", "gauge-fixed \\ CNN", INK))


def gain(solver: str, rotated: bool) -> float:
    return number(f"lp.L32.m{MASS}.{'rot.' if rotated else ''}{solver}.gain")


def bar(ax, x: float, value: float, color: str, rotated: bool) -> Polygon:
    corners = [ax.c2p(x - 0.17, 0), ax.c2p(x + 0.17, 0), ax.c2p(x + 0.17, value),
               ax.c2p(x - 0.17, value)]
    shape = Polygon(*corners, color=color, stroke_width=3)
    return shape.set_fill(color, opacity=0.0 if rotated else 0.85)


def tag_on(ax, x: float, value: float, color: str):
    return label(f"{value:.1f}", 0.7, color).next_to(ax.c2p(x, value), UP, 0.1)


class S10Symmetry(Narrated):
    SCENE = "s10"

    def construct(self) -> None:
        ax, labels = axes([0, 3, 1], [0, 8, 2], "", "gain over plain CG", x_length=6.6,
                          y_length=4.2, x_tick=lambda v: "")
        VGroup(ax, labels).move_to(2.9 * LEFT + 0.3 * UP)
        centers = [0.5, 1.5, 2.5]
        names = VGroup(*[label(name, 0.62, color).next_to(ax.c2p(c, 0), DOWN, 0.25)
                         for c, (_, name, color) in zip(centers, MODELS)])
        bars = {}
        for c, (solver, _, color) in zip(centers, MODELS):
            for rotated, dx in ((False, -0.19), (True, 0.19)):
                value = gain(solver, rotated)
                bars[solver, rotated] = (bar(ax, c + dx, value, color, rotated),
                                         tag_on(ax, c + dx, value, color))

        def show(solver: str, rotated: bool):
            shape, tag = bars[solver, rotated]
            return GrowFromEdge(shape, DOWN), FadeIn(tag)

        def note(text: str, y: float, color: str = MUTED):
            return label(text, 0.75, color).move_to([2.0, y, 0], aligned_edge=LEFT)

        with self.beat():
            title = label("turn every frame at random", 1.0, INK).to_edge(UP, 0.6)
            self.play(FadeIn(title), run_time=self.segment_seconds())
            self.cue()
            legend = VGroup(note("solid: the gauge it trained in", 1.9, INK),
                            note("outline: randomly rotated", 1.4))
            self.play(show_axes(ax, labels), FadeIn(legend))
            self.cue()
            one = DashedLine(ax.c2p(0, 1), ax.c2p(3, 1), color=INK, stroke_width=2)
            one_tag = label("plain CG", 0.65, INK).next_to(ax.c2p(3, 1), RIGHT, 0.1)
            self.play(Create(one), FadeIn(one_tag))
            self.cue()
            self.play(FadeIn(names[0]), *show("transport", False))
            self.cue()
            self.play(*show("transport", True))
            same = note("identical, configuration \\ by configuration", 0.3, ACCENT)
            self.play(FadeIn(same))

        with self.beat():
            self.play(FadeOut(same), run_time=self.segment_seconds())
            self.cue()
            self.play(FadeIn(names[1]))
            self.cue()
            self.play(*show("cnn", False), *show("cnn", True))
            self.cue()
            noise = note("random gauge: to a CNN \\ the links are noise", 0.2)
            self.play(FadeIn(noise))

        with self.beat():
            self.play(FadeOut(noise), FadeIn(names[2]), run_time=self.segment_seconds())
            self.cue()
            axial = note("axial gauge: \\ tree links set to 1", 0.4, INK)
            self.play(FadeIn(axial))
            self.cue()
            self.play(*show("cnn_fixed", False))
            self.cue()
            self.play(*show("cnn_fixed", True))
            self.play(Indicate(bars["cnn_fixed", True][1], color=INK))
            self.cue()
            moral = VGroup(note("the CNN learned one gauge", 0.5, INK),
                           note("the transport network \\ learned the physics", -0.4, ACCENT))
            self.play(FadeOut(axial), FadeIn(moral[0]))
            self.play(FadeIn(moral[1]))
        self.play(*[FadeOut(m) for m in self.mobjects])
