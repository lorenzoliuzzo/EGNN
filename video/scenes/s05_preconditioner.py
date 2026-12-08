from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Create,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    Indicate,
    LaggedStart,
    RoundedRectangle,
    VGroup,
)

from video.lattice import stencil
from video.style import ACCENT, INK, MUTED, Narrated, label, tex

CENTER = 3.6 * LEFT + 0.3 * DOWN


def place(m, y):
    return m.move_to([0.0 + m.width / 2, y, 0])


def box(text: str, color: str = INK, width: float = 2.4) -> VGroup:
    frame = RoundedRectangle(width=width, height=0.9, corner_radius=0.1, color=color,
                             stroke_width=2.5)
    return VGroup(frame, label(text, 0.8, color).move_to(frame))


class S05Preconditioner(Narrated):
    SCENE = "s05"

    def construct(self) -> None:
        nodes, straight, corners = stencil(CENTER, 0.85)
        x = Dot(CENTER, radius=0.1, color=ACCENT)
        x_tag = label("$x$", 0.85, ACCENT).next_to(x, DOWN + LEFT, 0.05)

        with self.beat():
            self.play(FadeIn(nodes), FadeIn(x), FadeIn(x_tag), run_time=self.segment_seconds())
            self.cue()
            same = place(label("built from the same parallel transports", 0.85, INK), 2.2)
            self.play(FadeIn(same))
            self.cue()
            self.play(Indicate(nodes, color=ACCENT, scale_factor=1.2), run_time=1.0)
            self.cue()
            self.play(Create(straight), Create(corners), run_time=1.6)
            self.cue()
            layer = place(tex("(K psi)(x) = sum_p W_p thin U_p (x) thin psi(x + p)", 1.0), 1.1)
            weights = place(label("$W_p$: learned weights, $U_p$: transport along path $p$",
                                  0.7, MUTED), 0.4)
            self.play(FadeIn(layer), FadeIn(weights))

        with self.beat():
            pre = place(tex("M = K K^dagger", 1.2), -0.5)
            self.play(FadeIn(pre))
            self.cue()
            pd =place(label("positive definite for any weights", 0.8, ACCENT), -1.2)
            self.play(FadeIn(pd))
            self.cue()
            solve = place(tex("M D^dagger D x = M b", 1.1), -2.1)
            self.play(FadeIn(solve))
            self.cue()
            fewer = label("same solution, fewer steps", 0.8, ACCENT).next_to(solve, RIGHT, 0.3)
            self.play(FadeIn(fewer))

        momenta, leap, accept = box("momenta"), box("leapfrog"), box("accept / reject")
        VGroup(momenta, leap, accept).arrange(RIGHT, buff=0.9).move_to(1.4 * UP)
        arrows = VGroup(
            Arrow(momenta.get_right(), leap.get_left(), buff=0.1, color=MUTED, stroke_width=3),
            Arrow(leap.get_right(), accept.get_left(), buff=0.1, color=MUTED, stroke_width=3),
        )
        solver = box("CG solve", INK).next_to(leap, DOWN, 1.0)
        net = box("network $K$", ACCENT).next_to(solver, DOWN, 0.9)
        feeds = VGroup(
            Arrow(solver.get_top(), leap.get_bottom(), buff=0.1, color=MUTED, stroke_width=3),
            Arrow(net.get_top(), solver.get_bottom(), buff=0.1, color=ACCENT, stroke_width=3),
        )
        never = DashedLine(net.get_right(), accept.get_bottom(), color=MUTED, stroke_width=2.5)
        never_tag = label("never enters", 0.75, MUTED).next_to(never.get_center(), RIGHT, 0.15)
        with self.beat():
            self.play(*[FadeOut(m) for m in self.mobjects])
            self.play(LaggedStart(FadeIn(momenta), FadeIn(arrows[0]), FadeIn(leap),
                                  FadeIn(arrows[1]), FadeIn(accept), lag_ratio=0.25))
            self.cue()
            self.play(FadeIn(solver), FadeIn(feeds[0]))
            self.play(FadeIn(net), FadeIn(feeds[1]))
            self.cue()
            self.play(Create(never), FadeIn(never_tag))
            self.play(Indicate(accept, color=INK))
            self.cue()
            slow = label("a bad network: slower", 0.85, INK)
            slow.move_to([3.0 + slow.width / 2, -2.0, 0])
            self.play(FadeIn(slow))
            self.cue()
            wrong = label("never wrong", 0.95, ACCENT).next_to(slow, DOWN, 0.35).align_to(slow, LEFT)
            self.play(FadeIn(wrong, scale=1.1))
        self.play(*[FadeOut(m) for m in self.mobjects])
