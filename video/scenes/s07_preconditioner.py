from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Create,
    CurvedArrow,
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
from video.style import ACCENT, INK, MUTED, Narrated, fmt, label, tex

CENTER = 4.7 * LEFT + 0.3 * DOWN


def place(m, y):
    return m.move_to([-2.4 + m.width / 2, y, 0])


def box(text: str, color: str = INK, width: float = 2.4) -> VGroup:
    frame = RoundedRectangle(width=width, height=0.9, corner_radius=0.1, color=color,
                             stroke_width=2.5)
    return VGroup(frame, label(text, 0.8, color).move_to(frame))


class S07Preconditioner(Narrated):
    SCENE = "s07"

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

        v_box, a_box, m_box = box("random $v$", INK, 2.0), box("$A = D^dagger D$", INK, 2.3), \
            box("$M$", ACCENT, 1.4)
        out_box = box("$M A v$", ACCENT, 1.8)
        chain = VGroup(v_box, a_box, m_box, out_box).arrange(RIGHT, buff=0.7).move_to(1.3 * UP)
        links_ = VGroup(*[Arrow(p.get_right(), q.get_left(), buff=0.1, color=MUTED,
                                stroke_width=3) for p, q in zip(chain[:-1], chain[1:])])
        back = CurvedArrow(out_box.get_bottom(), v_box.get_bottom(), angle=-1.2, color=ACCENT,
                           stroke_width=3, tip_length=0.15)
        with self.beat():
            self.play(*[FadeOut(m) for m in self.mobjects])
            question = label("how does it learn?", 1.0, INK).to_edge(UP, 0.7)
            self.play(FadeIn(question), run_time=self.segment_seconds())
            self.cue()
            self.play(FadeIn(v_box))
            self.cue()
            self.play(LaggedStart(FadeIn(links_[0]), FadeIn(a_box), FadeIn(links_[1]),
                                  FadeIn(m_box), FadeIn(links_[2]), FadeIn(out_box),
                                  lag_ratio=0.3), run_time=2.0)
            self.cue()
            loss = tex("cal(L) = || M A v - v ||^2", 1.2).move_to(0.9 * DOWN)
            self.play(Create(back), FadeIn(loss))
            self.cue()
            perfect = label("$M = A^(-1)$ brings every $v$ back: $cal(L) = 0$", 0.8, MUTED)
            perfect.next_to(loss, DOWN, 0.35)
            self.play(FadeIn(perfect))
            self.cue()
            no_solve = label("no solutions needed to train", 0.85, ACCENT)
            no_solve.next_to(perfect, DOWN, 0.3)
            self.play(FadeIn(no_solve))
            self.cue()
            self.play(FadeOut(VGroup(perfect, no_solve)))
            reach = label("8 layers × 4 channels: each site sees 8 sites away", 0.8, INK)
            reach.next_to(loss, DOWN, 0.35)
            self.play(FadeIn(reach))
            self.cue()
            cost = label(f"{fmt('lp.n_params', '.0f')} complex weights, trained at $L = 8$ "
                         f"in {fmt('lp.train_seconds', '.0f')} s", 0.8, MUTED)
            cost.next_to(reach, DOWN, 0.3)
            self.play(FadeIn(cost))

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
            slow.move_to([1.6 + slow.width / 2, -2.0, 0])
            self.play(FadeIn(slow))
            self.cue()
            wrong = label("never wrong", 0.95, ACCENT).next_to(slow, DOWN, 0.35).align_to(slow, LEFT)
            self.play(FadeIn(wrong, scale=1.1))
        self.play(*[FadeOut(m) for m in self.mobjects])
