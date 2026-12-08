from manim import DOWN, LEFT, RIGHT, UP, FadeIn, FadeOut, RoundedRectangle, VGroup

from video.style import ACCENT, INK, MUTED, Narrated, fmt, label, number


def sci(key: str) -> str:
    """A small number as $a times 10^(b)$, for the screen."""
    # round first, then split: 9.998e-9 is 1.0e-8, not 10.0e-9
    mantissa, exponent = f"{number(key):.1e}".split("e")
    return f"${mantissa} times 10^({int(exponent)})$"


def row(text: str, y: float, color: str = INK, size: float = 0.82):
    return label(text, size, color).move_to([-5.6, y, 0], aligned_edge=LEFT)


def card(head: str, body: str, y: float) -> VGroup:
    title = label(head, 0.85, INK)
    text = label(body, 0.72, MUTED)
    group = VGroup(title, text).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
    frame = RoundedRectangle(width=11.6, height=group.height + 0.55, corner_radius=0.12,
                             color=MUTED, stroke_width=2)
    group.move_to(frame).align_to(frame, LEFT).shift(0.35 * RIGHT)
    return VGroup(frame, title, text).move_to([0, y, 0])


class S08Limits(Narrated):
    SCENE = "s08"

    def construct(self) -> None:
        with self.beat():
            title = label("the answer never changes", 1.05, INK).to_edge(UP, 0.7)
            self.play(FadeIn(title), run_time=self.segment_seconds())
            self.cue()
            residual = row(f"every solve: $|r| slash |b| <$ {sci('lp.transport.max_residual')}", 1.3)
            self.play(FadeIn(residual))
            self.cue()
            solution = row(f"solution vs plain CG: within {sci('lp.transport.max_x_rel_err')}", 0.5)
            action = row(f"pseudofermion action: within {sci('lp.transport.max_spf_rel_err')}",
                         -0.3)
            self.play(FadeIn(solution))
            self.play(FadeIn(action))
            self.cue()
            equiv = row(f"gauge equivariance of $K$: violated by "
                        f"{sci('lp.equivariance_violation.transport')}", -1.1, ACCENT)
            cnn = row(f"(plain CNN: {fmt('lp.equivariance_violation.cnn', '.2f')})", -1.8,
                      MUTED, 0.72)
            self.play(FadeIn(equiv))
            self.play(FadeIn(cnn))

        first = card("1 · the gain is smallest near the critical mass",
                     "the slow modes span the lattice; $K$ sees 4 sites", 1.0)
        second = card(f"2 · one preconditioned step costs "
                      f"{fmt('lp.cpu.L32.step_cost', '.0f')} plain ones",
                      f"CPU, $L = 32$, $m_0 = -0.2$: {fmt('lp.cpu.L32.m-0.20.slowdown', '.1f')}"
                      f"$times$ longer on the clock, with "
                      f"{fmt('lp.cpu.L32.m-0.20.iter_gain', '.1f')}$times$ fewer steps", -1.0)
        with self.beat():
            self.play(*[FadeOut(m) for m in self.mobjects])
            caveats = label("two honest caveats", 1.05, INK).to_edge(UP, 0.7)
            self.play(FadeIn(caveats), run_time=self.segment_seconds())
            self.cue()
            self.play(FadeIn(first[0]), FadeIn(first[1]))
            self.cue()
            self.play(FadeIn(first[2]))
            self.cue()
            self.play(FadeIn(second[0]), FadeIn(second[1]))
            self.cue()
            self.play(FadeIn(second[2]))
        self.play(*[FadeOut(m) for m in self.mobjects])
