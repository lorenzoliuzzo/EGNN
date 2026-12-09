from manim import LEFT, Circumscribe, Create, FadeIn, FadeOut, VGroup

from video.lattice import links, sites
from video.style import ACCENT, INK, MUTED, Narrated, fmt, label


class S13Answer(Narrated):
    SCENE = "s13"

    def construct(self) -> None:
        dots, pos = sites(5, 0.7)
        grid = VGroup(dots, links(pos, 5)).shift(5.1 * LEFT)
        question = label("faster, and still exact?", 1.0, INK)
        question.move_to([-2.9 + question.width / 2, 2.2, 0])

        def row(text: str, y: float, color: str = INK) -> VGroup:
            return label(text, 0.85, color).move_to([-2.9, y, 0], aligned_edge=LEFT)

        with self.beat():
            self.play(FadeIn(grid[0]), FadeIn(question), run_time=self.segment_seconds())
            self.cue()
            built = row("built from the theory's own transports", 1.2)
            self.play(Create(grid[1], lag_ratio=0.02), FadeIn(built), run_time=1.5)
            self.cue()
            placed = row("inside the solver, outside the accept test", 0.5)
            self.play(FadeIn(placed))
            self.cue()
            speed = row(f"{fmt('lp.L32.m+0.20.transport.gain', '.0f')}$times$ fewer steps, "
                        f"{fmt('lp.cpu.L32.m+0.20.time_gain', '.0f')}$times$ less time, "
                        "same answer", -0.2, ACCENT)
            self.play(FadeIn(speed), Circumscribe(speed, color=ACCENT))
            self.cue()
            hmc = row("dynamical HMC: every trajectory unchanged", -0.9, ACCENT)
            self.play(FadeIn(hmc))
            self.cue()
            coarse = row("next: a coarse grid that reaches the slow modes", -1.7, MUTED)
            self.play(FadeIn(coarse))
            self.cue()
            clock = row("next: beat even–odd CG on the clock", -2.4, MUTED)
            self.play(FadeIn(clock))
        self.wait(1.0)
        self.play(*[FadeOut(m) for m in self.mobjects])
