import numpy as np
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    BraceBetweenPoints,
    Dot,
    FadeIn,
    FadeOut,
    Indicate,
    LaggedStart,
    Line,
    ManimColor,
    Square,
    VGroup,
)

from video.style import ACCENT, INK, MUTED, Narrated, label, tex


def configuration(center: np.ndarray, seed: int, n: int = 3, spacing: float = 0.45) -> VGroup:
    """A small lattice whose links are shaded by a random angle: one sampled configuration."""
    rng = np.random.default_rng(seed)
    muted, accent = ManimColor(MUTED), ManimColor(ACCENT)
    off = (n - 1) / 2
    pos = {(i, j): center + spacing * np.array([i - off, j - off, 0.0])
           for i in range(n) for j in range(n)}
    group = VGroup()
    for (i, j), p in pos.items():
        for di, dj in ((1, 0), (0, 1)):
            if (i + di, j + dj) in pos:
                shade = muted.interpolate(accent, rng.uniform())
                group.add(Line(p, pos[(i + di, j + dj)], color=shade, stroke_width=4))
    group.add(*[Dot(p, radius=0.045, color=INK) for p in pos.values()])
    return group


def place(m, y):
    return m.move_to([-0.6 + m.width / 2, y, 0])


class S03Continuum(Narrated):
    SCENE = "s03"

    def construct(self) -> None:
        with self.beat():
            question = label("why a grid?", 1.0, INK).to_edge(UP, 0.6)
            self.play(FadeIn(question), run_time=self.segment_seconds())
            self.cue()
            path = tex("chevron.l O chevron.r = 1/Z integral cal(D) U thin O[U] thin e^(-S[U])",
                       1.1).move_to(1.9 * UP)
            self.play(FadeIn(path))
            self.cue()
            xs = (-4.5, -1.5, 1.5, 4.5)
            configs = VGroup(*[configuration(np.array([x, 0.2, 0.0]), seed)
                               for seed, x in enumerate(xs)])
            weights = VGroup(*[label(f"$e^(-S[U_{n + 1}])$", 0.7, MUTED)
                               .next_to(c, DOWN, 0.25) for n, c in enumerate(configs)])
            self.play(LaggedStart(*[FadeIn(c) for c in configs], lag_ratio=0.25), run_time=1.4)
            self.play(FadeIn(weights))
            self.cue()
            average = tex("chevron.l O chevron.r approx 1/N sum_n O[U_n]", 1.0).move_to(1.6 * DOWN)
            self.play(FadeIn(average))
            self.cue()
            finite = label("finite: one integral per link", 0.8, MUTED)
            finite.move_to([-3.4, -2.6, 0])
            self.play(FadeIn(finite))
            self.cue()
            exact = label("gauge symmetry stays exact", 0.85, ACCENT).move_to([3.4, -2.6, 0])
            self.play(FadeIn(exact), Indicate(path, color=ACCENT, scale_factor=1.05))

        with self.beat():
            self.play(*[FadeOut(m) for m in self.mobjects])
            question = label("and back to the continuum?", 1.0, INK).to_edge(UP, 0.6)
            self.play(FadeIn(question), run_time=self.segment_seconds())
            self.cue()
            a, b = np.array([-5.6, 1.4, 0.0]), np.array([-3.4, 1.4, 0.0])
            one_link = VGroup(Dot(a, radius=0.07, color=INK), Dot(b, radius=0.07, color=INK),
                              Arrow(b, a, buff=0.12, color=ACCENT, stroke_width=5,
                                    tip_length=0.2))
            spacing = BraceBetweenPoints(a, b, DOWN, color=MUTED)
            a_tag = label("$a$", 0.8, MUTED).next_to(spacing, DOWN, 0.1)
            u_tag = label("$U = e^(i a g A)$", 0.85, ACCENT).next_to(one_link, UP, 0.25)
            self.play(FadeIn(one_link), FadeIn(spacing), FadeIn(a_tag))
            self.play(FadeIn(u_tag))
            self.cue()
            square = Square(side_length=2.0, color=INK, stroke_width=3)
            square.set_fill(ACCENT, opacity=0.15).move_to([-4.5, -1.3, 0])
            area = label("area $a^2$", 0.75, MUTED).move_to(square)
            p_tag = label("$U_P = e^(i a^2 g F)$", 0.85, ACCENT).next_to(square, RIGHT, 0.3)
            self.play(FadeIn(square), FadeIn(area))
            self.play(FadeIn(p_tag))
            self.cue()
            expand = place(tex("1 - cos theta_P approx 1/2 a^4 g^2 F^2", 1.0), 1.4)
            self.play(FadeIn(expand, shift=0.2 * RIGHT))
            self.cue()
            maxwell = place(tex("S -> 1/4 integral d^d x thin F_(mu nu) F_(mu nu)", 1.0), 0.2)
            self.play(FadeIn(maxwell, shift=0.2 * RIGHT))
            self.play(Indicate(maxwell, color=ACCENT, scale_factor=1.05))
            self.cue()
            limit = label("$a -> 0$: the continuum limit", 0.9, ACCENT)
            place(limit, -1.6)
            self.play(square.animate.scale(0.45), FadeOut(area), p_tag.animate.shift(0.55 * LEFT),
                      run_time=1.5)
            self.play(FadeIn(limit))
        self.play(*[FadeOut(m) for m in self.mobjects])
