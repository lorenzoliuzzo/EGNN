import numpy as np
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Circle,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    Flash,
    Indicate,
    LaggedStart,
    RoundedRectangle,
    Square,
    VGroup,
)

from video.style import ACCENT, INK, MUTED, Narrated, label, tex

CROSS = np.array([2.6, 0.5, 0.0])
ARM = 1.9
WIDTHS = ((1, 4),) + ((4, 4),) * 6 + ((4, 1),)
REACH = len(WIDTHS)


def box(body: str, color: str = INK, width: float = 1.05, height: float = 0.8) -> VGroup:
    frame = RoundedRectangle(width=width, height=height, corner_radius=0.1, color=color,
                             stroke_width=2.5)
    return VGroup(frame, label(body, 0.6, color).move_to(frame))


def channel_stack(center: np.ndarray) -> VGroup:
    """Three channels over the lattice, drawn as offset sheets of sites."""
    sheets = VGroup()
    for k in range(3):
        sheet = Square(side_length=2.0, color=MUTED, stroke_width=2)
        sheet.set_fill("#FFFFFF", opacity=0.9)
        dots = VGroup(*[Dot([x, y, 0], radius=0.04, color=INK)
                        for x in np.linspace(-0.75, 0.75, 4) for y in np.linspace(-0.75, 0.75, 4)])
        sheets.add(VGroup(sheet, dots).move_to(center + k * np.array([0.35, 0.35, 0.0])))
    return sheets


def diamond(center: np.ndarray, spacing: float = 0.2) -> list[VGroup]:
    """The sites at each distance 0..REACH from x, ring by ring."""
    rings = [VGroup() for _ in range(REACH + 1)]
    for i in range(-REACH, REACH + 1):
        for j in range(-REACH, REACH + 1):
            r = abs(i) + abs(j)
            if r <= REACH:
                rings[r].add(Circle(radius=0.05, color=MUTED, stroke_width=2)
                             .move_to(center + spacing * np.array([i, j, 0.0])))
    return rings


class S08Network(Narrated):
    SCENE = "s08"

    def construct(self) -> None:
        with self.beat():
            title = label("inside one layer", 1.0, INK).to_edge(UP, 0.6)
            self.play(FadeIn(title), run_time=self.segment_seconds())
            self.cue()
            stack = channel_stack(np.array([-4.6, 0.2, 0.0]))
            stack_tag = label("channels $psi_1, ..., psi_C$", 0.8, MUTED)
            stack_tag.next_to(stack, DOWN, 0.35)
            self.play(LaggedStart(*[FadeIn(s) for s in stack], lag_ratio=0.3), FadeIn(stack_tag))
            self.cue()
            x = Dot(CROSS, radius=0.12, color=ACCENT)
            x_tag = label("$x$", 0.85, ACCENT).next_to(x, DOWN + LEFT, 0.08)
            steps = [np.array(d, float) for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]
            nbrs = VGroup(*[Dot(CROSS + ARM * d, radius=0.09, color=INK) for d in steps])
            self.play(FadeIn(x), FadeIn(x_tag), FadeIn(nbrs))
            self.cue()
            carried = VGroup(*[Arrow(CROSS + ARM * d, CROSS, buff=0.18, color=ACCENT,
                                     stroke_width=4, tip_length=0.18) for d in steps])
            u_tag = label("$U_p$", 0.75, ACCENT).next_to(carried[0], UP, 0.12)
            self.play(LaggedStart(*[Create(a) for a in carried], lag_ratio=0.2), FadeIn(u_tag),
                      run_time=1.4)
            self.cue()
            weights = VGroup()
            for d in steps:
                w = box("$W_p$", INK, 0.75, 0.5).move_to(CROSS + 0.55 * ARM * d)
                weights.add(w)
            self.play(FadeOut(u_tag), LaggedStart(*[FadeIn(w) for w in weights], lag_ratio=0.2))
            self.cue()
            layer = tex("psi'_o (x) = sum_p sum_i W_(p, o i) thin U_p (x) thin psi_i (x + p)",
                        1.0).move_to(2.35 * DOWN)
            self.play(Flash(x, color=ACCENT, line_length=0.3), FadeIn(layer))

        with self.beat():
            self.play(FadeOut(VGroup(stack, stack_tag, x, x_tag, nbrs, carried, weights)),
                      FadeOut(title), layer.animate.move_to(1.9 * UP))
            spin = label("$W_p$: acts on spin, a learned $4 times 4$ matrix", 0.85, INK)
            spin.move_to(0.7 * UP)
            self.play(FadeIn(spin), run_time=self.segment_seconds())
            self.cue()
            gauge = label("$U_p$: acts on the gauge index", 0.85, INK).move_to(0.1 * DOWN)
            self.play(FadeIn(gauge))
            self.cue()
            turn = tex("psi(x) -> G_x psi(x), quad U_p (x) -> G_x U_p (x) G_(x+p)^dagger", 0.95)
            turn.move_to(1.1 * DOWN)
            self.play(FadeIn(turn))
            self.cue()
            verdict = label("every term turns like $psi(x)$: equivariant for any weights", 0.9,
                            ACCENT).move_to(2.2 * DOWN)
            self.play(FadeIn(verdict), Indicate(layer, color=ACCENT, scale_factor=1.04))

        boxes = VGroup(*[box(f"${a} -> {b}$") for a, b in WIDTHS]).arrange(RIGHT, buff=0.32)
        source = label("$psi$", 0.9, INK)
        target = label("$K psi$", 0.9, ACCENT)
        VGroup(source, boxes, target).arrange(RIGHT, buff=0.4).move_to(2.3 * UP)
        arrows = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.05, color=MUTED,
                                stroke_width=3, tip_length=0.1,
                                max_tip_length_to_length_ratio=0.5)
                          for a, b in zip([source, *boxes], [*boxes, target])])
        arrows[-1].set_color(ACCENT)
        rings = diamond(np.array([-3.0, -1.0, 0.0]))
        centre = Dot(rings[0][0].get_center(), radius=0.08, color=ACCENT)
        with self.beat():
            self.play(*[FadeOut(m) for m in self.mobjects])
            self.play(FadeIn(source), LaggedStart(*[FadeIn(b) for b in boxes], lag_ratio=0.2),
                      FadeIn(arrows), FadeIn(target), run_time=self.segment_seconds())
            self.cue()
            self.play(Indicate(boxes[0][1], color=ACCENT), Indicate(boxes[-1][1], color=ACCENT))
            self.cue()
            self.play(FadeIn(rings[0]), FadeIn(centre))
            for k in range(1, REACH + 1):
                self.play(Indicate(boxes[k - 1], color=ACCENT, scale_factor=1.06),
                          FadeIn(rings[k].copy().set_color(ACCENT)), FadeIn(rings[k]),
                          run_time=0.4)
            self.cue()
            reach = label(f"output at $x$: every site within {REACH} links", 0.85, ACCENT)
            reach.next_to(rings[REACH], RIGHT, 0.6).shift(0.2 * DOWN)
            self.play(FadeIn(reach))

        with self.beat():
            self.play(*[FadeOut(m) for m in self.mobjects])
            linear = label("no nonlinearity", 1.0, INK).to_edge(UP, 0.6)
            self.play(FadeIn(linear), run_time=self.segment_seconds())
            self.cue()
            matrix = label("$K psi$ is linear in $psi$: $K$ is a fixed matrix for CG", 0.85,
                           MUTED).move_to(2.1 * UP)
            self.play(FadeIn(matrix))
            self.cue()
            paths = tex("K = sum_(\"paths\" P, thin |P| <= 8) W_P thin U_P", 1.0).move_to(1.0 * UP)
            along = label("$U_P$: the product of the links along $P$", 0.8, MUTED)
            along.next_to(paths, DOWN, 0.3)
            self.play(FadeIn(paths), FadeIn(along))
            self.cue()
            hopping = tex("D^(-1) = 1/(m_0 + 2r) sum_(n = 0)^infinity (kappa H)^n", 1.0)
            hopping.move_to(0.9 * DOWN + 2.0 * LEFT)
            cut = label("$K$: learned, cut at eight hops", 0.8, ACCENT).next_to(hopping, RIGHT, 0.4)
            self.play(FadeIn(hopping))
            self.play(FadeIn(cut))
            self.cue()
            result = tex("K approx D^(-1) => M = K K^dagger approx (D^dagger D)^(-1)", 1.05,
                         ACCENT).move_to(2.3 * DOWN)
            self.play(FadeIn(result, shift=0.2 * UP))
        self.play(*[FadeOut(m) for m in self.mobjects])
