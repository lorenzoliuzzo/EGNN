from manim import DOWN, UP, Create, FadeIn, FadeOut, LaggedStart, RoundedRectangle, VGroup, Write

from video.lattice import links, sites
from video.style import ACCENT, INK, MUTED, Narrated, label


def card(title: str, body: str, accent: bool = False) -> VGroup:
    box = RoundedRectangle(width=5.8, height=1.15, corner_radius=0.12,
                           color=ACCENT if accent else MUTED, stroke_width=2.5)
    head = label(title, 0.85, ACCENT if accent else INK)
    text = label(body, 0.7, MUTED)
    VGroup(head, text).arrange(DOWN, buff=0.14).move_to(box)
    return VGroup(box, head, text)


class S00Title(Narrated):
    SCENE = "s00"

    def construct(self) -> None:
        title = label("*A network that cannot bias the physics*", 1.6, INK).to_edge(UP, buff=0.8)
        sub = label("gauge-equivariant message passing for lattice gauge theory", 0.95, MUTED)
        sub.next_to(title, DOWN, buff=0.3)
        dots, pos = sites(5, 0.75)
        grid = VGroup(dots, links(pos, 5)).next_to(sub, DOWN, buff=0.6)

        with self.beat():
            self.play(Write(title), run_time=1.5)
            self.play(FadeIn(sub, shift=0.2 * UP))
            self.cue()
            self.play(FadeIn(grid[0], lag_ratio=0.05), run_time=self.segment_seconds())
            self.cue()
            self.play(Create(grid[1], lag_ratio=0.03), run_time=2.0)

        cards = VGroup(
            card("1 · a theory on a graph", "messages are transports"),
            card("2 · an exact sampler", "checked against exact results"),
            card("3 · where the time goes", "the Dirac solve"),
            card("4 · a network", "that cannot bias it", accent=True),
            card("5 · what it buys", "measured on unseen lattices", accent=True),
        ).arrange_in_grid(rows=3, cols=2, buff=(0.4, 0.18)).move_to(DOWN * 0.95)
        with self.beat():
            self.play(FadeOut(grid), sub.animate.set_opacity(0.6))
            for c in cards:
                self.cue()
                self.play(FadeIn(c, shift=0.2 * UP))
        self.play(LaggedStart(*[FadeOut(m) for m in (cards, sub, title)], lag_ratio=0.1))
