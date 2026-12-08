from manim import DOWN, LEFT, UP, FadeIn, FadeOut, RoundedRectangle, VGroup

from video.style import ACCENT, INK, MUTED, Narrated, label

TESTS = [
    ("fewer iterations toward $m_c$", "holds if the median count drops near $m_c$"),
    ("gauge rotation", "the network keeps its gain; a plain CNN loses it"),
    ("transfer", "trained at $L = 8$, still helps at $L = 32$"),
    ("exactness", "ensemble unchanged within errors"),
]


def card(k: int, claim: str, check: str) -> VGroup:
    frame = RoundedRectangle(width=12.6, height=0.95, corner_radius=0.1, color=MUTED,
                             stroke_width=2)
    head = label(f"{k} · {claim}", 0.85, INK)
    body = label(check, 0.75, MUTED)
    head.move_to(frame.get_left() + [0.35 + head.width / 2, 0, 0])
    body.move_to(frame.get_left() + [5.0 + body.width / 2, 0, 0])
    return VGroup(frame, head, body)


class S06Next(Narrated):
    SCENE = "s06"

    def construct(self) -> None:
        title = label("*what is measured next*", 1.15, INK).to_edge(UP, 0.7)
        cards = VGroup(*[card(k + 1, *t) for k, t in enumerate(TESTS)])
        cards.arrange(DOWN, buff=0.3).next_to(title, DOWN, 0.6)
        fixed = label("each pass condition is fixed before the run", 0.8, ACCENT)
        fixed.next_to(cards, DOWN, 0.45).align_to(cards, LEFT)

        with self.beat():
            self.play(FadeIn(title), run_time=self.segment_seconds())
            self.cue()
            self.play(FadeIn(fixed))
            for c in cards:
                self.cue()
                self.play(FadeIn(c, shift=0.2 * LEFT))
                c[0].set_stroke(ACCENT)
        self.play(*[FadeOut(m) for m in self.mobjects])
