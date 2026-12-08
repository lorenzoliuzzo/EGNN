import numpy as np
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arc,
    Circumscribe,
    FadeIn,
    FadeOut,
    Indicate,
    Rotate,
    Transform,
    VGroup,
)

from video.lattice import dial, link
from video.style import ACCENT, INK, MUTED, Narrated, label, tex

S = 3.0
CORNER = {"A": np.array([-S / 2, -S / 2, 0]), "B": np.array([S / 2, -S / 2, 0]),
          "C": np.array([S / 2, S / 2, 0]), "D": np.array([-S / 2, S / 2, 0])}
SHIFT = 3.3 * LEFT + 0.2 * DOWN
# forward links (src, dst) with their U(1) angles in degrees; the loop A-B-C-D-A runs
# with AB and BC and against DC and AD
LINKS = [("A", "B", 40), ("B", "C", 75), ("D", "C", 20), ("A", "D", 30)]
SIGNS = [1, 1, -1, -1]
TURN = {"A": 50, "B": -30, "C": 80, "D": -60}


def wrap(deg: float) -> int:
    return int((deg + 180) % 360 - 180)


def plaquette(angles: list[int]) -> int:
    return wrap(sum(s * a for s, a in zip(SIGNS, angles)))


class S02Invariance(Narrated):
    SCENE = "s02"

    def construct(self) -> None:
        pos = {k: v + SHIFT for k, v in CORNER.items()}
        dials = {k: dial(p, np.pi / 2, 0.32) for k, p in pos.items()}
        arrows = VGroup(*[link(pos[a], pos[b], MUTED, 4) for a, b, _ in LINKS])
        before = [a for _, _, a in LINKS]
        after = [wrap(a + TURN[dst] - TURN[src]) for src, dst, a in LINKS]

        def tags(angles: list[int], color: str = INK) -> VGroup:
            group = VGroup()
            for (src, dst, _), angle, k in zip(LINKS, angles, range(4)):
                mid = (pos[src] + pos[dst]) / 2
                out = mid - SHIFT
                direction = out / np.linalg.norm(out)
                tag = label(f"$theta_{k + 1} = {angle} degree$", 0.75, color)
                gap = 0.3 + (tag.width / 2 if abs(direction[0]) > 0.5 else tag.height / 2)
                group.add(tag.move_to(mid + gap * direction))
            return group

        def place(m, y):
            return m.move_to([0.2 + m.width / 2, y, 0])

        with self.beat():
            self.play(*[FadeIn(d) for d in dials.values()], run_time=self.segment_seconds())
            self.cue()
            angle_tags = tags(before)
            self.play(FadeIn(arrows), FadeIn(angle_tags))
            self.cue()
            self.play(*[Rotate(dials[k][1], np.deg2rad(TURN[k]), about_point=pos[k])
                        for k in pos], run_time=1.8)
            self.cue()
            self.play(Transform(angle_tags, tags(after, ACCENT)), run_time=1.2)
            self.cue()
            loop = Arc(radius=0.75, start_angle=-np.pi / 2, angle=1.8 * np.pi, color=ACCENT,
                       stroke_width=4).move_arc_center_to(SHIFT).add_tip(tip_length=0.18)
            rule = place(tex("theta_P = theta_1 + theta_2 - theta_3 - theta_4", 1.05), 1.6)
            self.play(FadeIn(loop), FadeIn(rule))
            self.cue()
            was = place(label(f"before the turns: $theta_P = {plaquette(before)} degree$",
                              0.85, MUTED), 0.4)
            now = place(label(f"after the turns: $theta_P = {plaquette(after)} degree$",
                              0.85, ACCENT), -0.4)
            self.play(FadeIn(was))
            self.play(FadeIn(now), Circumscribe(now, color=ACCENT))

        with self.beat():
            name = label("plaquette", 0.9, ACCENT).move_to(SHIFT + 0.0 * UP)
            self.play(FadeOut(loop), FadeOut(VGroup(was, now)), FadeIn(name))
            self.cue()
            action = place(tex("S = beta sum_P (1 - cos theta_P)", 1.1), -0.6)
            self.play(FadeIn(action, shift=0.2 * RIGHT))
            self.cue()
            verdict = place(label("gauge invariant by construction", 0.9, ACCENT), -1.7)
            self.play(FadeIn(verdict), Indicate(action, color=ACCENT))
        self.play(*[FadeOut(m) for m in self.mobjects])
