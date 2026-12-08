import numpy as np
from manim import (
    DOWN,
    LEFT,
    UP,
    Arrow,
    Create,
    FadeIn,
    FadeOut,
    Indicate,
    MoveAlongPath,
    Rotate,
    Transform,
    VGroup,
)

from video.lattice import dial, link, links, sites
from video.style import ACCENT, INK, MUTED, Narrated, label

N, SPACING = 5, 1.15
RNG = np.random.default_rng(4)


class S01Lattice(Narrated):
    SCENE = "s01"

    def construct(self) -> None:
        dots, pos = sites(N, SPACING)
        VGroup(dots).shift(1.8 * LEFT)
        for k in pos:
            pos[k] = pos[k] + 1.8 * LEFT
        arrows = links(pos, N)
        def place(m, y):
            return m.move_to([1.2 + m.width / 2, y, 0])


        with self.beat():
            self.play(FadeIn(dots, lag_ratio=0.04), run_time=self.segment_seconds())
            self.cue()
            matter = place(label("matter $psi(x)$ on the sites", 0.85, INK), 1.6)
            self.play(FadeIn(matter), Indicate(dots, color=ACCENT, scale_factor=1.15))
            self.cue()
            field = place(label("the field on the links", 0.85, INK), 0.6)
            self.play(Create(arrows, lag_ratio=0.02), FadeIn(field), run_time=2.0)
            self.cue()
            hot = link(pos[(1, 2)], pos[(2, 2)], ACCENT, 6)
            tag = place(label("$U in \"SU\"(3)$, a $3 times 3$ matrix", 0.85, ACCENT), -0.4)
            self.play(FadeIn(hot), FadeIn(tag))

        dials = VGroup(*[dial(p, RNG.uniform(0, 2 * np.pi)) for p in pos.values()])
        with self.beat():
            self.play(FadeOut(VGroup(matter, field, tag, hot)))
            self.cue()
            self.play(FadeOut(dots), FadeIn(dials, lag_ratio=0.02))
            question = place(label("which frame is the right one?", 0.85, MUTED), 1.0)
            self.play(FadeIn(question))
            self.cue()
            self.play(*[Rotate(d[1], RNG.uniform(-0.6, 0.6), about_point=d[0].get_center())
                        for d in dials], run_time=1.2)
            self.cue()
            gauge = label("gauge transformation: \\ every frame turns on its own", 0.85, ACCENT)
            place(gauge, -0.1)
            self.play(FadeIn(gauge),
                      *[Rotate(d[1], RNG.uniform(-2.5, 2.5), about_point=d[0].get_center())
                        for d in dials], run_time=2.0)
            self.cue()
            same = place(label("the physics must not change", 0.85, INK), -1.3)
            self.play(FadeIn(same))

        a, b = pos[(1, 2)], pos[(2, 2)]
        with self.beat():
            keep = VGroup(dials[7], dials[12])  # sites (1, 2) and (2, 2)
            others = VGroup(*[d for k, d in enumerate(dials) if k not in (7, 12)])
            self.play(FadeOut(VGroup(question, gauge, same)), others.animate.set_opacity(0.2),
                      arrows.animate.set_opacity(0.25))
            psi = Arrow(b, b + 0.75 * np.array([np.cos(1.1), np.sin(1.1), 0]), buff=0,
                        color=ACCENT, stroke_width=6, tip_length=0.16)
            psi_tag = label("$psi$", 0.9, ACCENT).next_to(psi.get_end(), UP, 0.08)
            self.play(Indicate(keep, color=ACCENT), FadeIn(psi), FadeIn(psi_tag))
            self.cue()
            carrier = VGroup(psi.copy())
            path = link(b, a).set_opacity(0)
            self.add(carrier)
            self.play(MoveAlongPath(carrier, path), FadeOut(psi_tag), run_time=1.6)
            self.cue()
            turned = Arrow(a, a + 0.75 * np.array([np.cos(2.3), np.sin(2.3), 0]), buff=0,
                           color=ACCENT, stroke_width=6, tip_length=0.16)
            self.play(Transform(carrier, turned), FadeIn(link(b, a, ACCENT, 6)), run_time=1.4)
            self.cue()
            msg = place(label("parallel transport: message $= U psi$", 0.85, ACCENT), 1.0)
            self.play(FadeIn(msg))
            self.cue()
            gnn = label("= one message of a graph \\ neural network along an edge", 0.85, INK)
            gnn.next_to(msg, DOWN, buff=0.4).align_to(msg, LEFT)
            self.play(FadeIn(gnn))
        self.play(*[FadeOut(m) for m in self.mobjects])
