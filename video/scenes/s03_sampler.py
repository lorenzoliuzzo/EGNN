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
    LaggedStart,
    RoundedRectangle,
    VGroup,
)
from scipy.special import i0, i1

from video.style import (
    ACCENT,
    INK,
    MUTED,
    RULE,
    Narrated,
    axes,
    error_bars,
    fmt,
    label,
    number,
    polyline,
    show_axes,
    tex,
)

CENTER = 3.9 * LEFT + 0.2 * DOWN
R = 0.9  # phase-space units per scene unit is 1/R


def leapfrog(q: float, p: float, eps: float, n: int) -> list[tuple[float, float]]:
    out = [(q, p)]
    p -= eps / 2 * q
    for k in range(n):
        q += eps * p
        p -= (eps if k < n - 1 else eps / 2) * q
        out.append((q, p))
    return out


def place(m, y):
    return m.move_to([-0.4 + m.width / 2, y, 0])


def aside(m, y):
    return m.move_to([0.6 + m.width / 2, y, 0])


class S03Sampler(Narrated):
    SCENE = "s03"

    def construct(self) -> None:
        rings = VGroup(*[Circle(radius=R * r, color=RULE, stroke_width=2).move_to(CENTER)
                         for r in (0.6, 1.2, 1.8, 2.4)])
        q_ax = Arrow(CENTER + 2.6 * LEFT, CENTER + 2.6 * RIGHT, buff=0, color=MUTED,
                     stroke_width=2, tip_length=0.15)
        p_ax = Arrow(CENTER + 2.6 * DOWN, CENTER + 2.6 * UP, buff=0, color=MUTED,
                     stroke_width=2, tip_length=0.15)
        q_lab = label("field $phi$", 0.75, MUTED).next_to(q_ax.get_end(), DOWN, 0.15)
        p_lab = label("momentum $p$", 0.75, MUTED).next_to(p_ax.get_end(), RIGHT, 0.15)

        def at(q: float, p: float) -> np.ndarray:
            return CENTER + R * np.array([q, p, 0.0])

        q0, p0 = 1.3, 1.5
        with self.beat():
            self.play(FadeIn(VGroup(rings, q_ax, p_ax, q_lab, p_lab)),
                      run_time=self.segment_seconds())
            self.cue()
            start = Dot(at(q0, 0), radius=0.09, color=INK)
            self.play(FadeIn(start))
            kick = Arrow(at(q0, 0), at(q0, p0), buff=0, color=ACCENT, stroke_width=4,
                         tip_length=0.15)
            self.play(Create(kick), start.animate.move_to(at(q0, p0)))
            self.cue()
            steps = leapfrog(q0, p0, 0.35, 7)
            dots = VGroup(*[Dot(at(q, p), radius=0.06, color=ACCENT) for q, p in steps[1:]])
            self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in dots], lag_ratio=0.3),
                      run_time=2.2)
            self.cue()
            test = place(tex("\"accept with\" min(1, e^(-Delta H))", 1.05), 1.4)
            self.play(FadeIn(test))
            note = place(label("corrects the integrator's error", 0.8, MUTED), 0.6)
            self.play(FadeIn(note))

        with self.beat():
            exact = place(label("exact for any step size", 0.9, ACCENT), -0.3)
            self.play(FadeIn(exact))
            self.cue()
            self.play(*[FadeOut(m) for m in self.mobjects])
            ax, labels = axes([0, 3, 1], [0, 0.9, 0.3], "coupling $beta$",
                              "plaquette $chevron.l cos theta_P chevron.r$",
                              x_length=6.2, y_length=4.4)
            VGroup(ax, labels).move_to(3.0 * LEFT + 0.2 * UP)
            self.play(show_axes(ax, labels))
            self.cue()
            beta = np.linspace(0.02, 3, 120)
            curve = polyline(ax, beta, i1(beta) / i0(beta), color=INK, width=3)
            tag = label("exact: $I_1(beta) slash I_0(beta)$", 0.8, INK)
            tag.next_to(ax.c2p(2.0, 0.72), UP + LEFT, 0.1)
            self.play(Create(curve), FadeIn(tag), run_time=1.6)
            self.cue()
            point = error_bars(ax, [1.0], [number("quoted.u1_plaquette_b1")],
                               [_err("quoted.u1_plaquette_b1")], ACCENT, k=1.0)
            value = aside(label(f"HMC at $beta = 1$: {fmt('quoted.u1_plaquette_b1', 'pm.4f')}",
                                0.8, ACCENT), 1.2)
            ref = aside(label(f"exact: {fmt('quoted.u1_plaquette_b1_exact', '.4f')}", 0.8, INK),
                        0.6)
            self.play(FadeIn(point, scale=0.5), FadeIn(value), FadeIn(ref))
            self.cue()
            worst = label(f"largest deviation over \\ $beta in [0.25, 3]$: "
                          f"{fmt('quoted.u1_max_dev_sigma', '.1f')} $sigma$", 0.8, MUTED)
            aside(worst, -0.2)
            self.play(FadeIn(worst))

        su2 = result_card("SU(2) in 3D, $beta = 0.5$", [
            (f"plaquette {fmt('quoted.su2_plaquette_b05', 'pm.4f')}", INK),
            ("strong coupling $beta slash 4 = 0.125$", MUTED),
        ])
        ew = result_card("electroweak: SU(2)×U(1) + Higgs", [
            ("photon mass: 0", INK),
            (f"$rho =$ {fmt('quoted.ew_rho', 'pm.4f')}", INK),
            (f"$M_W slash M_Z =$ {fmt('quoted.ew_mw_over_mz', '.4f')}", ACCENT),
            (f"$cos theta_W =$ {fmt('quoted.ew_cos_theta_w', '.4f')}", MUTED),
        ])
        VGroup(su2, ew).arrange(RIGHT, buff=0.5, aligned_edge=UP).move_to(0.35 * DOWN)
        with self.beat():
            self.play(*[FadeOut(m) for m in self.mobjects])
            more = label("the same graph, other gauge groups", 1.0, INK).to_edge(UP, 0.8)
            self.play(FadeIn(more), run_time=self.segment_seconds())
            self.cue()
            self.play(FadeIn(su2[0]), FadeIn(su2[1]), FadeIn(su2[2]))
            self.play(FadeIn(su2[3]))
            self.cue()
            self.play(FadeIn(ew[0]), FadeIn(ew[1]))
            self.cue()
            self.play(FadeIn(ew[2]))
            self.cue()
            self.play(FadeIn(ew[3]), FadeIn(ew[4]))
            self.play(FadeIn(ew[5]))
        self.play(*[FadeOut(m) for m in self.mobjects])


def result_card(title: str, lines: list[tuple[str, str]]) -> VGroup:
    """A framed card: its frame, its title, then one mobject per line, in that order."""
    head = label(title, 0.85, INK)
    rows = [label(text, 0.8, color) for text, color in lines]
    body = VGroup(head, *rows).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
    frame = RoundedRectangle(width=body.width + 0.7, height=body.height + 0.6,
                             corner_radius=0.12, color=MUTED, stroke_width=2)
    body.move_to(frame)
    return VGroup(frame, head, *rows)


def _err(key: str) -> float:
    from video.style import read_numbers

    return read_numbers()[key]["err"]
