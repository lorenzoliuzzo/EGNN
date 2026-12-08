"""Lattice drawings shared by the scenes: sites, links, frame dials and the stencil of K."""

import numpy as np
from manim import (
    Arc,
    Arrow,
    Circle,
    CubicBezier,
    Dot,
    Line,
    VGroup,
)

from video.style import ACCENT, INK, MUTED


def sites(n: int = 5, spacing: float = 1.1) -> tuple[VGroup, dict]:
    """An n×n grid of site dots centred on the origin, and their positions by (i, j)."""
    pos = {}
    dots = VGroup()
    off = (n - 1) / 2
    for i in range(n):
        for j in range(n):
            p = np.array([(i - off) * spacing, (j - off) * spacing, 0.0])
            pos[(i, j)] = p
            dots.add(Dot(p, radius=0.07, color=INK))
    return dots, pos


def link(a: np.ndarray, b: np.ndarray, color: str = MUTED, width: float = 3) -> Arrow:
    return Arrow(a, b, buff=0.14, color=color, stroke_width=width, tip_length=0.14,
                 max_tip_length_to_length_ratio=0.2)


def links(pos: dict, n: int, color: str = MUTED) -> VGroup:
    """One arrow per forward link: +x and +y from every site that has a neighbour."""
    group = VGroup()
    for (i, j), p in pos.items():
        if i + 1 < n:
            group.add(link(p, pos[(i + 1, j)], color))
        if j + 1 < n:
            group.add(link(p, pos[(i, j + 1)], color))
    return group


def dial(center: np.ndarray, angle: float = 0.0, radius: float = 0.26,
         color: str = INK) -> VGroup:
    """A site's internal frame: a circle with a needle at `angle`."""
    ring = Circle(radius=radius, color=MUTED, stroke_width=2).move_to(center)
    tip = center + radius * 0.85 * np.array([np.cos(angle), np.sin(angle), 0.0])
    needle = Line(center, tip, color=color, stroke_width=4)
    return VGroup(ring, needle)


def stencil(center: np.ndarray, spacing: float = 0.8) -> tuple[VGroup, VGroup, VGroup]:
    """The sites within distance 2 of x, the straight paths and the curved corner paths of K."""
    nodes = VGroup()
    for i in range(-2, 3):
        for j in range(-2, 3):
            if abs(i) + abs(j) <= 2:
                nodes.add(Circle(radius=0.07, color=MUTED, stroke_width=2)
                          .move_to(center + spacing * np.array([i, j, 0.0])))
    straight = VGroup()
    for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        v = np.array([*d, 0.0])
        straight.add(Arrow(center, center + 2 * spacing * v, buff=0.12, color=ACCENT,
                           stroke_width=4, tip_length=0.16))
    corners = VGroup()
    for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        end = center + spacing * np.array([dx, dy, 0.0]) * 0.88
        for ctrl in (np.array([dx, 0.15 * dy, 0.0]), np.array([0.15 * dx, dy, 0.0])):
            c = center + spacing * ctrl
            start = center + 0.18 * spacing * (ctrl / np.linalg.norm(ctrl))
            corners.add(CubicBezier(start, c, c, end, color=MUTED, stroke_width=2.5))
    return nodes, straight, corners


def turn_arc(center: np.ndarray, radius: float, start: float, delta: float,
             color: str = ACCENT) -> Arc:
    return Arc(radius=radius, start_angle=start, angle=delta, color=color,
               stroke_width=3).move_arc_center_to(center)
