"""Shared look, data access and narration timing for every scene of the video.

A scene subclasses `Narrated`, sets `SCENE = "sNN"` (its section in video/script.md) and
wraps each step in `with self.beat():`. A beat takes the next narration paragraph, adds it
as a subtitle (manim writes the .srt next to the video) and lasts at least as long as the
paragraph takes to say, so a voice-over recorded from the script fits the picture.
"""

import hashlib
import json
import os
import re
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from manim import (
    DOWN,
    LEFT,
    Axes,
    Circle,
    Dot,
    Line,
    Scene,
    SVGMobject,
    Text,
    VGroup,
    VMobject,
)

__all__ = [
    "ACCENT",
    "COOL",
    "GOLD",
    "INK",
    "MUTED",
    "PAPER",
    "RULE",
    "SAFE_BOTTOM",
    "VIOLET",
    "Narrated",
    "axes",
    "color_for_l",
    "error_bars",
    "fmt",
    "label",
    "load_result",
    "number",
    "polyline",
    "show_axes",
    "tex",
    "value_text",
]

RESULTS = Path(__file__).resolve().parent.parent / "results"


def read_numbers() -> dict:
    """The flat dictionary of every quoted number, written by benchmarks/exam_pipeline.py."""
    return json.loads((RESULTS / "numbers.json").read_text())


def load_result(name: str) -> dict:
    """A benchmark's raw results, e.g. load_result("cg_cost") -> results/cg_cost.json."""
    return json.loads((RESULTS / f"{name}.json").read_text())

VIDEO = Path(__file__).resolve().parent
SCRIPT = VIDEO / "script.md"
NARRATION = VIDEO / "narration"
# VIDEO_VOICE=<name> times every scene on video/narration/<name>/timings.json, the measured
# cues of a spoken voice-over (see video/narration.py); unset, on WORDS_PER_SECOND.
VOICE = os.environ.get("VIDEO_VOICE")
CACHE = VIDEO / ".typst-cache"

# VIDEO_THEME=dark renders the same scenes light-on-dark; the light theme is the report's.
THEME = os.environ.get("VIDEO_THEME", "light")
if THEME == "dark":
    PAPER, INK, MUTED, RULE, ACCENT = "#141716", "#EDEAE2", "#8E9C94", "#343D38", "#E87D52"
    COOL, GOLD, VIOLET = "#58B4B8", "#E6B85C", "#A58AD8"
else:
    # src/plotting.py's palette, copied so the video does not depend on src/;
    # tests/test_plotting.py fails if the copy drifts
    PAPER = "#FBFAF7"
    INK, MUTED, RULE, ACCENT = "#1B1F1C", "#6E7A70", "#D3DCD5", "#B4552F"
    COOL, GOLD, VIOLET = "#24747A", "#B37E18", "#6C4FA8"

# src/plotting.color_for_l: viridis over log2 L in [8, 64], span (0.05, 0.80); checked by
# tests/test_plotting.py
_L_COLORS = {8: "#471365", 16: "#355f8d", 32: "#1e9c89", 64: "#7ad151"}


def color_for_l(lattice_size: int) -> str:
    """The report's colour for L; on the dark theme lifted towards white so L = 8 stays visible."""
    base = _L_COLORS[lattice_size]
    if THEME != "dark":
        return base
    rgb = np.array([int(base[i : i + 2], 16) for i in (1, 3, 5)], float)
    lifted = rgb + 0.35 * (255 - rgb)
    return "#" + "".join(f"{round(c):02x}" for c in lifted)


def legible(size: float) -> float:
    """The drawn size of text asked for at `size`: small text grows most (ticks at 0.6 by
    about 40%, body text at 0.85 by 20%) and titles at 1.6 not at all, so it reads on a
    phone without the large type outgrowing the frame."""
    return size + 0.25 * min(max((1.6 - size) / 1.0, 0.0), 1.0)


# The bottom of the frame is the subtitle strip: nothing a scene draws goes below this.
SAFE_BOTTOM = -3.0

WORDS_PER_SECOND = 2.5
BEAT_PAUSE = 0.8 if VOICE else 0.5  # the breath between paragraphs

_numbers = read_numbers()


# --- numbers -------------------------------------------------------------------------------


def number(key: str) -> float:
    value = _numbers[key]
    return value["value"] if isinstance(value, dict) else value


def fmt(key: str, spec: str = ".3f") -> str:
    """`fmt(key)` -> "0.907"; spec "pm.2f" -> "1.01 ± 0.02"; "%.1f" -> "1.8%"; ".0f" -> "4096"; "sig2" -> "21,000"."""
    value = _numbers[key]
    if spec.startswith("pm"):
        return f"{value['value']:{spec[2:]}} ± {value['err']:{spec[2:]}}"
    v = number(key)
    if spec.startswith("%"):
        return f"{100 * v:{spec[1:]}}%"
    if spec == "sig2":
        return f"{float(f'{v:.2g}'):,.0f}"
    return f"{v:{spec}}"


def resolve(text: str) -> str:
    """Replace {key} or {key:spec} in narration with the number from numbers.json."""
    return re.sub(
        r"\{([\w.+-]+)(?::([\w.%]+))?\}", lambda m: fmt(m.group(1), m.group(2) or ".3f"), text
    )


def script_beats(scene: str) -> list[str]:
    sections = re.split(r"^## ", SCRIPT.read_text(), flags=re.MULTILINE)
    for section in sections:
        head, _, body = section.partition("\n")
        if head.split()[0:1] == [scene]:
            paragraphs = [" ".join(p.split()) for p in body.strip().split("\n\n")]
            return [resolve(p) for p in paragraphs if p and not p.startswith(">")]
    raise KeyError(f"no section '## {scene}' in {SCRIPT}")


# --- typography: Typst for equations and labels, same fonts as the report -----------------

_PREAMBLE = (
    "#set page(width: auto, height: auto, margin: 1pt, fill: none)\n"
    '#set text(font: "New Computer Modern", size: 10pt)\n'
    '#show math.equation: set text(font: "New Computer Modern Math")\n'
)


def _typst_svg(source: str) -> Path:
    CACHE.mkdir(exist_ok=True)
    digest = hashlib.sha1(source.encode()).hexdigest()[:16]
    svg = CACHE / f"{digest}.svg"
    if not svg.exists():
        typ = CACHE / f"{digest}.typ"
        typ.write_text(_PREAMBLE + source)
        run = subprocess.run(
            ["typst", "compile", str(typ), str(svg)], capture_output=True, text=True, check=False
        )
        if run.returncode != 0:
            raise ValueError(f"Typst cannot compile {source!r}:\n{run.stderr}")
    return svg


def _from_typst(source: str, size: float, color: str) -> SVGMobject:
    mob = SVGMobject(str(_typst_svg(source)), height=None)
    # 10 pt Typst text -> size 1 is about the height of 0.3 manim units per line of text.
    scale = legible(size) * 0.042
    mob.scale(scale)
    for part in mob.family_members_with_points():
        if part.get_fill_opacity() == 0 and part.get_stroke_width() > 0:
            # A stroked line, e.g. a fraction bar: manim stroke width 1 is 0.01 units wide.
            part.set_stroke(color, width=part.get_stroke_width() * scale * 100, opacity=1)
        else:
            part.set_fill(color, opacity=1).set_stroke(width=0)
    return mob


def tex(math: str, size: float = 1.0, color: str = INK) -> SVGMobject:
    """Display maths in Typst syntax, e.g. tex("H = -J sum_i Z_i Z_(i+1) - h sum_i X_i")."""
    return _from_typst(f"$ {math} $", size, color)


def label(body: str, size: float = 0.8, color: str = INK) -> SVGMobject:
    """Short text (may contain inline $maths$) in the report's font: axis labels, tags."""
    return _from_typst(body, size, color)


def value_text(body: str, size: float = 0.8, color: str = ACCENT) -> Text:
    """Text that changes every frame (a live counter): Pango, not Typst, for speed."""
    return Text(body, font="Noto Serif", font_size=34 * legible(size), color=color)


# --- plots ---------------------------------------------------------------------------------


def axes(
    x_range: list[float],
    y_range: list[float],
    x_label: str,
    y_label: str,
    *,
    x_length: float = 8.0,
    y_length: float = 4.5,
    log_y: bool = False,
    tick_format: str = "{:g}",
    x_tick=None,
) -> tuple[Axes, VGroup]:
    """Axes in the report's style with Typst tick labels; labels may contain $maths$.

    With log_y, y_range is in decades (e.g. [-14, 0, 2]) and ticks read 10^k; plot
    log10 of the data with `polyline(ax, x, np.log10(y))`. `x_tick(v)` overrides the text
    of an x tick, e.g. to label a reversed axis.
    """
    ax = Axes(
        x_range=x_range,
        y_range=y_range,
        x_length=x_length,
        y_length=y_length,
        tips=False,
        axis_config={"color": MUTED, "stroke_width": 2, "tick_size": 0.06},
    )
    ticks = VGroup()
    for v in np.arange(x_range[0], x_range[1] + 1e-9, x_range[2]):
        ticks.add(
            label(x_tick(v) if x_tick else tick_format.format(v), 0.6, MUTED)
            .next_to(ax.c2p(v, y_range[0]), DOWN, 0.15)
        )
    for v in np.arange(y_range[0], y_range[1] + 1e-9, y_range[2]):
        body = f"$10^({v:g})$" if log_y else tick_format.format(v)
        ticks.add(label(body, 0.6, MUTED).next_to(ax.c2p(x_range[0], v), LEFT, 0.15))
    x_lab = label(x_label, 0.75, MUTED).next_to(ax.x_axis, DOWN, buff=0.55)
    y_lab = label(y_label, 0.75, MUTED).rotate(np.pi / 2)
    y_lab.next_to(ax.c2p(x_range[0], (y_range[0] + y_range[1]) / 2), LEFT, buff=0.75)
    return ax, VGroup(ticks, x_lab, y_lab)


def show_axes(ax: Axes, labels: VGroup | None = None):
    """Draw x and y axes simultaneously (lag_ratio=0) instead of Manim's delayed y-axis."""
    from manim import AnimationGroup, Create, FadeIn

    anims = [Create(ax.x_axis), Create(ax.y_axis)]
    if labels is not None:
        anims.append(FadeIn(labels))
    return AnimationGroup(*anims, lag_ratio=0)


def polyline(
    ax: Axes, x: np.ndarray, y: np.ndarray, color: str = INK, width: float = 3
) -> VMobject:
    """Data drawn point to point, never smoothed: the cusps are kinks. NaNs are skipped."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    line = VMobject(color=color, stroke_width=width)
    line.set_points_as_corners([ax.c2p(a, b) for a, b in zip(x[keep], y[keep])])
    return line


def error_bars(
    ax: Axes,
    x: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    color: str = ACCENT,
    *,
    hollow: bool = False,
    k: float = 2.0,
) -> VGroup:
    """Markers with ±k·sigma bars: filled for mitigated/sampled data, hollow for raw."""
    group = VGroup()
    for a, b, s in zip(x, y, sigma):
        if not np.isfinite(b):
            continue
        if s > 0:
            group.add(Line(ax.c2p(a, b - k * s), ax.c2p(a, b + k * s), color=color, stroke_width=2))
        marker = (
            Circle(radius=0.06, color=color, stroke_width=2).move_to(ax.c2p(a, b))
            if hollow
            else Dot(ax.c2p(a, b), radius=0.055, color=color)
        )
        group.add(marker)
    return group


# --- narration -----------------------------------------------------------------------------


def spoken_words(text: str) -> int:
    """Words as read aloud: a decimal is one word per digit plus "point", ± is three words."""
    words = 0
    for token in text.split():
        number = re.fullmatch(r"\W*(\d+)\.(\d+)\W*", token)
        if number:
            words += len(number.group(1)) + len(number.group(2)) + 1
        elif token == "±":
            words += 3
        else:
            words += 1 + token.count("%")
    return words


def segments_of(paragraph: str) -> list[str]:
    return [s.strip() for s in paragraph.split("|") if s.strip()]


def voice_timings(scene: str) -> list[dict] | None:
    """Per paragraph of the scene: its segments and how long the voice takes on each."""
    if VOICE is None:
        return None
    timings = json.loads((NARRATION / VOICE / "timings.json").read_text())
    return [t for t in timings if t["scene"] == scene]


def _spoken(text: str) -> float:
    return spoken_words(text) / WORDS_PER_SECOND


class Narrated(Scene):
    SCENE = ""

    def setup(self) -> None:
        self.camera.background_color = PAPER
        self._beats = script_beats(self.SCENE)
        self._next = 0
        self._timings = voice_timings(self.SCENE)
        self._segments: list[str] = []
        self._seconds: list[float] = []
        self._starts: list[float] = []

    @contextmanager
    def beat(self, min_seconds: float = 0.0) -> Iterator[str]:
        """One narration paragraph, split into segments at the `|` marks of the script.

        Animations for the first segment come straight after `with self.beat():`; each
        `self.cue()` waits until the current segment has been said and opens the next one,
        so every animation starts on the words that introduce it. At the end the beat holds
        until the last segment is said; each segment becomes one subtitle.
        """
        if self._next >= len(self._beats):
            raise IndexError(f"{self.SCENE}: more beats than paragraphs in script.md")
        text = self._beats[self._next]
        self._next += 1
        self._segments = segments_of(text)
        if self._timings is None:
            self._seconds = [_spoken(s) for s in self._segments]
        else:
            timing = self._timings[self._next - 1]
            if timing["segments"] != self._segments:
                raise ValueError(
                    f"{self.SCENE} beat {self._next}: {VOICE}'s timings are stale; "
                    "re-run narration.py export and tts.py"
                )
            self._seconds = timing["seconds"]
        self._starts = [self.renderer.time]
        yield text.replace("|", "")
        if len(self._starts) != len(self._segments):
            raise RuntimeError(
                f"{self.SCENE} beat {self._next}: {len(self._starts) - 1} cue() calls for "
                f"{len(self._segments) - 1} '|' marks in script.md"
            )
        self._hold_until_said()
        end = max(self.renderer.time, self._starts[0] + min_seconds)
        if end > self.renderer.time:
            self.wait(end - self.renderer.time)
        bounds = [*self._starts[1:], self.renderer.time]
        for segment, start, stop in zip(self._segments, self._starts, bounds, strict=True):
            self.add_subcaption(segment, duration=stop - start, offset=start - self.renderer.time)

    def segment_seconds(self) -> float:
        """What is left of the current segment: a run_time that ends the animation with its
        words, after whatever fades or axes the segment has already played."""
        left = self._seconds[len(self._starts) - 1] - (self.renderer.time - self._starts[-1])
        return max(left, 0.4)

    def cue(self) -> None:
        """Wait until the current segment has been said, then start the next one."""
        if len(self._starts) >= len(self._segments):
            raise RuntimeError(f"{self.SCENE} beat {self._next}: more cue() calls than '|' marks")
        self._hold_until_said(pause=0.0)
        self._starts.append(self.renderer.time)

    def _hold_until_said(self, pause: float = BEAT_PAUSE) -> None:
        said = self._starts[-1] + self._seconds[len(self._starts) - 1] + pause
        if said > self.renderer.time:
            self.wait(said - self.renderer.time)

    def tear_down(self) -> None:
        if self._next != len(self._beats):
            raise RuntimeError(
                f"{self.SCENE}: used {self._next} of {len(self._beats)} script paragraphs"
            )
