import itertools
import json
import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("manim")

from manim import Square, tempconfig

from video import style
from video.style import read_numbers
from video.assemble import Cue, split_cue
from video.cues import RATE, cue_time, pauses
from video.narration import spoken
from video.style import script_beats, spoken_words

VIDEO = Path(__file__).resolve().parent.parent / "video"
SCENE_FILES = sorted((VIDEO / "scenes").glob("s[0-9][0-9]_*.py"))
KEY = re.compile(r"""(?:number|fmt)\(\s*['"]([\w.+-]+)['"]""")


def sections() -> list[str]:
    return re.findall(r"^## (s\d\d)\b", (VIDEO / "script.md").read_text(), flags=re.MULTILINE)


def test_every_script_placeholder_resolves() -> None:
    for scene in sections():
        for beat in script_beats(scene):
            assert "{" not in beat, (scene, beat)


@pytest.mark.parametrize("path", SCENE_FILES, ids=lambda p: p.stem)
def test_scene_quotes_only_recorded_numbers(path: Path) -> None:
    numbers = read_numbers()
    assert sorted(k for k in KEY.findall(path.read_text()) if k not in numbers) == []


@pytest.mark.parametrize("path", SCENE_FILES, ids=lambda p: p.stem)
def test_scene_has_one_beat_per_paragraph(path: Path) -> None:
    scene = path.stem.split("_")[0]
    beats = len(re.findall(r"with self\.beat\(", path.read_text()))
    assert beats == len(script_beats(scene))


def test_split_cue_keeps_words_in_order() -> None:
    text = "One two three four five six seven, eight nine ten. " * 4
    cues = split_cue(Cue(10.0, 40.0, text), max_words=8)
    assert " ".join(c.text for c in cues) == " ".join(text.split())
    assert all(len(c.text.split()) <= 8 for c in cues)
    assert cues[0].start == 10.0
    assert all(a.end == pytest.approx(b.start) for a, b in itertools.pairwise(cues))
    assert cues[-1].end <= 40.0


def test_split_cue_fills_the_cue_and_keeps_no_orphan_word() -> None:
    text = "This is the probability of finding it again, state?"
    cues = split_cue(Cue(0.0, 9.0, text), max_words=8)
    assert cues[-1].end == pytest.approx(9.0)
    assert all(len(c.text.split()) > 1 for c in cues)


def test_unknown_scene_section_fails() -> None:
    with pytest.raises(KeyError):
        script_beats("s99")


def render_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cues: int) -> list:
    script = tmp_path / "script.md"
    script.write_text("## s98 probe\n\nOne two three four five. | Six seven eight nine ten.\n")
    monkeypatch.setattr(style, "SCRIPT", script)

    class Probe(style.Narrated):
        SCENE = "s98"

        def construct(self) -> None:
            with self.beat():
                self.add(Square())
                for _ in range(cues):
                    self.cue()

    with tempconfig({"dry_run": True, "disable_caching": True}):
        scene = Probe()
        scene.render()
    return scene.renderer.file_writer.subcaptions


def test_cue_starts_each_segment_when_the_previous_is_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = render_probe(tmp_path, monkeypatch, cues=1)
    said = 5 / style.WORDS_PER_SECOND
    assert first.content == "One two three four five."
    assert (first.start.total_seconds(), first.end.total_seconds()) == pytest.approx((0, said))
    assert second.start.total_seconds() == pytest.approx(said)
    assert second.end.total_seconds() == pytest.approx(2 * said + style.BEAT_PAUSE)


def test_cue_count_must_match_script_marks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError, match="'\\|' marks"):
        render_probe(tmp_path, monkeypatch, cues=0)


def test_symbols_are_read_aloud() -> None:
    assert spoken("at 0.773 ± 0.004, to 1.8%.") == "at 0.773 give or take 0.004, to 1.8 percent."
    assert spoken("links in SU(3) and U(1)") == "links in S U three and U one"
    assert spoken("a 32×32 lattice, 12× more") == "a 32 by 32 lattice, 12 times more"
    assert spoken("M = K K† at β = 2") == "M = K times K dagger at beta = 2"


def test_two_significant_figures() -> None:
    assert style.fmt("cg.L32.m-0.20.iters_median", "sig2") == "720"


def speech(*parts: tuple[float, float]) -> np.ndarray:
    """A fake voice: (seconds, amplitude) pieces, a tone where amplitude > 0, silence where 0."""
    envelope = np.concatenate([np.full(int(d * RATE), a) for d, a in parts])
    t = np.arange(len(envelope)) / RATE
    return (envelope * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_a_cue_snaps_to_the_pause_after_its_words() -> None:
    gaps = pauses(speech((1.0, 0.5), (0.3, 0.0), (1.0, 0.5)))
    assert len(gaps) == 1
    assert gaps[0] == pytest.approx((1.0, 1.3), abs=0.011)
    assert cue_time(1.1, gaps) == pytest.approx(1.3, abs=0.011)
    assert cue_time(2.5, gaps) == 2.5  # no pause near: keep the prefix's own length


def test_voice_timings_drive_the_beat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    segments = ["One two three four five.", "Six seven eight nine ten."]
    timings = [{"scene": "s98", "segments": segments, "seconds": [1.0, 3.0]}]
    (tmp_path / "probe").mkdir()
    (tmp_path / "probe" / "timings.json").write_text(json.dumps(timings))
    monkeypatch.setattr(style, "NARRATION", tmp_path)
    monkeypatch.setattr(style, "VOICE", "probe")
    _, second = render_probe(tmp_path, monkeypatch, cues=1)
    assert second.start.total_seconds() == pytest.approx(1.0)
    assert second.end.total_seconds() == pytest.approx(4.0 + style.BEAT_PAUSE)


def test_numbers_count_as_the_words_they_are_read_as() -> None:
    assert spoken_words("gives 1.01 ± 0.02,") == 1 + 4 + 3 + 4
    assert spoken_words("at t equal to 0.7") == 4 + 3
