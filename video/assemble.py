"""Join the rendered scenes in script order into one video with one subtitle track.

    PYTHONPATH=. .venv/bin/python video/assemble.py --quality 1080p30

writes video/egnn_video.mp4, video/egnn_video.srt (the narration, for a voice-over or as
soft subtitles) and video/egnn_video_subtitled.mp4 (subtitles burnt in, to watch muted).
"""

import argparse
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from video.style import spoken_words

VIDEO = Path(__file__).resolve().parent
# Per theme: (media folder, subtitle text as ASS &HAABBGGRR, band colour) -- see style.THEME.
THEMES = {
    "light": (VIDEO / "media" / "videos", "&H001C1F1B", "0xFBFAF7"),
    "dark": (VIDEO / "media-dark" / "videos", "&H00DFE6E9", "0x141716"),
}
SCENES = VIDEO / "scenes"


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str


def scene_files(quality: str, media: Path) -> list[Path]:
    """sNN_name.py -> media/videos/sNN_name/<quality>/SNN<Name>.mp4, in NN order."""
    files = []
    for source in sorted(SCENES.glob("s[0-9][0-9]_*.py")):
        match = re.search(r"^class (S\d\d\w*)\(Narrated\)", source.read_text(), flags=re.MULTILINE)
        if match is None:
            raise ValueError(f"{source.name} has no Narrated scene class")
        video = media / source.stem / quality / f"{match.group(1)}.mp4"
        if not video.exists():
            raise FileNotFoundError(f"{video} is missing: render {source.name} at {quality}")
        files.append(video)
    return files


def duration(video: Path) -> float:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(video),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(out.stdout)


def _seconds(stamp: str) -> float:
    h, m, s = stamp.replace(",", ".").split(":")
    return 3600 * int(h) + 60 * int(m) + float(s)


def _stamp(seconds: float) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3_600_000:02d}:{ms // 60_000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def read_srt(path: Path) -> list[Cue]:
    cues = []
    for block in path.read_text().strip().split("\n\n"):
        lines = block.splitlines()
        if len(lines) < 3:
            continue
        start, end = lines[1].split(" --> ")
        cues.append(Cue(_seconds(start), _seconds(end), " ".join(lines[2:])))
    return cues


def split_cue(cue: Cue, max_words: int = 14) -> list[Cue]:
    """A beat's paragraph as short cues, cut after sentences or clauses, timed by words."""
    words = cue.text.split()
    chunks: list[list[str]] = [[]]
    for word in words:
        chunks[-1].append(word)
        full = len(chunks[-1]) >= max_words
        clause = len(chunks[-1]) >= max_words // 2 and word[-1] in ".:;?!,"
        if full or clause:
            chunks.append([])
    chunks = [c for c in chunks if c]
    if len(chunks) > 1 and len(chunks[-1]) == 1:
        tail = chunks.pop()
        chunks[-1] += tail
    # The cue lasts as long as its words are spoken (the scenes are timed on the voice), so
    # the chunks share all of it, weighted by how long each takes to say.
    weights = [spoken_words(" ".join(chunk)) for chunk in chunks]
    out, start = [], cue.start
    for chunk, weight in zip(chunks, weights, strict=True):
        end = start + (cue.end - cue.start) * weight / sum(weights)
        out.append(Cue(start, end, " ".join(chunk)))
        start = end
    return out


def merge_srt(videos: list[Path]) -> list[Cue]:
    cues, offset = [], 0.0
    for video in videos:
        for cue in read_srt(video.with_suffix(".srt")):
            shifted = Cue(cue.start + offset, cue.end + offset, cue.text)
            cues.extend(split_cue(shifted))
        offset += duration(video)
    return cues


def write_srt(cues: list[Cue], path: Path) -> None:
    blocks = [
        f"{i}\n{_stamp(c.start)} --> {_stamp(c.end)}\n{c.text}" for i, c in enumerate(cues, 1)
    ]
    path.write_text("\n\n".join(blocks) + "\n")


def assemble(quality: str, out: Path, theme: str = "light") -> None:
    media, text_colour, band_colour = THEMES[theme]
    videos = scene_files(quality, media)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as listing:
        listing.writelines(f"file '{v}'\n" for v in videos)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            listing.name,
            "-c",
            "copy",
            str(out),
        ],
        check=True,
    )
    srt = out.with_suffix(".srt")
    write_srt(merge_srt(videos), srt)
    # The subtitles sit in the frame's bottom strip, below style.SAFE_BOTTOM, on a box of
    # the paper colour, so the video stays 16:9 and fills a phone or monitor. Colours are ASS
    # &HAABBGGRR: the report's ink on paper.
    paper = band_colour[2:]
    box = f"&H00{paper[4:6]}{paper[2:4]}{paper[0:2]}"
    style = (
        f"FontName=Noto Serif,FontSize=16,PrimaryColour={text_colour},BorderStyle=3,"
        f"OutlineColour={box},BackColour={box},Outline=2,Shadow=0,MarginV=6,"
        "MarginL=30,MarginR=30,WrapStyle=0"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(out),
            "-vf",
            f"subtitles={srt}:force_style='{style}'",
            "-c:a",
            "copy",
            str(out.with_name(out.stem + "_subtitled.mp4")),
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quality", default="480p15")
    parser.add_argument("--theme", choices=sorted(THEMES), default="light")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    suffix = "" if args.theme == "light" else f"_{args.theme}"
    out = args.out or VIDEO / f"egnn_video{suffix}.mp4"
    assemble(args.quality, out, args.theme)
