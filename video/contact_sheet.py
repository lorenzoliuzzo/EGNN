"""Six frames of a rendered scene in one PNG, to check layout without watching the video.

.venv/bin/python video/contact_sheet.py video/media/videos/s04_cost/480p15/S04Cost.mp4 out.png
"""

import subprocess
import sys
from pathlib import Path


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


def contact_sheet(video: Path, out: Path, frames: int = 6) -> None:
    step = duration(video) / frames
    fps = 1 / step
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-ss",
            f"{step / 2:.2f}",
            "-i",
            str(video),
            "-vf",
            f"fps={fps:.5f},scale=640:-1,tile=3x{(frames + 2) // 3}",
            "-frames:v",
            "1",
            str(out),
        ],
        check=True,
    )


if __name__ == "__main__":
    contact_sheet(Path(sys.argv[1]), Path(sys.argv[2]))
