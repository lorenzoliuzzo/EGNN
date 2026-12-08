"""Put a spoken voice-over on the video, with the picture timed by the voice.

    PYTHONPATH=. .venv/bin/python video/narration.py export                    # 1. paragraphs.json
    ~/MyThingsLab/my-audiobook/.venv/bin/python video/tts.py george --voice bm_george  # 2. speech
    VIDEO_VOICE=george video/render.sh                                         # 3. scenes on it
    PYTHONPATH=. .venv/bin/python video/assemble.py --quality 1080p30
    PYTHONPATH=. .venv/bin/python video/narration.py mix george                # 4. track + videos

Each paragraph of the script is spoken in one piece, so its intonation runs on; tts.py finds
where each `|` cue falls in that audio and writes timings.json, which the scenes read
(style.VOICE) instead of a words-per-minute estimate. The mix then cuts each paragraph at its cues
and starts every piece where its subtitle starts. Everything under video/narration/ is git-ignored.
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from video.assemble import THEMES, VIDEO, duration, read_srt, scene_files
from video.style import NARRATION, script_beats, segments_of

PARAGRAPHS = NARRATION / "paragraphs.json"
RATE = 24_000
LUFS = -16
SPEECH_DB = -20.0  # every paragraph is levelled to this RMS over its voiced samples
# A small room around a dry synthetic voice: warmth, softer highs, light compression, a short
# early reflection, and a faint room tone so the gaps are not digital silence.
ROOM = (
    "highpass=f=70,equalizer=f=180:t=q:w=1.2:g=2,equalizer=f=7000:t=q:w=1.5:g=-3,"
    "acompressor=threshold=0.1:ratio=2.5:attack=15:release=200:makeup=1.5,"
    "aecho=0.85:0.6:23|37:0.10|0.06"
)
ROOM_TONE = f"anoisesrc=color=pink:amplitude=0.0015:sample_rate={RATE}"

# How symbols in the script should be read aloud.
SPOKEN = [
    (r"SU\(3\)", "S U three"),
    (r"SU\(2\)", "S U two"),
    (r"U\(1\)", "U one"),
    (r"(\d+)×(\d+)", r"\1 by \2"),
    (r"(\d+)×", r"\1 times"),
    (r"K K†", "K times K dagger"),
    (r"†", " dagger"),
    (r"β", "beta"),
    (r"ψ", "psi"),
    (r"±", "give or take"),
    (r"(\d)%", r"\1 percent"),
    (r"−(\d)", r"minus \1"),
    (r"–", " "),
]


def spoken(text: str) -> str:
    for pattern, replacement in SPOKEN:
        text = re.sub(pattern, replacement, text)
    return text


def export() -> list[dict]:
    """Every paragraph of the script, in scene order, as its subtitle and spoken segments."""
    paragraphs = []
    for source in sorted((VIDEO / "scenes").glob("s[0-9][0-9]_*.py")):
        scene = source.stem.split("_")[0]
        for beat in script_beats(scene):
            segments = segments_of(beat)
            paragraphs.append(
                {"scene": scene, "segments": segments, "spoken": [spoken(s) for s in segments]}
            )
    NARRATION.mkdir(exist_ok=True)
    PARAGRAPHS.write_text(json.dumps(paragraphs, indent=1, ensure_ascii=False))
    return paragraphs


def read_mono(path: Path) -> np.ndarray:
    rate, samples = wavfile.read(path)
    if rate != RATE:
        raise ValueError(f"{path}: {rate} Hz, expected {RATE}")
    return samples.astype(np.float32)


def level(samples: np.ndarray) -> np.ndarray:
    """Scale a paragraph so its voiced part has the same RMS as every other paragraph's."""
    voiced = samples[np.abs(samples) > 0.1 * np.abs(samples).max()]
    if voiced.size == 0:
        return samples
    rms = float(np.sqrt(np.mean(voiced**2)))
    return samples * (10 ** (SPEECH_DB / 20) / rms)


def integrated_loudness(path: Path) -> float:
    out = subprocess.run(
        ["ffmpeg", "-nostats", "-i", str(path), "-af", "ebur128", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(re.findall(r"^\s+I:\s+(-?[\d.]+) LUFS", out.stderr, flags=re.MULTILINE)[-1])


def segment_starts(paragraphs: list[dict], quality: str = "1080p30") -> list[list[float]]:
    """Where each segment's subtitle starts in the assembled video, paragraph by paragraph."""
    cues = []
    offset = 0.0
    for video in scene_files(quality, THEMES["light"][0]):
        cues += [(offset + c.start, c.text) for c in read_srt(video.with_suffix(".srt"))]
        offset += duration(video)
    starts, i = [], 0
    for paragraph in paragraphs:
        own = cues[i : i + len(paragraph["segments"])]
        i += len(own)
        if [text for _, text in own] != paragraph["segments"]:
            raise ValueError(f"subtitles do not match the script at {paragraph['segments'][0]!r}")
        starts.append([t for t, _ in own])
    return starts


def mix(voice: str, quality: str = "1080p30") -> None:
    """Cut each paragraph at its cues (which sit on pauses) and start every piece on its
    subtitle: where an animation outlasts its words, the pause before the next words grows,
    and the voice never runs ahead of the picture."""
    paragraphs = json.loads(PARAGRAPHS.read_text())
    folder = NARRATION / voice
    timings = [t["seconds"] for t in json.loads((folder / "timings.json").read_text())]
    starts = segment_starts(paragraphs, quality)
    video_length = duration(VIDEO / "egnn_video.mp4")
    track = np.zeros(int(video_length * RATE) + 60 * RATE, np.float32)
    waits, pushes, free_at = [], [], 0
    for i, (seconds, cues) in enumerate(zip(timings, starts, strict=True)):
        samples = level(read_mono(folder / f"{i:03d}.wav"))
        bounds = np.round(np.cumsum([0.0, *seconds]) * RATE).astype(int)
        for k, cue in enumerate(cues):
            piece = samples[bounds[k] : bounds[k + 1]]
            begin = max(int(cue * RATE), free_at)
            pushes.append((begin - int(cue * RATE)) / RATE)
            if k:
                waits.append(cue - cues[0] - bounds[k] / RATE)
            track[begin : begin + len(piece)] += piece
            free_at = begin + len(piece)
    print(
        f"{voice}: longest added pause {max(waits):.2f} s ({sum(w > 0.3 for w in waits)} over "
        f"0.3 s); latest piece {max(pushes):.2f} s after its subtitle"
    )
    if free_at > video_length * RATE:
        raise ValueError(f"the voice ends {free_at / RATE - video_length:.1f} s after the video")
    raw = folder / "track_raw.wav"
    wavfile.write(raw, RATE, track[: int(video_length * RATE)])
    room = folder / "track_room.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-f", "lavfi", "-i", ROOM_TONE,
         "-filter_complex", f"[0:a]{ROOM}[v];[v][1:a]amix=inputs=2:duration=first:normalize=0",
         str(room)],
        check=True,
    )  # fmt: skip
    audio = folder / "track.m4a"
    # One gain for the whole track: loudnorm's dynamic mode raised the pauses and pumped the
    # speech up and down.
    gain = LUFS - integrated_loudness(room)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(room), "-af",
         f"volume={gain:.2f}dB,alimiter=limit=0.8", "-c:a", "aac", "-b:a", "160k", str(audio)],
        check=True,
    )  # fmt: skip
    for theme in THEMES:
        suffix = "" if theme == "light" else f"_{theme}"
        for kind in ("", "_subtitled"):
            source = VIDEO / f"egnn_video{suffix}{kind}.mp4"
            if source.exists():
                out = VIDEO / f"egnn_video{suffix}{kind}_{voice}.mp4"
                subprocess.run(
                    ["ffmpeg", "-v", "error", "-y", "-i", str(source), "-i", str(audio),
                     "-map", "0:v", "-map", "1:a", "-c", "copy", "-shortest", str(out)],
                    check=True,
                )  # fmt: skip
                print(f"wrote {out.relative_to(VIDEO.parent)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("export")
    mix_cmd = sub.add_parser("mix")
    mix_cmd.add_argument("voice")
    mix_cmd.add_argument("--quality", default="1080p30")
    args = parser.parse_args()
    if args.command == "export":
        print(f"{len(export())} paragraphs -> {PARAGRAPHS.relative_to(VIDEO.parent)}")
    else:
        mix(args.voice, args.quality)
