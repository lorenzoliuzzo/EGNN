"""Speak every paragraph of video/narration/paragraphs.json and find where its cues fall.

Runs in my-audiobook's virtualenv (it has the models), not the project's:

    ~/MyThingsLab/my-audiobook/.venv/bin/python video/tts.py george --voice bm_george

Writes video/narration/<name>/<index>.wav (mono, 24 kHz), one per paragraph, and timings.json:
for each paragraph, how long the voice spends on each of its `|` segments. A paragraph is spoken
in one piece so its intonation runs on; a cue is placed by speaking each segment alone, scaling
their running lengths to the whole paragraph's, and snapping to the nearest pause in it. Paragraphs
already written are skipped, so an interrupted run resumes.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from cues import RATE, cue_time, pauses, trim  # video/ is on sys.path when run as a script
from myaudiobook.tts import make_backend
from myaudiobook.tts.base import TTSParams
from scipy.io import wavfile

NARRATION = Path(__file__).resolve().parent / "narration"


def to_rate(samples: np.ndarray, rate: int) -> np.ndarray:
    if rate == RATE:
        return samples
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
        wavfile.write(src, rate, samples)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-ar", str(RATE), str(dst)],
            check=True,
        )
        return wavfile.read(dst)[1].astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="output folder under video/narration/")
    parser.add_argument("--backend", default="kokoro")
    parser.add_argument("--voice", help="stock voice, for kokoro")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--speed", type=float, default=0.93, help="1 is the voice's own pace")
    args = parser.parse_args()

    paragraphs = json.loads((NARRATION / "paragraphs.json").read_text())
    out = NARRATION / args.name
    out.mkdir(parents=True, exist_ok=True)
    options = {"voice": args.voice, "threads": args.threads} if args.backend == "kokoro" else {}
    backend = make_backend(args.backend, **options)
    params = TTSParams(language="en", speed=args.speed)
    backend.load(None, params)

    def speak(text: str) -> np.ndarray:
        speech = backend.synthesize(text, params)
        return trim(to_rate(speech.samples, speech.sample_rate))

    timings_path = out / "timings.json"
    done = json.loads(timings_path.read_text()) if timings_path.exists() else []
    timings = []
    try:
        for i, paragraph in enumerate(paragraphs):
            wav = out / f"{i:03d}.wav"
            same = i < len(done) and all(
                done[i].get(k) == paragraph[k] for k in ("segments", "spoken")
            )
            if same and wav.exists():
                timings.append(done[i])
                continue
            parts = paragraph["spoken"]
            whole = speak(" ".join(parts))
            gaps = pauses(whole)
            total = len(whole) / RATE
            # Each segment spoken alone, its running total scaled to the whole paragraph: a
            # paragraph runs faster than its pieces, and the scaling cancels that.
            alone = np.cumsum([len(speak(part)) / RATE for part in parts])
            cues = [0.0]
            for estimate in alone[:-1] * total / alone[-1]:
                cues.append(max(cue_time(float(estimate), gaps), cues[-1]))
            seconds = [b - a for a, b in zip(cues, [*cues[1:], total], strict=True)]
            wavfile.write(wav, RATE, whole.astype(np.float32))
            timings.append(
                {key: paragraph[key] for key in ("scene", "segments", "spoken")}
                | {"seconds": seconds}
            )
            timings_path.write_text(json.dumps(timings + done[i + 1 :], indent=1))
            print(f"{i + 1}/{len(paragraphs)} {paragraph['scene']} {total:.1f}s", flush=True)
    finally:
        backend.close()
    timings_path.write_text(json.dumps(timings, indent=1))


if __name__ == "__main__":
    main()
