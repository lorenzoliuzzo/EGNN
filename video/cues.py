"""Finding where a cue falls in spoken audio: shared by tts.py (my-audiobook's virtualenv)
and the tests (the project's), so it needs nothing but numpy."""

import numpy as np

RATE = 24_000
FRAME = RATE // 100  # 10 ms
MIN_PAUSE = 6  # frames: a gap of 60 ms or more between words
SNAP = 0.5  # seconds: how far a cue may move to reach a pause


def trim(samples: np.ndarray, threshold: float = 0.01, pad: int = RATE // 20) -> np.ndarray:
    loud = np.flatnonzero(np.abs(samples) > threshold)
    if loud.size == 0:
        return samples
    return samples[max(loud[0] - pad, 0) : loud[-1] + pad]


def pauses(samples: np.ndarray) -> list[tuple[float, float]]:
    """(start, end) in seconds of every quiet stretch of at least MIN_PAUSE frames."""
    frames = samples[: len(samples) // FRAME * FRAME].reshape(-1, FRAME)
    rms = np.sqrt((frames**2).mean(axis=1))
    quiet = rms < 0.05 * np.percentile(rms, 95)
    found, run = [], 0
    for i, q in enumerate([*quiet, False]):
        if q:
            run += 1
            continue
        if run >= MIN_PAUSE:
            found.append(((i - run) * FRAME / RATE, i * FRAME / RATE))
        run = 0
    return found


def cue_time(prefix_length: float, gaps: list[tuple[float, float]]) -> float:
    """The next words start where the pause nearest the end of the spoken prefix ends."""
    near = [g for g in gaps if abs(g[0] - prefix_length) <= SNAP]
    if not near:
        return prefix_length
    return min(near, key=lambda g: abs(g[0] - prefix_length))[1]
