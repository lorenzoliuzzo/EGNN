# Educational Physics & Math Video Style Guide (ManimCE)

Project-local agent instructions for writing and animating 3Blue1Brown-style educational physics/math scenes in `video/`.

## 1. Pedagogical Principles (3Blue1Brown Standard)
- **Intuition before formalism:** Never drop a formula or technical term (e.g. *gauge transformation*, *parallel transport*, *plaquette*, *Wilson action*, *Hybrid Monte Carlo*, *conjugate gradient*, *preconditioner*, *critical mass*) without first explaining *what it means* and *why we need it* in plain language.
- **Motivate with questions:** Frame transitions around natural viewer questions (*"Why does that happen?"*, *"How can a small machine read this?"*).
- **Voice carries meaning, screen carries numbers:** Keep narration conversational and free of raw decimals; let plots, labels, and `numbers.json` carry exact values.
- **Show the "why not" first:** When introducing a better method (HVA over HEA, rings over open chains, Trotterisation, parity post-selection, Pauli twirling), briefly show why the naive approach fails.

## 2. Visual & ManimCE Rules
- **Every frame teaches:** Eliminate clutter; anchor equations directly to the visual objects they describe.
- **Simultaneous axes:** Always use `show_axes(ax, labels)` from `video/style.py` (never bare `Create(ax)`, which delays the y-axis).
- **Consistent semantic palette:** `INK` for exact/primary, `ACCENT` for the key signal (the network, the measured point), `MUTED` for context and baselines, and `color_for_l(L)` for lattice size, matching the report's figures.
- **Non-overlapping circuits:** Use `video/circuits.py` (`circuit_wires`, `gate_box`, `zz_gate`, `cnot_gate`, `meter_box`, `layer_bracket`) and give periodic wrap-around bonds their own x-column.
- **Smooth transitions:** Prefer `Transform`, `ReplacementTransform`, `MoveAlongPath`, and `FadeIn`/`FadeOut` over abrupt cuts.
- **Typography:** Never use `MathTex` (no LaTeX installed); always use `tex(...)` and `label(...)` from `video/style.py` (Typst syntax).

## 3. Sync & Verification
- Every `with self.beat():` in a scene corresponds 1:1 to one paragraph in `video/script.md`.
- Every `self.cue()` call in a beat corresponds 1:1 to one `|` mark in that paragraph.
- After any edit:
  1. Run `pytest -q -p no:cacheprovider tests/test_video.py`.
  2. Export narration (`video/narration.py export`) and regenerate TTS (`video/tts.py george --voice bm_george`).
  3. Fast `-ql` preview render of modified scenes with `VIDEO_VOICE=george`, then full `1080p30` light + dark render, assembly, and mix.
  4. Verify `ffprobe` duration, `ffmpeg` loudness (`-14 LUFS`), and `0` subtitle gaps `> 1.0 s`.
