#!/usr/bin/env bash
# Render scenes at 1080p30, JOBS at a time (default 4). With no arguments, every scene in video/scenes.
#   video/render.sh                       # all scenes
#   video/render.sh s09_fisher s14_budget # some
set -euo pipefail
cd "$(dirname "$0")/.."
# VIDEO_THEME=dark video/render.sh renders the dark version into video/media-dark.
export MEDIA=video/media
if [ "${VIDEO_THEME:-light}" = dark ]; then MEDIA=video/media-dark; fi
mkdir -p "$MEDIA"
if [ "$#" -eq 0 ]; then
  set -- $(ls video/scenes/s[0-9][0-9]_*.py | xargs -n1 basename | sed 's/\.py$//')
fi
printf '%s\n' "$@" | xargs -P "${JOBS:-4}" -I{} sh -c '
  PYTHONPATH=. "${MANIM_PYTHON:-.venv/bin/python}" -m manim render --resolution 1920,1080 --frame_rate 30 \
    --media_dir "$MEDIA" video/scenes/{}.py -a > "$MEDIA/{}.log" 2>&1 \
    && echo "rendered {}" || echo "FAILED {} (see $MEDIA/{}.log)"'
