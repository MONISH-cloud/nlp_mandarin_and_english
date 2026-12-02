#!/usr/bin/env bash
# Starts Whisper to Speech Studio at http://127.0.0.1:7860  (PORT=... changes the port).
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HERE/english/work/env/bin/python"
if [ ! -x "$PY" ]; then echo "English environment missing: run  english/setup_mac.sh  first."; exit 1; fi
if [ ! -x "$HERE/mandarin/.venv/bin/python" ]; then
  echo "Note: Mandarin environment missing. Run  mandarin/setup_mac.sh  to enable Mandarin."
fi
export STUDIO_OPEN="${STUDIO_OPEN-1}"
exec "$PY" "$HERE/studio/app.py"
