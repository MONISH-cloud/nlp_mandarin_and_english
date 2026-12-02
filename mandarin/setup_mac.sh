#!/usr/bin/env bash
# One-time setup of the Mandarin environment (Python 3.11 in ./.venv), separate from the English one.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
command -v uv >/dev/null || brew install uv
command -v ffmpeg >/dev/null || brew install ffmpeg
[ -x "$HERE/.venv/bin/python" ] || uv venv --python 3.11 "$HERE/.venv"
uv pip install --python "$HERE/.venv/bin/python" torch "transformers>=4.40,<5" "peft>=0.10,<1" "numpy<2" \
  "librosa>=0.10" "opencv-python-headless>=4.8,<4.12" soundfile scipy sentencepiece edge-tts ollama accelerate
echo "== downloading the recognition and translation models (about 3.5 GB the first time)"
"$HERE/.venv/bin/python" - <<'PY'
from huggingface_hub import snapshot_download
for name in ("openai/whisper-small", "facebook/nllb-200-distilled-600M"):
    snapshot_download(name, ignore_patterns=["*.h5", "*.msgpack", "*.ot", "flax_model*", "tf_model*"])
PY
echo "Done. Optional Mandarin correction: install Ollama, then  ollama pull qwen3:4b"
