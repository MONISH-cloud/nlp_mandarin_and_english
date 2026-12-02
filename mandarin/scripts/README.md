# Research scripts

Run every command from the `mandarin/` folder.

| Folder | Contents |
|---|---|
| `data_preparation/` | Manifests, data checks, audio caches, video feature extraction |
| `training/` | Whisper LoRA and audio-visual adapter training |
| `evaluation/` | Evaluation, model comparisons, smoke tests, rescoring, decoding diagnostics |
| `translation/` | Chinese-to-English translation helpers |
| `tts/` | Standalone English speech generation |

Further one-off experiments are in [`../experiments/`](../experiments/).

```bash
# Recompute the documented error rates from the saved official-test predictions
python scripts/evaluation/score_official_predictions.py

# Translate one Chinese sentence, then speak the English result
python scripts/translation/translate_one.py "你好"
python scripts/tts/english_tts_one.py
```

Training and data preparation need their datasets, manifests and often a CUDA GPU. Check each script's constants first.
See the [evaluation report](../docs/EVALUATION_RESULTS.md) for metrics and checkpoint caveats.
