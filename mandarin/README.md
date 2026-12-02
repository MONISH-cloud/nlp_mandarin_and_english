# Whispered Mandarin → normal speech and English

Takes a video of someone whispering Mandarin and returns the Chinese text, the same sentence in a normal Mandarin
voice, an English translation and an English voice. Part of [Whisper to Speech Studio](../README.md).

## Pipeline

| Step | Model or service | Runs on |
|---|---|---|
| Recognise | Whisper-small + project LoRA + audio-visual residual adapter | this computer |
| Recognise (optional) | Second Whisper-small LoRA, combined token by token (weights 0.35 / 0.65, experimental) | this computer |
| Correct (optional) | Qwen3 4B through Ollama, conservative character fixes | this computer |
| Translate | NLLB-200 distilled 600M | this computer |
| Speak | Edge TTS: `zh-CN-XiaoxiaoNeural`, `en-US-AriaNeural` | Microsoft online service (text only) |

## Setup and use

```bash
./setup_mac.sh                                                   # Python 3.11 environment in .venv, model downloads
.venv/bin/python run_pipeline.py --video clip.mp4 --out outputs/studio/demo
```

Add `--audio whisper.wav` when the sound was recorded separately, or `--no-speech-output` to produce text only.
The web page is started from the repository root with `./start.sh`.

## Model files

| Path | In this repository |
|---|---|
| `outputs/whisper_lora_small/` | yes |
| `outputs/av_transcription_full.pt` | yes |
| `outputs/whisper_lora_aishell6_2k/` | **no**: the pipeline then uses the audio-visual recogniser alone |

## Recorded recognition results

3,289 official-test whispered clips, character error rate (lower is better):

| Recogniser | CER | Exactly right |
|---|---:|---:|
| Whisper-small, original | 42.27 % | 81 |
| Whisper-small + project LoRA | 40.45 % | 92 |
| Whisper large-v3 (offline comparison, not used by the pipeline) | 18.81 % | 798 |

The audio-visual checkpoint in this repository has not been scored on its own, and translation and speech quality have
not been measured. Details: [evaluation report](docs/EVALUATION_RESULTS.md).

## Layout

```
run_pipeline.py     the pipeline the studio runs
app.py              earlier Streamlit research dashboard (needs requirements.txt and the second adapter)
av_fusion.py        audio-visual model components
modules/            translation, correction, analytics
scripts/            data preparation, training, evaluation, translation, speech
experiments/        one-off experiment scripts
tests/              unit tests
archive/            earlier acoustic-conversion experiments, not part of the pipeline
docs/               evaluation report, architecture notes
```

## Limitations

* Only the first 30 seconds of a recording are recognised.
* The video input is coarse: 16 whole frames at 48 × 48 pixels, with no mouth crop.
* The output voices are standard synthetic voices. The speaker's own voice is not preserved.

## Credits

Based on [pradeep14012004/whisper-speech-conversion](https://github.com/pradeep14012004/whisper-speech-conversion).
