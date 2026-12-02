<div align="center">

# Whisper to Speech Studio

**Turn a whispered video into written text and a clear, natural voice, in English or Mandarin.**

[![CI](https://github.com/MONISH-cloud/nlp_mandarin_and_english/actions/workflows/ci.yml/badge.svg)](https://github.com/MONISH-cloud/nlp_mandarin_and_english/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![Apple Silicon](https://img.shields.io/badge/tested%20on-Apple%20Silicon-000000?logo=apple&logoColor=white)
![Whisper](https://img.shields.io/badge/ASR-Whisper%20%2B%20LoRA-412991)
![Gradio](https://img.shields.io/badge/UI-Gradio-F97316)

<img src="docs/images/home.png" alt="Start screen: choose Mandarin or English" width="860">

</div>

---

## Contents

[Overview](#overview) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Results](#results) ·
[Privacy](#privacy) · [Repository layout](#repository-layout) · [Limitations](#limitations) · [Credits](#credits-and-licences)

## Overview

Choose a language on the first screen, record or upload a video of someone whispering, and press **Convert to speech**.

| | Mandarin | English |
|---|---|---|
| **You get** | Chinese text and Mandarin speech, plus an English translation and voice | English text and English speech |
| **Recognition** | Whisper-small + LoRA + audio-visual adapter | Fine-tuned and original Whisper large-v3-turbo |
| **Extra steps** | Optional Qwen3 correction, NLLB-200 translation | Lip reading when audio is unclear, a language-model Judge |
| **Voice** | Edge TTS (online) | Kokoro-82M (on device) |
| **Details** | [`mandarin/`](mandarin/) | [`english/`](english/) |

Both languages share one interface:

* live progress through each pipeline step
* copy and download for the text, playback and download for the speech
* an optional accuracy check against the sentence actually spoken
* a table of what each model heard, audio analysis charts and run logs
* recorded evaluation results, where they are available

<table>
<tr>
<td width="50%" valign="top"><b>Mandarin</b><br><img src="docs/images/mandarin.png" alt="A finished Mandarin conversion"></td>
<td width="50%" valign="top"><b>English</b><br><img src="docs/images/english.png" alt="A finished English conversion"></td>
</tr>
</table>

<sub>The screenshots use computer-generated test voices on a blank video, not real whispers or people.</sub>

## How it works

```mermaid
flowchart LR
    S([Choose a language]) --> V([Whispered video])

    V --> M1[Whisper-small + LoRA<br/>+ video adapter]
    M1 --> M2[Qwen3 correction<br/>optional]
    M2 --> M3[NLLB-200<br/>translation]
    M3 --> M4([Chinese and English<br/>text and speech])

    V --> E1[Two Whisper<br/>large-v3-turbo models]
    E1 --> E2[Lip reader<br/>only if unclear]
    E2 --> E3[Judge<br/>language model]
    E3 --> E4([English text<br/>and Kokoro speech])

    subgraph Mandarin
        M1
        M2
        M3
    end
    subgraph English
        E1
        E2
        E3
    end
```

The studio ([`studio/`](studio/)) starts the selected pipeline as a separate process, inside that language's folder and
Python environment, so the two sets of dependencies never conflict.

## Quick start

**Requirements:** macOS on Apple Silicon (tested), [Homebrew](https://brew.sh), and about 15 GB of free disk space.

```bash
git clone https://github.com/MONISH-cloud/nlp_mandarin_and_english.git
cd nlp_mandarin_and_english

english/setup_mac.sh        # required: also provides the web interface
mandarin/setup_mac.sh       # Mandarin environment and models
english/setup_lips.sh       # optional: lip reading (has one manual download step)

./start.sh                  # opens http://127.0.0.1:7860
```

### Models that are not in the repository

| Model | Needed for | Without it |
|---|---|---|
| Fine-tuned English Whisper (1.5 GB), at `english/work/runs/<name>/merged/` | The English results below | The original Whisper is used. [Train your own](english/docs/KAGGLE_TRAINING.md) |
| `mandarin/outputs/whisper_lora_aishell6_2k/` | Combining two Mandarin recognisers | The audio-visual recogniser runs alone |
| `qwen3:4b` through [Ollama](https://ollama.com) | Mandarin text correction | The step is skipped |

### Optional settings

| Setting | Effect |
|---|---|
| `GROQ_API_KEY` in `english/work/.env` | Uses a faster cloud Judge for English |
| `STUDIO_LOCAL_JUDGE=1 ./start.sh` | Keeps the English Judge on the computer even when a key exists |
| `PORT=8000 ./start.sh` | Serves the page on another port |

## Results

### English: word error rate (lower is better)

| Test | Original Whisper | This system |
|---|---:|---:|
| Whispered, own phone videos (20 sentences, one speaker) | 26.7 % | **6.0 %** |
| Normal voice, same sentences | 4.7 % | **4.0 %** |
| Whispered, wSPIRE test set (10 unseen speakers), fine-tuned recogniser alone | 19.2 % | **14.8 %** |

The 20-sentence set is small; the wSPIRE test is the stronger evidence. Method and full tables:
[`english/docs/PAPER_DATA.md`](english/docs/PAPER_DATA.md).

<img src="english/docs/results.png" alt="English evaluation charts" width="820">

### Mandarin: character error rate (lower is better)

3,289 official-test whispered clips.

| Recogniser | CER |
|---|---:|
| Whisper-small, original | 42.27 % |
| Whisper-small + project LoRA | 40.45 % |
| Whisper large-v3 (offline comparison, not used by the pipeline) | 18.81 % |

The Mandarin pipeline is considerably less accurate than the English one. The audio-visual checkpoint, the translation
and the generated speech have not been scored separately. Details:
[`mandarin/docs/EVALUATION_RESULTS.md`](mandarin/docs/EVALUATION_RESULTS.md).

## Privacy

| Pipeline | Stays on your computer | Sent online |
|---|---|---|
| Mandarin | Recording, recognition, correction, translation | The final **text**, to Microsoft's speech service |
| English, default | Everything | Nothing |
| English, with a Groq key | Recording, recognition, lip reading, speech | The transcript **text**, to Groq for the Judge |

Models are downloaded from the internet during setup or first use. The page listens on `127.0.0.1` only.
Keys, recordings, face videos and run outputs are excluded from this repository by [`.gitignore`](.gitignore).

## Repository layout

```
├── start.sh            launches the studio
├── studio/             web interface shared by both languages
│   ├── app.py            screens and actions
│   ├── pipelines.py      connects the interface to each pipeline
│   ├── views.py          result cards and charts
│   └── theme.py          visual style
├── english/            whispered English → clear English
│   ├── w2n/              pipeline, training and scoring code
│   └── docs/             runbook, training guide, full results
├── mandarin/           whispered Mandarin → normal Mandarin and English
│   ├── run_pipeline.py   pipeline used by the studio
│   ├── modules/          translation, correction, analytics
│   ├── scripts/          data preparation, training, evaluation
│   ├── experiments/      one-off research scripts
│   ├── tests/            unit tests
│   └── outputs/          small trained adapters and saved evaluation
└── docs/images/        screenshots
```

## Limitations

* Both pipelines were developed on read speech. Spontaneous speech, names and rare words will be harder.
* The Mandarin pipeline recognises only the first 30 seconds of a recording.
* Output voices are standard synthetic voices. The speaker's own voice is not preserved, by design.
* Lip reading was trained on normal speech and is used only as supporting evidence.

## Credits and licences

* Mandarin pipeline based on [pradeep14012004/whisper-speech-conversion](https://github.com/pradeep14012004/whisper-speech-conversion).
* Models: [Whisper](https://github.com/openai/whisper) · [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M) (CC-BY-NC) ·
  [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) · [Qwen](https://github.com/QwenLM) ·
  [gpt-oss](https://huggingface.co/openai/gpt-oss-120b) ·
  [Auto-AVSR](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages) (non-commercial research only).
* Data: wSPIRE (SPIRE Lab, IISc) and AISHELL-6 whisper. Their own terms apply, including to the saved reference transcripts.

This repository has no licence file of its own yet. Treat it as a research project and check the terms of each model and
dataset before reusing anything.

**Record only people who have given informed consent.**
