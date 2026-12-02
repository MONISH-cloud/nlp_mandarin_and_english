"""The Mandarin system on ONE recording:  whispered Mandarin -> Mandarin text -> normal speech + English.

  .venv/bin/python run_pipeline.py --video clip.mp4 --out outputs/studio/demo
  .venv/bin/python run_pipeline.py --video face.mp4 --audio whisper.wav --out outputs/studio/demo

Same recognition as app.py (Whisper-small + LoRA + AV adapter, and the 2k audio LoRA with token-score fusion when
outputs/whisper_lora_aishell6_2k/ exists), then Qwen3 correction (local Ollama, if running), NLLB-200 translation,
and Edge TTS for normal Mandarin speech and English speech. Edge TTS sends the TEXT to Microsoft's service.

Lines starting with "@@stage " tell the studio page which step is running.
Writes: <out>/audio.wav  <out>/result.json  <out>/mandarin.mp3  <out>/english.mp3
"""
import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

BASE_MODEL = "openai/whisper-small"
OLD_LORA_DIR = ROOT / "outputs" / "whisper_lora_small"
NEW_LORA_DIR = ROOT / "outputs" / "whisper_lora_aishell6_2k"
AV_CHECKPOINT = ROOT / "outputs" / "av_transcription_full.pt"
MAX_AUDIO_SECONDS = 120
WHISPER_WINDOW_SECONDS = 30
MAX_NEW_TOKENS = 128
SILENCE_RMS = 3e-4
ZH_VOICE, EN_VOICE = "zh-CN-XiaoxiaoNeural", "en-US-AriaNeural"
OLD_WEIGHT, NEW_WEIGHT = 0.35, 0.65          # experimental weights, as in app.py


def stage(name):
    print("@@stage %s" % name, flush=True)


def extract_audio(source, wav_path):
    """Any audio/video file -> mono 16-bit WAV at its own sample rate."""
    p = subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(source), "-vn", "-ac", "1",
                        "-c:a", "pcm_s16le", str(wav_path)], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("No readable audio in %s: %s" % (Path(source).name, p.stderr.strip()[-300:]))


def load_audio_16k(wav_path):
    import librosa
    import soundfile as sf
    audio, rate = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if audio.size == 0:
        raise ValueError("The audio is empty.")
    if len(audio) / rate > MAX_AUDIO_SECONDS:
        raise ValueError("Please use a clip of %d seconds or less." % MAX_AUDIO_SECONDS)
    if rate != 16000:
        audio = librosa.resample(audio, orig_sr=rate, target_sr=16000)
    return np.nan_to_num(audio).astype(np.float32)


def extract_video_frames(video_path, num_frames=16):
    """num_frames grayscale frames spread over the clip, 48x48, in [0, 1] (as the adapter was trained)."""
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("The video could not be opened.")
    frames = []

    def add(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(cv2.resize(gray, (48, 48)).astype(np.float32) / 255.0)

    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total > 0:
            for index in np.linspace(0, total - 1, num_frames).astype(int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, frame = cap.read()
                if ok:
                    add(frame)
        else:
            while len(frames) < num_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                add(frame)
    finally:
        cap.release()
    if not frames:
        raise ValueError("No video frames could be read.")
    while len(frames) < num_frames:
        frames.append(frames[-1].copy())
    return np.stack(frames[:num_frames])


def build_adapter(audio_dim):
    """AVResidualAdapter, identical to app.py: it must match the saved checkpoint."""
    import torch
    import torch.nn as nn

    class AVResidualAdapter(nn.Module):
        def __init__(self, hidden_dim=256, video_dim=128):
            super().__init__()
            self.audio_proj = nn.Linear(audio_dim, hidden_dim)
            self.video_encoder = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 4)),
                nn.Flatten(start_dim=1), nn.Linear(256, video_dim), nn.ReLU())
            self.video_proj = nn.Linear(video_dim, hidden_dim)
            self.cross_attention = nn.MultiheadAttention(hidden_dim, 4, batch_first=True)
            self.out_proj = nn.Linear(hidden_dim, audio_dim)
            self.gate = nn.Parameter(torch.tensor(0.1))

        def forward(self, audio_hidden, video):
            audio_q = self.audio_proj(audio_hidden)
            batch, frames, height, width = video.shape
            feats = self.video_encoder(video.reshape(batch * frames, 1, height, width))
            feats = self.video_proj(feats.reshape(batch, frames, -1))
            attended, _ = self.cross_attention(audio_q, feats, feats, need_weights=False)
            return audio_hidden + torch.tanh(self.gate) * self.out_proj(attended)

    return AVResidualAdapter()


def device_name():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_lora(folder, device):
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration
    base = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL)
    return PeftModel.from_pretrained(base, str(folder)).to(device).eval()


def fused_decode(processor, old_model, old_hidden, new_model, new_hidden, device):
    """Greedy decoding on the weighted sum of both models' next-token log probabilities."""
    import torch
    from transformers.modeling_outputs import BaseModelOutput
    start = old_model.config.decoder_start_token_id or old_model.generation_config.decoder_start_token_id
    prefix = [int(start)]
    for position, token in sorted(processor.tokenizer.get_decoder_prompt_ids(language="chinese", task="transcribe")):
        while len(prefix) < int(position):
            prefix.append(int(token))
        if len(prefix) == int(position):
            prefix.append(int(token))
        else:
            prefix[int(position)] = int(token)
    eos = old_model.generation_config.eos_token_id
    eos = {int(e) for e in eos} if isinstance(eos, (list, tuple)) else {int(eos)}
    ids, out = torch.tensor([prefix], dtype=torch.long, device=device), []
    with torch.inference_mode():
        for _ in range(MAX_NEW_TOKENS):
            scores = 0
            for model, hidden, weight in ((old_model, old_hidden, OLD_WEIGHT), (new_model, new_hidden, NEW_WEIGHT)):
                logits = model(encoder_outputs=BaseModelOutput(last_hidden_state=hidden), decoder_input_ids=ids,
                               use_cache=False, return_dict=True).logits[:, -1, :]
                scores = scores + weight * torch.log_softmax(logits.float(), dim=-1)
            token = int(scores.argmax(dim=-1).item())
            if token in eos:
                break
            out.append(token)
            ids = torch.cat([ids, torch.tensor([[token]], dtype=torch.long, device=device)], dim=1)
    return processor.batch_decode([out], skip_special_tokens=True)[0].strip() if out else ""


def recognise(audio, frames, notes):
    import torch
    from transformers import WhisperProcessor
    from transformers.modeling_outputs import BaseModelOutput

    for needed in (OLD_LORA_DIR, AV_CHECKPOINT):
        if not needed.exists():
            raise FileNotFoundError("Missing model file: %s" % needed)
    device = device_name()
    processor = WhisperProcessor.from_pretrained(str(OLD_LORA_DIR))
    old = load_lora(OLD_LORA_DIR, device)
    adapter = build_adapter(old.config.d_model)
    adapter.load_state_dict(torch.load(AV_CHECKPOINT, map_location="cpu")["av_adapter"])
    adapter = adapter.to(device).eval()

    features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)
    video = torch.as_tensor(frames, dtype=torch.float32, device=device).unsqueeze(0)
    texts = {"av_text": "", "new_text": "", "fused_text": ""}
    options = dict(language="chinese", task="transcribe", max_new_tokens=MAX_NEW_TOKENS, num_beams=1)
    with torch.inference_mode():
        old_hidden = adapter(old.get_encoder()(input_features=features).last_hidden_state, video)
        tokens = old.generate(input_features=features,
                              encoder_outputs=BaseModelOutput(last_hidden_state=old_hidden), **options)
    texts["av_text"] = processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
    print("HEARD (audio + video):", texts["av_text"], flush=True)

    if NEW_LORA_DIR.is_dir():
        new_processor = WhisperProcessor.from_pretrained(str(NEW_LORA_DIR))
        new = load_lora(NEW_LORA_DIR, device)
        with torch.inference_mode():
            new_hidden = new.get_encoder()(input_features=features).last_hidden_state
            tokens = new.generate(input_features=features, **options)
        texts["new_text"] = new_processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
        print("HEARD (audio only, 2k):", texts["new_text"], flush=True)
        try:
            texts["fused_text"] = fused_decode(processor, old, old_hidden, new, new_hidden, device)
            print("FUSED:", texts["fused_text"], flush=True)
        except Exception as exc:
            notes.append("Combining the two recognisers failed (%s); a single recogniser was used." % type(exc).__name__)
    else:
        notes.append("The second recogniser (outputs/whisper_lora_aishell6_2k) is not installed, so only the "
                     "audio + video recogniser was used.")

    for key, label in (("fused_text", "Both recognisers combined"), ("new_text", "Audio-only recogniser"),
                       ("av_text", "Audio + video recogniser")):
        if texts[key]:
            return texts[key], label, texts, device
    raise RuntimeError("No words could be recognised in this recording.")


def correct(text, texts):
    """Conservative Qwen3 correction through local Ollama. Returns (final text, status)."""
    try:
        import ollama
        names = [m.model for m in ollama.list().models]
    except Exception:
        return text, "skipped · Ollama is not running"
    from modules.qwen3_corrector import QWEN3_MODEL, correct_mandarin_transcription_with_metadata
    if QWEN3_MODEL not in names:
        return text, "skipped · %s is not downloaded" % QWEN3_MODEL
    _, corrected, _, uncertain = correct_mandarin_transcription_with_metadata(
        fused_transcript=text, audio_transcript=texts["new_text"] or None, av_transcript=texts["av_text"] or None)
    if corrected and corrected != text:
        return corrected, "corrected" + (" · marked uncertain" if uncertain else "")
    return text, "no change"


def speak(text, voice, path, rate="+0%"):
    import edge_tts

    async def go():
        await edge_tts.Communicate(text, voice=voice, rate=rate).save(str(path))

    asyncio.run(asyncio.wait_for(go(), timeout=60))
    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError("empty audio")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--audio", default=None, help="separate whispered audio; default: the video's own sound")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-speech-output", action="store_true", help="text only: nothing is sent to Edge TTS")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    res, T, notes = {"video": str(a.video)}, {}, []

    def finish():
        res["notes"] = notes
        res["seconds"] = {k: round(v, 1) for k, v in T.items()}
        (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print("\nFINAL TEXT :", res.get("final_text", ""))
        print("ENGLISH    :", res.get("english", ""))
        print("TIMES (s)  :", res["seconds"], flush=True)

    stage("prepare")
    t = time.time()
    wav = out / "audio.wav"
    extract_audio(a.audio or a.video, wav)
    audio = load_audio_16k(wav)
    duration = len(audio) / 16000
    res["audio_seconds"] = round(duration, 2)
    rms = res["audio_rms"] = float(np.sqrt(np.mean(audio ** 2)))
    T["prepare"] = time.time() - t
    if rms < SILENCE_RMS:
        res["no_speech"], res["final_text"] = True, ""
        notes.append("The recording is silent.")
        return finish()
    if duration > WHISPER_WINDOW_SECONDS:
        notes.append("Only the first %d seconds were recognised; split longer recordings." % WHISPER_WINDOW_SECONDS)
    frames = extract_video_frames(a.video)

    stage("recognise")
    t = time.time()
    heard, path_used, texts, device = recognise(audio, frames, notes)
    res.update(texts, selected_path=path_used, device=device)
    T["recognise"] = time.time() - t

    stage("correct")
    t = time.time()
    final, res["correction"] = correct(heard, texts)
    res["final_text"] = final
    T["correct"] = time.time() - t
    print("MANDARIN:", final, "(correction: %s)" % res["correction"], flush=True)

    stage("translate")
    t = time.time()
    try:
        from modules.mandarin_translator import translate_mandarin_to_english
        res["english"] = translate_mandarin_to_english(final)
    except Exception as exc:
        res["english"] = ""
        notes.append("English translation failed: %s" % str(exc)[:200])
    T["translate"] = time.time() - t
    print("ENGLISH:", res["english"], flush=True)

    stage("speak")
    t = time.time()
    if not a.no_speech_output:
        for key, label, text, voice, rate, name in (
                ("spoken_zh", "Mandarin", final, ZH_VOICE, "-5%", "mandarin.mp3"),
                ("spoken_en", "English", res["english"], EN_VOICE, "+0%", "english.mp3")):
            if not text:
                continue
            try:
                speak(text, voice, out / name, rate)
                res[key] = str(out / name)
            except Exception as exc:
                notes.append("%s speech could not be generated (%s). The voice service needs internet access."
                             % (label, type(exc).__name__))
    T["speak"] = time.time() - t
    finish()


if __name__ == "__main__":
    main()
