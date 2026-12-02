"""Connects the studio page to the two projects. Each language runs ITS OWN pipeline script, inside ITS OWN folder
and Python environment, as a separate process:

  english  -> english/run run_pipeline.py
  mandarin -> mandarin/.venv/bin/python run_pipeline.py

Both are turned into the same result shape, so the page treats the two languages identically.
"""
import csv
import glob
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EN_DIR = ROOT / "english"
ZH_DIR = ROOT / "mandarin"
EN_WORK = EN_DIR / "work"
EN_OUT = EN_WORK / "out"
ZH_OUT = ZH_DIR / "outputs" / "studio"
ZH_PYTHON = ZH_DIR / ".venv" / "bin" / "python"

sys.path.insert(0, str(EN_DIR / "w2n"))          # shared helpers: scoring, charts, audio analysis
from common import clean, edit_distance, read_json  # noqa: E402

LANGS = {
    "english": {
        "name": "English", "badge": "En", "folder": EN_DIR.name,
        "tagline": "Whispered English → written English and a clear, natural voice.",
        "steps": [("prepare", "Prepare", "Read video and sound"), ("recognise", "Recognise", "Two Whisper models listen"),
                  ("lips", "Lip check", "Reads lips if unclear"), ("judge", "Judge", "Picks the best sentence"),
                  ("speak", "Speak", "Creates the clear voice")],
        "text_label": "English text", "audio_label": "Normal speech · English",
        "ref_hint": "e.g. Ask Meera to call me after lunch.",
    },
    "mandarin": {
        "name": "Mandarin", "badge": "中", "folder": ZH_DIR.name,
        "tagline": "Whispered Mandarin → Chinese text and normal speech, plus an English translation and voice.",
        "steps": [("prepare", "Prepare", "Read video and sound"), ("recognise", "Recognise", "Whisper reads sound and video"),
                  ("correct", "Correct", "Fixes character errors"), ("translate", "Translate", "Mandarin to English"),
                  ("speak", "Speak", "Creates both voices")],
        "text_label": "Mandarin text · 普通话", "audio_label": "Normal speech · Mandarin",
        "ref_hint": "例如：躺在草地上看着蓝天",
    },
}


# ---------------------------------------------------------------- state of each project
def finetuned_model():
    runs = [p for p in glob.glob(str(EN_WORK / "runs" / "*" / "merged")) if os.path.exists(os.path.join(p, "config.json"))]
    preferred = str(EN_WORK / "runs" / "turbo_synth" / "merged")
    return preferred if preferred in runs else (max(runs, key=os.path.getmtime) if runs else None)


def cloud_judge():
    """True when a cloud key is configured. Only checks that it exists; the value is read by english/run alone."""
    if os.environ.get("STUDIO_LOCAL_JUDGE"):
        return False
    if os.environ.get("GROQ_API_KEY"):
        return True
    env = EN_WORK / ".env"
    return env.exists() and bool(re.search(r"(?m)^\s*(export\s+)?GROQ_API_KEY=\S+", env.read_text(errors="ignore")))


def _hf_cached(repo):
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    base = hub / ("models--" + repo.replace("/", "--")) / "snapshots"
    return any(base.glob("*/*.safetensors")) or any(base.glob("*/pytorch_model*.bin"))


def _ollama_up():
    try:
        with socket.create_connection(("127.0.0.1", 11434), timeout=0.3):
            return True
    except OSError:
        return False


def preflight(lang):
    """[(state, label, detail)] with state ok | warn | bad. 'bad' means the pipeline cannot run."""
    items = []
    if not shutil.which("ffmpeg"):
        items.append(("bad", "FFmpeg", "not installed · brew install ffmpeg"))
    if lang == "english":
        if not (EN_WORK / "env" / "bin" / "python").exists():
            items.append(("bad", "Environment", "missing · run english/setup_mac.sh"))
        items.append(("ok", "Fine-tuned recogniser", "installed") if finetuned_model() else
                     ("warn", "Fine-tuned recogniser", "missing · original Whisper is used"))
        items.append(("ok", "Lip reader", "joins when audio is unclear") if (EN_WORK / "lipenv" / "bin" / "python").exists()
                     else ("warn", "Lip reader", "not installed"))
        items.append(("ok", "Judge", "cloud" if cloud_judge() else "on this Mac"))
        items.append(("ok", "Voice", "on this Mac"))
    else:
        if not ZH_PYTHON.exists():
            items.append(("bad", "Environment", "missing · run mandarin/setup_mac.sh"))
        ready = (ZH_DIR / "outputs" / "whisper_lora_small").is_dir() and (ZH_DIR / "outputs" / "av_transcription_full.pt").is_file()
        items.append(("ok", "Audio + video recogniser", "installed") if ready else
                     ("bad", "Audio + video recogniser", "model files missing in outputs/"))
        items.append(("ok", "Second recogniser", "installed") if (ZH_DIR / "outputs" / "whisper_lora_aishell6_2k").is_dir()
                     else ("warn", "Second recogniser", "not installed · accuracy is limited"))
        items.append(("ok", "Correction", "Ollama running") if _ollama_up() else
                     ("warn", "Correction", "Ollama is off · step is skipped"))
        items.append(("ok", "Translator", "downloaded") if _hf_cached("facebook/nllb-200-distilled-600M") else
                     ("warn", "Translator", "downloads on first use (2.5 GB)"))
        items.append(("ok", "Voices", "online service"))
    return items


def privacy_note(lang):
    if lang == "mandarin":
        return ("Recognition and translation run on this Mac. The final text (not your recording) is sent to "
                "Microsoft’s online speech service to create the voices.")
    if cloud_judge():
        return "Your recording stays on this Mac. Only the transcript text is sent to a cloud service for the Judge step."
    return "Everything runs on this Mac. Nothing is sent anywhere."


def test_clips(lang):
    """[(label, 'path|sentence')] from the project's own test clips (English only; the Mandarin project ships none)."""
    out = []
    if lang != "english":
        return out
    for folder, kind in (("clips_whisper", "Whispered"), ("clips_normal", "Normal voice")):
        refs = EN_DIR / folder / "refs.csv"
        if not refs.exists():
            continue
        with open(refs, encoding="utf-8") as f:
            for i, row in enumerate(csv.DictReader(f), 1):
                copy = EN_WORK / "clips" / folder / row["file"]          # lossless copy, preferred
                path = copy if copy.exists() else EN_DIR / folder / row["file"]
                if path.exists():
                    out.append(("%s %02d · %s" % (kind, i, row["text"]), "%s|%s" % (path, row["text"])))
    return out


# ---------------------------------------------------------------- running
def new_run_dir(lang):
    base = EN_OUT if lang == "english" else ZH_OUT
    stamp = time.strftime("ui_%Y%m%d_%H%M%S")
    path, n = base / stamp, 1
    while path.exists():
        n += 1
        path = base / ("%s_%d" % (stamp, n))
    path.mkdir(parents=True)
    return path


def prepare_clip(video, audio, out):
    """Any webcam/phone video (plus an optional separate sound file) -> 25 fps mp4 with LOSSLESS audio."""
    clip = out / "input.mp4"
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(video)]
    if audio:
        cmd += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0"]
    cmd += ["-r", "25", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "alac", str(clip)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("The recording could not be read. " + p.stderr.strip()[-300:])
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                            "-of", "csv=p=0", str(clip)], capture_output=True, text=True)
    if not probe.stdout.strip():
        raise RuntimeError("This video has no sound. Add the audio under “Sound recorded separately?”.")
    return clip


def command(lang, clip, out):
    if lang == "english":
        cmd = [str(EN_DIR / "run"), "run_pipeline.py", "--video", str(clip), "--out", str(out), "--profile", "local",
               "--llm", "groq" if cloud_judge() else "mlx"]
        if finetuned_model():
            cmd += ["--lora-model", finetuned_model(), "--add-original"]
        if (EN_WORK / "lipenv" / "bin" / "python").exists():
            cmd.append("--lips")                  # the pipeline only reads lips when the audio is unclear
        return cmd, EN_DIR
    return [str(ZH_PYTHON), str(ZH_DIR / "run_pipeline.py"), "--video", str(clip), "--out", str(out)], ZH_DIR


def stage_of(lang, line):
    """The step that is running AFTER this output line, or None."""
    if lang == "mandarin":
        return line.split()[1] if line.startswith("@@stage ") else None
    if line.startswith("audio:"):
        return "recognise"
    if line.startswith("HEARD (original turbo)") or (line.startswith("HEARD (audio)") and not finetuned_model()):
        return "lips"
    if line.startswith("LIPS say:") or "lip reader skipped" in line:
        return "judge"
    if line.startswith("FUSED:") or line.startswith("No speech in the audio:"):
        return "speak"
    return None


NOISE = re.compile(r"^(@@stage|objc\[|[WI]\d{4} |\[transformers\]|Loading weights|INFO:|WARNING:)|FutureWarning|"
                   r"torch\.load\(|it/s\]|warnings\.warn|WeightNorm|unauthenticated|^\s*$")


def tidy_log(lang, lines):
    text = "\n".join(l for l in lines if not NOISE.search(l))
    if lang == "english":                          # the page calls the combining model "Judge" only
        text = re.sub(r"fuse\((groq|mlx|gemini|openrouter)\)", "judge", text)
        text = re.sub(r"(?i)\b(gpt-oss-\w+|qwen[\w.-]*|groq)\b", "judge", text)
    return text[-7000:]


def stream(lang, clip, out):
    """Runs the language's pipeline. Yields (stage or None, line); the final yield is ('__exit__', returncode)."""
    cmd, cwd = command(lang, clip, out)
    env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", PYTORCH_ENABLE_MPS_FALLBACK="1")
    env.pop("VIRTUAL_ENV", None)
    if lang == "english":
        env.pop("W2N_HOME", None)
    proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace")
    try:
        for line in proc.stdout:
            line = line.rstrip("\n")
            yield stage_of(lang, line), line
        yield "__exit__", proc.wait()
    finally:
        if proc.poll() is None:                    # page closed or run cancelled
            proc.kill()


# ---------------------------------------------------------------- results
def _exists(path):
    return path if path and os.path.exists(path) else None


def result(lang, out):
    """result.json of either project -> one shape, or None when the run produced nothing."""
    res = read_json(str(out / "result.json"), None)
    if not res:
        return None
    r = {"text": res.get("final_text", ""), "english": "", "audio": None, "english_audio": None,
         "input_wav": str(out / "audio.wav"), "notes": [], "rows": [], "seconds": res.get("seconds", {})}
    if lang == "english":
        r["audio"] = _exists(res.get("spoken_wav")) if r["text"] else None
        ft = finetuned_model()
        texts = res.get("all_audio_texts") or [res.get("audio_text", "")]
        names = ["Fine-tuned Whisper", "Original Whisper"] if ft else ["Whisper"]
        for i, t in enumerate(texts):
            r["rows"].append((names[i] if i < len(names) else "Recogniser %d" % (i + 1), t,
                              "ignored · no speech" if res.get("no_speech") else ""))
        conf = res.get("audio_logprob")
        if conf is not None and not res.get("no_speech"):
            i = len(texts) - 1 if ft else 0
            r["rows"][i] = r["rows"][i][:2] + ("audio clear" if conf > -0.5 else "audio unclear",)
        if res.get("lip_text"):
            r["rows"].append(("Lip reader", res["lip_text"], "used · lips only" if res.get("no_speech") else
                              ("used · audio unclear" if res.get("lips_used") else "not used")))
        elif "lips" not in r["seconds"] and (EN_WORK / "lipenv").exists():
            r["rows"].append(("Lip reader", "—", "skipped · audio clear"))
        if "fusion_accepted" in res:
            r["rows"].append(("Judge", r["text"], "decided" if res["fusion_accepted"] else "kept a recogniser’s text"))
        if res.get("no_speech"):
            r["notes"].append("No speech in the audio. " + ("The text was read from the lips alone." if r["text"] else
                                                             "No words could be read from the lips either."))
    else:
        r.update(english=res.get("english", ""), audio=_exists(res.get("spoken_zh")),
                 english_audio=_exists(res.get("spoken_en")), notes=res.get("notes", []))
        if not res.get("no_speech"):
            r["rows"].append(("Audio + video recogniser", res.get("av_text") or "—", ""))
            r["rows"].append(("Audio-only recogniser", res.get("new_text") or "—",
                              "" if res.get("new_text") else "not available"))
            if res.get("fused_text"):
                r["rows"].append(("Combined", res["fused_text"], "used"))
            r["rows"].append(("Correction", r["text"], res.get("correction", "")))
            r["rows"].append(("Translation", r["english"] or "—", "NLLB-200"))
    return r


def accuracy(lang, reference, hypothesis):
    """None, or word (English) / character (Mandarin) error counts with the aligned tokens."""
    if not (reference or "").strip() or not hypothesis:
        return None
    if lang == "english":
        ref, hyp, unit = clean(reference).split(), clean(hypothesis).split(), "word"
    else:
        norm = lambda s: [c for c in unicodedata.normalize("NFKC", s).lower() if c.isalnum()]
        ref, hyp, unit = norm(reference), norm(hypothesis), "character"
    if not ref:
        return None
    return {"ref": ref, "hyp": hyp, "unit": unit, "errors": edit_distance(ref, hyp), "total": len(ref)}
