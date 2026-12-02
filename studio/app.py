"""Whisper to Speech Studio: pick Mandarin or English, then record or upload a whisper.

  ./start.sh            then open http://127.0.0.1:7860   (only this Mac can reach it)
"""
import os
import time

import gradio as gr

import pipelines as P
import views as V
import theme
import audio_view
import results_view

CONVERT = "Convert to speech"


def bare(value="", **kw):
    return gr.HTML(value, container=False, padding=False, elem_classes="s-bare", **kw)


def section(number, title):
    return '<div class="s-section"><b>%d</b>%s</div>' % (number, title)


def empty_outputs(lang):
    """Values for OUTPUTS in their starting state."""
    info = P.LANGS[lang]
    return [V.tracker(lang),
            "",                                                                       # alerts
            V.text_card(info["text_label"], zh=lang == "mandarin"),
            gr.update(value=None, label=info["audio_label"]),
            V.text_card("English translation"),
            None,                                                                     # English audio
            gr.update(value=None, visible=False),                                     # transcript download
            "",                                                                       # insights
            "",                                                                       # log
            ""]                                                                       # audio graphs


def choose(lang):
    info = P.LANGS[lang]
    clips = P.test_clips(lang)
    problems = V.blocked(lang)
    return [lang, gr.update(visible=False), gr.update(visible=True), V.topbar(lang), V.workspace_head(lang),
            None, None, gr.update(choices=clips, value=None, visible=bool(clips)),
            gr.update(value="", placeholder=info["ref_hint"]),
            '<div class="s-privacy">%s</div>' % V.E(P.privacy_note(lang)),
            gr.update(interactive=not problems),
            gr.update(visible=lang == "mandarin"),
            V.measured_results(lang)] + empty_outputs(lang)


def go_home():
    return [gr.update(visible=True), gr.update(visible=False), V.topbar(), V.choice_card("mandarin"), V.choice_card("english")]


def pick_clip(choice):
    if not choice:
        return gr.update(), gr.update()
    path, sentence = choice.split("|", 1)
    return path, sentence


def transcript_file(lang, r, out):
    lines = ["%s transcript" % P.LANGS[lang]["name"], r["text"]]
    if r["english"]:
        lines += ["", "English translation", r["english"]]
    path = out / "transcript.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def convert(lang, video, audio, reference):
    """Generator: streams the step tracker while the language's own pipeline runs."""
    keep = [gr.update()] * 9                                  # everything except the tracker
    if not video:
        raise gr.Error("Record, upload or pick a test clip first.")
    info = P.LANGS[lang]
    blank = empty_outputs(lang)
    t0 = time.time()
    current = "prepare"
    yield [V.tracker(lang, current, elapsed=0)] + blank[1:]

    def failure(message, log=""):
        values = [V.tracker(lang, current, failed=True), V.alert(message)] + blank[2:]
        values[8] = log
        return values

    try:
        out = P.new_run_dir(lang)
        clip = P.prepare_clip(video, audio, out)
    except Exception as exc:
        yield failure(str(exc))
        return
    lines, code = [], 1
    try:
        for stage, line in P.stream(lang, clip, out):
            if stage == "__exit__":
                code = line
                continue
            lines.append(line)
            if stage:
                current = stage
                yield [V.tracker(lang, current, elapsed=time.time() - t0)] + keep
    except Exception as exc:
        yield failure("The pipeline could not start: %s" % exc)
        return
    total = time.time() - t0
    log = "Pipeline folder: %s\nSaved in: %s\nTotal: %.1f s\n\n%s" % (info["folder"], out, total, P.tidy_log(lang, lines))
    r = P.result(lang, out)
    if code != 0 or r is None:
        last = next((l for l in reversed(lines) if l.strip()), "")
        yield failure("Processing stopped (exit %s). %s Open “Run details” for the full log." % (code, P.tidy_log(lang, [last])[:200]), log)
        return

    notes = "".join(V.alert(n, "note") for n in r["notes"])
    zh = lang == "mandarin"
    nothing = "No words were recognised."
    graphs = audio_view.section(r["input_wav"], r["audio"]) if os.path.exists(r["input_wav"]) else ""
    download = gr.update(value=transcript_file(lang, r, out), visible=True) if r["text"] else gr.update(value=None, visible=False)
    yield [V.tracker(lang, done=True, elapsed=total),
           notes,
           V.text_card(info["text_label"], r["text"], nothing, zh=zh),
           gr.update(value=r["audio"], label=info["audio_label"]),
           V.text_card("English translation", r["english"], "No translation was produced."),
           r["english_audio"],
           download,
           V.accuracy_card(lang, reference, r["text"]) + V.reasoning_card(r),
           log,
           graphs]


with gr.Blocks(title="Whisper to Speech Studio") as ui:
    lang = gr.State("english")
    top = bare(V.topbar())

    # ------------------------------------------------ screen 1: choose a language
    with gr.Column(visible=True, elem_classes="s-col") as home:
        bare(V.hero())
        with gr.Row(equal_height=True, elem_classes="s-pick"):
            with gr.Column(elem_classes="s-pickcol", min_width=320):
                zh_card = bare(V.choice_card("mandarin"))
                zh_btn = gr.Button("Continue with Mandarin  →", variant="primary", size="lg")
            with gr.Column(elem_classes="s-pickcol", min_width=320):
                en_card = bare(V.choice_card("english"))
                en_btn = gr.Button("Continue with English  →", variant="primary", size="lg")

    # ------------------------------------------------ screen 2: the workspace of the chosen language
    with gr.Column(visible=False, elem_classes="s-col") as work:
        back = gr.Button("←  Change language", size="sm", elem_classes="s-back")
        head = bare()
        steps = bare()
        with gr.Row(elem_classes="s-main"):
            with gr.Column(scale=5, min_width=340, elem_classes="s-col"):
                bare(section(1, "Your whisper"))
                video = gr.Video(sources=["upload", "webcam"], label="Record or upload a video (face and voice)", height=300)
                clips = gr.Dropdown(choices=[], value=None, label="Or try a test clip", visible=False)
                with gr.Accordion("Sound recorded separately?", open=False):
                    audio = gr.Audio(sources=["upload"], type="filepath", label="Whispered audio that matches the video")
                reference = gr.Textbox(label="What was actually said (optional, checks accuracy)")
                with gr.Row():
                    go = gr.Button(CONVERT, variant="primary", size="lg", scale=3)
                    clear = gr.Button("Clear", size="lg", scale=1)
                privacy = bare()
            with gr.Column(scale=6, min_width=360, elem_classes="s-col"):
                bare(section(2, "Your result"))
                alerts = bare()
                text = bare()
                speech = gr.Audio(type="filepath", interactive=False, label="Normal speech")
                with gr.Column(visible=False, elem_classes="s-col") as translation:
                    english = bare()
                    english_speech = gr.Audio(type="filepath", interactive=False, label="Normal speech · English")
                download = gr.DownloadButton("Download text (.txt)", visible=False)
        insights = bare()
        graphs = bare()
        with gr.Accordion("Measured accuracy of this pipeline", open=False):
            measured = bare()
        with gr.Accordion("Run details", open=False):
            log = gr.Textbox(lines=12, max_lines=30, show_label=False)

    outputs = [steps, alerts, text, speech, english, english_speech, download, insights, log, graphs]
    on_choose = [lang, home, work, top, head, video, audio, clips, reference, privacy, go, translation, measured] + outputs
    zh_btn.click(lambda: choose("mandarin"), None, on_choose, show_progress="hidden")
    en_btn.click(lambda: choose("english"), None, on_choose, show_progress="hidden")
    back.click(go_home, None, [home, work, top, zh_card, en_card], show_progress="hidden")
    clips.input(pick_clip, clips, [video, reference], show_progress="hidden")

    def lock():
        return gr.update(value="Converting…", interactive=False), gr.update(interactive=False), gr.update(interactive=False)

    def unlock():
        return gr.update(value=CONVERT, interactive=True), gr.update(interactive=True), gr.update(interactive=True)

    controls = [go, back, clear]
    go.click(lock, None, controls, show_progress="hidden") \
      .then(convert, [lang, video, audio, reference], outputs, show_progress="hidden",
            concurrency_limit=1, concurrency_id="pipeline") \
      .then(unlock, None, controls, show_progress="hidden")       # .then also runs after an error
    clear.click(lambda l: [None, None, None, ""] + empty_outputs(l), lang,
                [video, audio, clips, reference] + outputs, show_progress="hidden")


if __name__ == "__main__":
    P.ZH_OUT.mkdir(parents=True, exist_ok=True)
    ui.queue().launch(
        server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)), inbrowser=bool(os.environ.get("STUDIO_OPEN")),
        theme=theme.THEME, css=results_view.CSS + audio_view.CSS + theme.CSS, head=results_view.HEAD + theme.HEAD,
        # only these folders may be served to the page (work/.env stays private)
        allowed_paths=[str(P.EN_OUT), str(P.ZH_OUT), str(P.EN_WORK / "clips"),
                       str(P.EN_DIR / "clips_whisper"), str(P.EN_DIR / "clips_normal")])
