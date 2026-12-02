"""HTML pieces of the studio page. All text that comes from files, models or the user is escaped."""
import csv
import difflib
import functools
import html
import unicodedata

from pipelines import LANGS, ZH_DIR, accuracy, preflight      # first: puts english/w2n on the import path
import results_view
from common import edit_distance

E = html.escape


def topbar(lang=None):
    where = ('<span class="s-crumb">%s pipeline</span>' % E(LANGS[lang]["name"])) if lang else ""
    return ('<div class="s-top"><div class="s-logo"><i></i><i></i><i></i><i></i><i></i></div>'
            '<div class="s-brand">Whisper to Speech <span>Studio</span></div>%s</div>') % where


def hero():
    return ('<div class="s-hero"><h1>Turn a whisper into clear speech</h1>'
            '<p>Choose the language you are whispering in. You will get the written text and a normal voice.</p></div>')


def checks(lang):
    return '<ul class="s-checks">%s</ul>' % "".join(
        '<li class="%s"><i></i><span>%s</span><em>%s</em></li>' % (state, E(label), E(detail))
        for state, label, detail in preflight(lang))


def choice_card(lang):
    info = LANGS[lang]
    flow = "".join("<span>%s</span>" % E(name) for _, name, _ in info["steps"])
    return ('<div class="s-choice"><div class="s-badge">%s</div><h2>%s</h2><p>%s</p><div class="s-flow">%s</div>%s</div>') % (
        E(info["badge"]), E(info["name"]), E(info["tagline"]), flow, checks(lang))


def blocked(lang):
    return [detail for state, label, detail in preflight(lang) if state == "bad"]


def workspace_head(lang):
    info = LANGS[lang]
    warn = [(label, detail) for state, label, detail in preflight(lang) if state != "ok"]
    notice = ""
    if warn:
        notice = '<div class="s-notice">%s</div>' % "".join(
            "<div><b>%s</b> — %s</div>" % (E(a), E(b)) for a, b in warn)
    return ('<div class="s-wshead"><div class="s-badge small">%s</div><div><h2>%s</h2><p>%s</p></div></div>%s') % (
        E(info["badge"]), E(info["name"]), E(info["tagline"]), notice)


def tracker(lang, current=None, seen=(), failed=False, done=False, elapsed=None):
    """Step indicator. seen = steps that have started, in order."""
    cells = []
    order = [s[0] for s in LANGS[lang]["steps"]]
    at = order.index(current) if current in order else -1
    for i, (key, name, sub) in enumerate(LANGS[lang]["steps"]):
        if done:
            state = "done"
        elif i < at:
            state = "done"
        elif i == at:
            state = "fail" if failed else "run"
        else:
            state = "wait"
        mark = {"done": "✓", "fail": "!", "run": "", "wait": str(i + 1)}[state]
        cells.append('<li class="%s"><b>%s</b><div><span>%s</span><em>%s</em></div></li>' % (state, mark, E(name), E(sub)))
    status = ("Finished in %.1f s" % elapsed if done and elapsed is not None else
              "Stopped" if failed else
              "Working… %.0f s" % elapsed if current and elapsed is not None else "Ready")
    return '<div class="s-track" role="status"><ol>%s</ol><div class="s-status">%s</div></div>' % ("".join(cells), E(status))


def text_card(label, text="", placeholder="Your text will appear here.", zh=False):
    head = '<div class="s-label"><span>%s</span>%s</div>' % (
        E(label), '<button type="button" class="s-copy" data-copy="%s">Copy</button>' % E(text, quote=True) if text else "")
    body = ('<div class="s-text%s">%s</div>' % (" zh" if zh else "", E(text)) if text else
            '<div class="s-placeholder">%s</div>' % E(placeholder))
    return '<div class="s-result%s">%s%s</div>' % ("" if text else " empty", head, body)


def alert(message, kind="error"):
    title = "Could not convert" if kind == "error" else "Please note"
    return '<div class="s-alert %s"><b>%s</b><span>%s</span></div>' % (kind, title, E(message))


def accuracy_card(lang, reference, text):
    a = accuracy(lang, reference, text)
    if not a:
        return ""
    joiner = " " if a["unit"] == "word" else ""
    parts = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a["ref"], b=a["hyp"], autojunk=False).get_opcodes():
        if op == "equal":
            parts += [E(w) for w in a["hyp"][j1:j2]]
        else:
            parts += ['<span class="s-miss">%s</span>' % E(w) for w in a["ref"][i1:i2]]
            parts += ['<span class="s-bad">%s</span>' % E(w) for w in a["hyp"][j1:j2]]
    rate = 100 * a["errors"] / a["total"]
    verdict = "Perfect match" if not a["errors"] else "%d %s error%s in %d" % (
        a["errors"], a["unit"], "" if a["errors"] == 1 else "s", a["total"])
    return ('<div class="s-card"><div class="s-label"><span>Accuracy check</span></div><div class="s-metrics">'
            '<div><b>%.0f%%</b><span>%s accuracy</span></div><div><b>%.0f%%</b><span>%s error rate</span></div>'
            '<div class="s-verdict%s">%s</div></div><div class="s-diff">%s</div>'
            '<div class="s-legend"><span class="s-bad">recognised wrongly</span><span class="s-miss">missed</span></div></div>') % (
        max(0, 100 - rate), a["unit"], rate, a["unit"], "" if a["errors"] else " good", E(verdict), joiner.join(parts))


STEP_NAMES = {"extract_audio": "Audio", "asr(hf)": "Fine-tuned Whisper", "asr(mlx)": "Whisper",
              "asr(original)": "Original Whisper", "lips": "Lip reader", "speak": "Voice", "prepare": "Prepare",
              "recognise": "Recognise", "correct": "Correct", "translate": "Translate"}


def reasoning_card(r):
    if not r["rows"]:
        return ""
    body = "".join("<tr><td>%s</td><td>%s</td><td>%s</td></tr>" % tuple(E(str(c)) for c in row) for row in r["rows"])
    times = " · ".join("%s %.1f s" % (STEP_NAMES.get(k, "Judge" if k.startswith("fuse") else k), v)
                       for k, v in r["seconds"].items())
    return ('<div class="s-card"><div class="s-label"><span>How the result was reached</span></div>'
            '<table class="s-table"><tbody>%s</tbody></table><div class="s-times">%s</div></div>') % (body, E(times))


# ---------------------------------------------------------------- measured results
@functools.lru_cache(maxsize=1)
def _mandarin_scores():
    """Corpus CER of the saved official-test predictions (same normaliser as score_official_predictions.py)."""
    norm = lambda s: "".join(c for c in unicodedata.normalize("NFKC", s or "").lower() if c.isalnum())
    out = []
    for label, name in (("Whisper-small, original", "small"), ("Whisper-small + project LoRA", "lora"),
                        ("Whisper large-v3, comparison only", "large_v3")):
        path = ZH_DIR / "outputs" / "evaluation" / ("official_test_%s_predictions.csv" % name)
        if not path.exists():
            continue
        errors = chars = exact = clips = 0
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                ref, hyp = norm(row["reference"]), norm(row["prediction"])
                errors, chars = errors + edit_distance(ref, hyp), chars + len(ref)
                exact, clips = exact + (ref == hyp), clips + 1
        out.append((label, name, 100 * errors / max(chars, 1), exact, clips))
    return tuple(out)


def _mandarin_results():
    rows = _mandarin_scores()
    if not rows:
        return ""
    W, L, R, row, top = 600, 228, 548, 34, 6
    vmax = 10 * (int(max(r[2] for r in rows) / 10) + 1)
    bottom = top + row * len(rows)
    svg = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Character error rate by Mandarin recogniser">' % (W, bottom + 30),
           results_view._xaxis(L, R, top, bottom, vmax, 10)]
    for i, (label, key, cer, _, _) in enumerate(rows):
        y, used = top + i * row + 8, key == "lora"
        x1 = L + (R - L) * cer / vmax
        svg.append('<text class="v-cat%s" x="%d" y="%.1f" text-anchor="end">%s</text>' % (" strong" if used else "", L - 10, y + 13, E(label)))
        svg.append('<g class="v-mark"%s><rect class="v-hit" x="%d" y="%.1f" width="%d" height="%d"/><path class="%s" d="%s"/></g>' % (
            results_view._tip("%.1f%% character errors" % cer, label), L, top + i * row, R - L, row,
            "v-accent" if used else "v-context", results_view._hbar(L, x1, y, 18)))
        svg.append('<text class="v-val%s" x="%.1f" y="%.1f">%.1f%%</text>' % (" strong" if used else "", x1 + 6, y + 13, cer))
    svg.append("</svg>")
    chart = results_view.card("Character errors by recogniser", "Lower is better · %s official-test whispered clips" % format(rows[0][4], ","),
                              "".join(svg), "Highlighted: the text recogniser this pipeline builds on. Its video adapter "
                              "has not been scored separately, and large-v3 is not used here.")
    table = results_view.table(["Recogniser", "Character error rate", "Exactly right"],
                               [(l, "%.2f%%" % c, "%s / %s" % (format(x, ","), format(n, ","))) for l, _, c, x, n in rows])
    return ('<div class="w2s-viz"><div class="v-charts">%s</div><details class="v-details">'
            '<summary>Show the numbers as a table</summary>%s</details></div>') % (chart, table)


def measured_results(lang):
    body = _mandarin_results() if lang == "mandarin" else results_view.section(results_view.load())
    return body or '<div class="s-placeholder">No saved evaluation results were found.</div>'
