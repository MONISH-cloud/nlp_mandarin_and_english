"""Audio graphs for one conversion: the input whisper versus the spoken output.

waveform (with the loudest and the quietest moment marked), loudness over time (one dB axis, both signals, hover
values), and a spectrogram (which frequencies are present: whispers have no voice harmonics, the clear voice does).
Uses the colour tokens and the tooltip of results_view (scoped under .w2s-viz)."""
import base64, html, io
import numpy as np

E = html.escape
FLOOR = -80.0          # dBFS shown as "silence"
W, L, R = 600, 52, 584  # svg width and plot edges (shared by every panel so the time axes line up)


def _read(path):
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def _frames_db(x, sr, win=0.02):
    """RMS level per 20 ms frame in dBFS, lightly smoothed."""
    n = max(1, int(sr * win))
    k = len(x) // n
    if k == 0:
        return np.array([FLOOR]), win
    rms = np.sqrt(np.mean(x[: k * n].reshape(k, n) ** 2, axis=1) + 1e-12)
    db = np.maximum(FLOOR, 20 * np.log10(rms + 1e-12))
    if k >= 3:
        db = np.convolve(np.pad(db, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    return db, win


def _stats(db):
    """peak, average of the active part (within 35 dB of the peak), quietest moment inside the speech."""
    peak_i = int(np.argmax(db))
    peak = float(db[peak_i])
    active = db > max(FLOOR + 1, peak - 35)
    idx = np.flatnonzero(active)
    avg = float(10 * np.log10(np.mean(10 ** (db[active] / 10)))) if idx.size else FLOOR
    low_i = peak_i
    if idx.size > 2:
        inner = np.arange(idx[0], idx[-1] + 1)               # between the first and last sound: the pauses
        low_i = int(inner[np.argmin(db[inner])])
    return {"peak": peak, "peak_i": peak_i, "avg": avg, "low": float(db[low_i]), "low_i": low_i,
            "range": float(np.percentile(db[active], 95) - np.percentile(db[active], 10)) if idx.size > 3 else 0.0}


def _tip(value, label):
    return ' tabindex="0" data-tip-v="%s" data-tip-l="%s" aria-label="%s: %s"' % (E(value), E(label), E(label), E(value))


def _time_axis(tmax, y_top, y_bot):
    step = 0.5 if tmax <= 4 else (1.0 if tmax <= 10 else 2.0)
    out, t = [], 0.0
    while t <= tmax + 1e-9:
        x = L + (R - L) * t / tmax
        out.append('<line class="v-grid" x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f"/>' % (x, x, y_top, y_bot))
        out.append('<text class="v-tick" x="%.1f" y="%.1f" text-anchor="middle">%s s</text>' % (x, y_bot + 15, ("%.1f" % t).rstrip("0").rstrip(".")))
        t += step
    return "".join(out)


# ---------------------------------------------------------------- waveform
def waveform_panel(x, sr, tmax, name, cls, st, db, win):
    """Mirrored envelope scaled to this signal's own peak; marks the loudest and the quietest moment."""
    H, top = 92, 8
    mid, half = top + H / 2, H / 2 - 4
    dur = len(x) / sr
    bins = max(2, int(round((R - L) * dur / tmax / 2)))      # one bin per 2 px
    env = np.array([np.abs(c).max() if c.size else 0.0 for c in np.array_split(x, bins)])
    scale = env.max() or 1.0
    xs = L + (R - L) * (np.arange(bins) + 0.5) / bins * dur / tmax
    up = " ".join("%.1f,%.1f" % (a, mid - half * e / scale) for a, e in zip(xs, env))
    dn = " ".join("%.1f,%.1f" % (a, mid + half * e / scale) for a, e in zip(xs[::-1], env[::-1]))
    out = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Waveform of the %s">' % (W, top + H + 22, E(name.lower())),
           _time_axis(tmax, top, top + H),
           '<line class="v-axis" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>' % (L, R, mid, mid),
           '<text class="v-tick" x="%d" y="%.1f" text-anchor="end">peak</text>' % (L - 8, top + 8),
           '<text class="v-tick" x="%d" y="%.1f" text-anchor="end">0</text>' % (L - 8, mid + 4),
           '<polygon class="a-wave %s" points="%s %s"/>' % (cls, up, dn)]
    for key, word in (("peak", "Loudest"), ("low", "Quietest")):
        t = (st[key + "_i"] + 0.5) * win
        if key == "low" and st["low_i"] == st["peak_i"]:
            continue
        px = L + (R - L) * t / tmax
        y = top + 2 if key == "peak" else top + H - 2
        anchor = "end" if px > R - 90 else "start"
        dx = -6 if anchor == "end" else 6
        out.append('<line class="a-mark-line" x1="%.1f" x2="%.1f" y1="%d" y2="%d"/>' % (px, px, top, top + H))
        out.append('<g class="v-mark"%s><circle class="v-hit" cx="%.1f" cy="%.1f" r="12"/>'
                   '<circle class="v-dot a-key %s" cx="%.1f" cy="%.1f" r="5"/></g>' % (
                       _tip("%.0f dB" % st[key], "%s · %s at %.2f s" % (name, word.lower(), t)), px, y, cls, px, y))
        out.append('<text class="v-val a-lab" x="%.1f" y="%.1f" text-anchor="%s">%s %.0f dB</text>' % (
            px + dx, y + (12 if key == "peak" else -6), anchor, word, st[key]))
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------- loudness over time
def loudness_chart(series, tmax):
    """series: [(name, cls, db, win)]. One dB axis; a hover column every 40 ms shows both values."""
    top, bot = 10, 190
    lo = max(FLOOR, 10 * np.floor(min(float(np.percentile(d, 5)) for _, _, d, _ in series) / 10) - 10)
    hi = min(0.0, 10 * np.ceil(max(float(d.max()) for _, _, d, _ in series) / 10))
    if hi - lo < 20:
        lo = hi - 20
    yv = lambda v: bot - (bot - top) * (min(max(v, lo), hi) - lo) / (hi - lo)
    xt = lambda t: L + (R - L) * t / tmax
    out = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Loudness over time of the whisper and the clear voice">' % (W, bot + 26),
           _time_axis(tmax, top, bot)]
    v = lo
    while v <= hi + 1e-9:
        out.append('<line class="%s" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>' % ("v-axis" if v == lo else "v-grid", L, R, yv(v), yv(v)))
        out.append('<text class="v-tick" x="%d" y="%.1f" text-anchor="end">%d dB</text>' % (L - 8, yv(v) + 4, v))
        v += 10
    for name, cls, db, win in series:
        pts = " ".join("%.1f,%.1f" % (xt((i + 0.5) * win), yv(d)) for i, d in enumerate(db))
        out.append('<polyline class="a-line %s" points="%s"/>' % (cls, pts))
    step, t = 0.04, 0.0
    while t < tmax:
        vals = []
        for name, _, db, win in series:
            i = int(t / win)
            vals.append("%s %s" % (name, "%.0f dB" % db[i] if i < len(db) else "–"))
        x0, x1 = xt(t), xt(min(tmax, t + step))
        out.append('<g class="a-col"%s><rect class="v-hit" x="%.1f" y="%d" width="%.2f" height="%d"/>'
                   '<line class="a-cross" x1="%.1f" x2="%.1f" y1="%d" y2="%d"/></g>' % (
                       _tip(" · ".join(vals), "at %.2f s" % t), x0, top, x1 - x0 + 0.3, bot - top, (x0 + x1) / 2, (x0 + x1) / 2, top, bot))
        t += step
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------- spectrogram
def _spec_png(x, sr, rgb):
    """0-8 kHz, 10 ms hop, ~31 Hz bins, 70 dB range; colour = accent, opacity = energy (works in light and dark)."""
    from PIL import Image
    hop, nfft = int(sr * 0.01), int(sr * 0.032)
    if len(x) < nfft:
        x = np.pad(x, (0, nfft - len(x)))
    n = 1 + (len(x) - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(n)[:, None]
    S = np.abs(np.fft.rfft(x[idx] * np.hanning(nfft), axis=1))
    S = S[:, : int(8000 / (sr / nfft)) + 1]
    db = 20 * np.log10(S + 1e-9)
    a = np.clip((db - (db.max() - 70)) / 70, 0, 1) ** 1.3
    img = np.zeros((a.shape[1], a.shape[0], 4), np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = rgb
    img[..., 3] = (a.T[::-1] * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img, "RGBA").save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def spectrogram_panel(x, sr, tmax, name, rgb):
    H, top = 110, 6
    dur = len(x) / sr
    out = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Spectrogram of the %s">' % (W, top + H + 22, E(name.lower())),
           _time_axis(tmax, top, top + H)]
    for k in (0, 2, 4, 6, 8):
        y = top + H - H * k / 8
        out.append('<text class="v-tick" x="%d" y="%.1f" text-anchor="end">%d kHz</text>' % (L - 8, y + 4, k))
    out.append('<rect class="a-spec-bg" x="%d" y="%d" width="%.1f" height="%d"/>' % (L, top, (R - L) * dur / tmax, H))
    out.append('<image href="%s" x="%d" y="%d" width="%.1f" height="%d" preserveAspectRatio="none"/>' % (
        _spec_png(x, sr, rgb), L, top, (R - L) * dur / tmax, H))
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------- the card
def _card(title, sub, body, note=""):
    return '<div class="v-card"><div class="v-title">%s</div><div class="v-sub">%s</div>%s%s</div>' % (
        E(title), E(sub), body, '<div class="v-note">%s</div>' % E(note) if note else "")


def _tile(label, value, sub=""):
    return '<div class="v-tile"><div class="v-tlabel">%s</div><div class="v-tvalue">%s</div>%s</div>' % (
        E(label), E(value), '<div class="a-tsub">%s</div>' % E(sub) if sub else "")


def section(audio_wav, spoken_wav=None):
    """HTML for the page, or '' if the input audio cannot be read."""
    try:
        xi, sri = _read(audio_wav)
    except Exception:
        return ""
    xo = sro = None
    if spoken_wav:
        try:
            xo, sro = _read(spoken_wav)
        except Exception:
            xo = None
    dbi, wi = _frames_db(xi, sri)
    si = _stats(dbi)
    tmax = max(len(xi) / sri, len(xo) / sro if xo is not None else 0.0, 0.5)
    tiles = [_tile("Input loudness", "%.0f dB" % si["avg"], "loudest %.0f dB · quietest %.0f dB" % (si["peak"], si["low"]))]
    series = [("Input", "a-s1", dbi, wi)]
    waves = [("Input · your recording", waveform_panel(xi, sri, tmax, "Input", "a-s1", si, dbi, wi))]
    specs = [("Input · your recording", spectrogram_panel(xi, sri, tmax, "Input", (42, 120, 214)))]
    if xo is not None and len(xo):
        dbo, wo = _frames_db(xo, sro)
        so = _stats(dbo)
        gain = so["avg"] - si["avg"]
        ratio = 10 ** (abs(gain) / 10)
        tiles += [_tile("Output loudness", "%.0f dB" % so["avg"], "loudest %.0f dB · quietest %.0f dB" % (so["peak"], so["low"])),
                  _tile("Level change", "%+.0f dB" % gain, "about the same level" if abs(gain) < 1.5 else
                        "output %s× %s in sound energy" % ("%.0f" % ratio if ratio >= 10 else "%.1f" % ratio, "louder" if gain > 0 else "quieter")),
                  _tile("Length", "%.1f s → %.1f s" % (len(xi) / sri, len(xo) / sro), "input → spoken")]
        series.append(("Output", "a-s2", dbo, wo))
        waves.append(("Output · clear voice", waveform_panel(xo, sro, tmax, "Output", "a-s2", so, dbo, wo)))
        specs.append(("Output · clear voice", spectrogram_panel(xo, sro, tmax, "Output", (235, 104, 52))))
    else:
        tiles.append(_tile("Length", "%.1f s" % (len(xi) / sri), "input"))

    panel = lambda items: "".join('<div class="a-ptitle">%s</div>%s' % (E(t), svg) for t, svg in items)
    legend = '<div class="v-legend">%s</div>' % "".join(
        '<span><i class="v-key %s"></i>%s</span>' % ("v-s1" if c == "a-s1" else "v-s2", E(n)) for n, c, _, _ in series)
    charts = [
        _card("Waveform", "The shape of the sound: tall parts are loud, flat parts are pauses",
              panel(waves), "Each panel is scaled to its own loudest moment. Hover the dots for the level."),
        _card("Loudness over time", "Level in decibels, 20 ms steps · higher is louder",
              legend + loudness_chart(series, tmax), "Hover anywhere on the chart to read both levels at that moment."),
    ]
    spec = _card("Frequencies over time (spectrogram)", "Stronger colour = more energy · 0 to 8 kHz",
                 '<div class="a-specgrid">%s</div>' % "".join('<div>%s</div>' % panel([it]) for it in specs),
                 "A whisper has no voice pitch, only breath noise spread across the frequencies. A normal voice shows "
                 "thin horizontal stripes: the harmonics of its pitch. If the input has stripes, it was spoken, not whispered.")
    return ('<div class="w2s-viz w2s-audio"><div class="v-h">Audio analysis</div>'
            '<div class="v-hsub">This conversion: the recording that went in and the clear voice that came out.</div>'
            '<div class="v-tiles">%s</div><div class="v-charts">%s</div><div class="a-wide">%s</div></div>') % (
        "".join(tiles), "".join(charts), spec)


CSS = """
.w2s-viz.w2s-audio {margin-top: 24px;}
.w2s-viz .a-tsub {font-size: 12px; color: var(--v-ink2); margin-top: 4px;}
.w2s-viz .a-ptitle {font-size: 12px; font-weight: 600; color: var(--v-ink2); margin: 8px 0 2px;}
.w2s-viz .a-wave.a-s1 {fill: var(--v-s1); opacity: .85;} .w2s-viz .a-wave.a-s2 {fill: var(--v-s2); opacity: .85;}
.w2s-viz .a-key.a-s1 {fill: var(--v-s1);} .w2s-viz .a-key.a-s2 {fill: var(--v-s2);}
.w2s-viz .a-mark-line {stroke: var(--v-muted); stroke-width: 1; stroke-dasharray: 3 3;}
.w2s-viz .a-line {fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round;}
.w2s-viz .a-line.a-s1 {stroke: var(--v-s1);} .w2s-viz .a-line.a-s2 {stroke: var(--v-s2);}
.w2s-viz .a-col {outline: none;} .w2s-viz .a-cross {stroke: var(--v-ink2); stroke-width: 1; opacity: 0;}
.w2s-viz .a-col:hover .a-cross, .w2s-viz .a-col:focus .a-cross {opacity: .6;}
.w2s-viz .a-spec-bg {fill: var(--v-grid); opacity: .35;}
.w2s-viz .a-wide {margin-top: 12px;}
.w2s-viz .a-specgrid {display:grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 8px 20px;}
.w2s-viz .a-lab {paint-order: stroke; stroke: var(--v-surface); stroke-width: 4px; stroke-linejoin: round;}
"""
