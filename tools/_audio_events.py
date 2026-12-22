"""Audio-side analysis of a reference edit: what happens to the sound across each cut.

The old harness used the reference audio only for its beat grid. This measures the parts of
sound design that are actually audible and copyable:
  impact   - a broadband/low transient landing on the cut
  whoosh   - a mid/high noise burst centred on the cut
  riser    - rising mid/high energy in the beats before the cut, ending on it
  duck     - the music drops in level just before the cut (fill / pull-out)
  mute     - the music nearly disappears just before/at the cut
  gap      - a short silence around the cut

All detections report strength, lead time and confidence. Thresholds are deliberately
conservative; a missed event is cheaper than an invented one.
"""
import numpy as np

from _common import decode_audio

SR = 22050
HOP = 256
NFFT = 1024


def _stft(y):
    pad = np.pad(y, (NFFT // 2, NFFT // 2))
    win = np.hanning(NFFT).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(pad, NFFT)[::HOP]
    mag = np.abs(np.fft.rfft(frames * win, axis=1)).astype(np.float32)
    rms = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1))
    return mag, rms


def _rms(a, b, rms):
    if b <= a:
        return 0.0
    a, b = max(0, int(a)), min(len(rms), int(b))
    if b <= a:
        return 0.0
    return float(np.sqrt(np.mean(np.asarray(rms[a:b], np.float64) ** 2)))


def analyze(path, cuts, beats=None, onsets=None, fps=30.0):
    """Return per-cut audio events plus an aggregate style block."""
    try:
        y = decode_audio(path, 0, None, SR, 1).astype(np.float32)
    except SystemExit:
        return {"silent": True, "cuts": [], "style": {}}
    if len(y) == 0 or float(np.max(np.abs(y))) < 1e-6:
        return {"silent": True, "cuts": [], "style": {}}
    mag, rms = _stft(y)
    n = len(rms)
    freqs = np.fft.rfftfreq(NFFT, 1.0 / SR)
    fpf = SR / HOP                                   # STFT frames per second
    df = freqs[1] - freqs[0]

    def band(lo, hi):
        a, b = max(1, int(lo / df)), min(len(freqs) - 1, int(hi / df) + 1)
        return mag[:, a:b].sum(1)

    low, mid, high = band(20, 150), band(300, 2500), band(2500, 7000)
    hi_band = mid + high
    low_med = float(np.median(low)) + 1e-9

    beats = np.asarray(beats or [], float)
    per = float(np.median(np.diff(beats))) if len(beats) > 2 else 0.5
    per_f = max(4.0, per * fpf)

    # baseline low-band transient at the track's ordinary beats
    beat_low = []
    for b in beats:
        i = int(round(b * fpf))
        if 0 <= i < n:
            beat_low.append(float(np.max(low[max(0, i - 2):min(n, i + 3)])))
    beat_low_med = float(np.median(beat_low)) + 1e-9 if beat_low else low_med
    # smoothed RMS makes duck detection insensitive to the phase of a kick
    ks = max(3, int(0.09 * fpf))
    rms_s = np.convolve(rms, np.ones(ks) / ks, "same")

    rows = []
    for t in cuts:
        f = int(round(float(t) * fpf))
        if f < 2 or f >= n - 2:
            continue
        events, conf = [], 0.0

        # impact: a low transient that is both stronger than the ordinary beat and sustains
        # longer than a kick (a kick has decayed by ~0.3 s; an impact boom has not). The search
        # window is +-90 ms so a cut time that is one frame off still finds the transient.
        iw = max(2, int(0.09 * fpf))
        lo_i, hi_i = max(0, f - iw), min(n, f + iw + 1)
        fp = lo_i + int(np.argmax(low[lo_i:hi_i])) if hi_i > lo_i else f
        lpk = float(low[fp])
        impact_ratio = lpk / beat_low_med
        low_sustain = _rms(fp + 0.12 * fpf, fp + 0.45 * fpf, low) / \
                      (_rms(fp - 0.45 * fpf, fp - 0.12 * fpf, low) + 1e-9)
        impact_conf = min(1.0, max(0.0, (impact_ratio - 1.15) / 1.5)) * \
                      min(1.0, max(0.0, (low_sustain - 1.15) / 2.0))
        if impact_ratio >= 1.25 and low_sustain >= 1.30 and impact_conf > 0.12:
            events.append("impact")
            conf = max(conf, impact_conf)

        # whoosh: a *sustained* mid/high noise burst over the cut (>= 150 ms). A kick click is
        # 1-3 frames and must not qualify.
        pre_w = float(np.mean(hi_band[max(0, f - int(1.2 * per_f)):max(1, f - int(0.6 * per_f))] + 1e-6))
        wlo, whi = max(0, f - int(0.35 * per_f)), min(n, f + int(0.25 * per_f) + 2)
        peak = float(np.max(hi_band[wlo:whi])) if whi > wlo else 0.0
        whoosh_ratio = peak / pre_w if pre_w > 0 else 0.0
        width_s = float((hi_band[wlo:whi] > 1.6 * pre_w).sum() / fpf) if whi > wlo else 0.0
        whoosh_conf = min(1.0, max(0.0, (whoosh_ratio - 1.8) / 2.5)) * min(1.0, width_s / 0.25)
        if whoosh_ratio >= 2.0 and width_s >= 0.15 and whoosh_conf > 0.2:
            events.append("whoosh")
            conf = max(conf, whoosh_conf)

        # riser: rising mid/high energy through the run-up, measured *before* the last 0.6 beat
        # so a short whoosh cannot masquerade as a riser.
        a_ = max(0, f - int(2.2 * per_f))
        b_ = max(a_ + 6, f - int(0.6 * per_f))
        seg = np.log1p(hi_band[a_:b_])
        riser_conf, lead = 0.0, None
        if len(seg) >= max(8, int(0.3 * fpf)):
            x = np.arange(len(seg), dtype=float) / fpf
            slope = float(np.polyfit(x, seg, 1)[0])
            first = float(np.mean(seg[:max(2, len(seg) // 5)]))
            last = float(np.mean(seg[-max(2, len(seg) // 5):]))
            rise = float(np.exp(last - first))
            riser_conf = min(1.0, max(0.0, slope / 1.2)) * min(1.0, max(0.0, (rise - 1.4) / 1.6))
            if riser_conf > 0.3:
                events.append("riser")
                conf = max(conf, riser_conf)
                lead = round((f - a_) / per_f, 2)

        # duck / mute / gap are only meaningful when there *is* a continuous bed to interrupt.
        # A kick-only track has near-zero RMS between hits, which looks like a duck at every
        # cut; the coefficient of variation of the reference window exposes that. When the bed
        # is not continuous we report nothing rather than invent an event.
        refw = np.asarray(rms[max(0, f - int(2.2 * per_f)):max(1, f - int(1.2 * per_f))], float)
        ref = float(np.median(refw)) if len(refw) else 0.0
        bed_cv = float(refw.std() / (refw.mean() + 1e-9)) if len(refw) > 2 else 9.9
        pre = float(np.median(rms_s[max(0, f - int(0.55 * per_f)):max(1, f - int(0.1 * per_f))]))
        measurable = ref > 0.01 and bed_cv <= 0.9
        duck_db = 20.0 * np.log10(max(pre, 1e-9) / max(ref, 1e-9)) if measurable else 0.0
        duck = False
        if measurable and duck_db <= -3.0:
            duck = True
            events.append("mute" if (duck_db <= -15.0 or pre < 0.06 * ref) else "duck")
            conf = max(conf, min(1.0, abs(duck_db) / 18.0))

        # short silence / hard audio cut inside otherwise audible, continuous music
        g0, g1 = max(0, f - int(0.4 * per_f)), min(n, f + int(0.4 * per_f))
        gap = False
        if g0 < g1 and measurable:
            gap = bool((rms[g0:g1] < 0.15 * ref).sum() >= max(2, int(0.06 * fpf)))
        if gap and "mute" not in events and "gap" not in events:
            events.append("gap")

        # alignment
        off_ms = None
        on_beat = None
        if len(beats):
            j = int(np.argmin(np.abs(beats - t)))
            off_ms = round(float((t - beats[j]) * 1000.0), 1)
            on_beat = abs(off_ms) <= 1000.0 / fps
        on_onset = None
        if onsets:
            on_onset = bool(min(abs(float(o) - t) for o in onsets) <= 0.03)

        rows.append({"t": round(float(t), 3), "events": events, "confidence": round(conf, 2),
                     "duck_db": round(float(duck_db), 1) if duck else 0.0,
                     "measurable": bool(measurable), "bed_cv": round(bed_cv, 2),
                     "riser_lead_beats": lead, "whoosh_ratio": round(float(whoosh_ratio), 2),
                     "impact_ratio": round(float(impact_ratio), 2),
                     "offset_ms": off_ms, "on_beat": on_beat, "on_onset": on_onset})

    def pct(key):
        return round(100.0 * sum(1 for r in rows if key in r["events"]) / max(1, len(rows)), 1)

    duck_vals = [r["duck_db"] for r in rows if r["duck_db"] < -4]
    leads = [r["riser_lead_beats"] for r in rows if r["riser_lead_beats"] is not None]
    style = {
        "cuts_analysed": len(rows),
        "cuts_measurable_pct": round(100.0 * sum(1 for r in rows if r["measurable"]) / max(1, len(rows)), 1),
        "impact_pct": pct("impact"), "whoosh_pct": pct("whoosh"), "riser_pct": pct("riser"),
        "duck_pct": pct("duck") + pct("mute"), "gap_pct": pct("gap"),
        "median_duck_db": round(float(np.median(duck_vals)), 1) if duck_vals else None,
        "median_riser_lead_beats": round(float(np.median(leads)), 2) if leads else None,
        "cuts_on_beat_pct": round(100.0 * sum(1 for r in rows if r["on_beat"]) / max(1, len(rows)), 1),
        "cuts_on_onset_pct": round(100.0 * sum(1 for r in rows if r["on_onset"]) / max(1, len(rows)), 1)
                           if any(r["on_onset"] is not None for r in rows) else None,
        "note": "Sound design is measured, not copied: whoosh/riser/impact are synthesised, and a "
                "reference sample cannot be extracted cleanly from a mixed track.",
    }
    return {"silent": False, "cuts": rows, "style": style}
