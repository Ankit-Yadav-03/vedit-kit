"""Beat grid, downbeats, energy curve, sections and drop candidates (numpy only).
usage: music_analyze.py <audio-file> [--mark name=seconds ...]   |   music_analyze.py --mark drop=34.2
       music_analyze.py --from-reference [reference-video]   (use the reference's own audio track as the music)
"""
import argparse, os, shutil, sys
import numpy as np
from _common import *

SR, HOP, NFFT = 22050, 256, 1024


def onset_envelope(y):
    pad = np.pad(y, (NFFT // 2, NFFT // 2))
    win = np.hanning(NFFT).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(pad, NFFT)[::HOP]
    mag = np.abs(np.fft.rfft(frames * win, axis=1)).astype(np.float32)
    S = np.log1p(100 * mag)
    flux = np.maximum(0, S[1:] - S[:-1])
    env = np.concatenate([[0], flux.sum(1)])
    low = np.concatenate([[0], flux[:, : int(150 / (SR / NFFT))].sum(1)])
    def norm(x):
        k = int(1.0 * SR / HOP)
        local = np.convolve(x, np.ones(k) / k, mode="same")
        x = np.maximum(0, x - local)
        return x / (x.std() + 1e-9)
    return norm(env), norm(low), mag


def pick_onsets(env, min_gap_s=0.06, min_peak=None):
    """Times of onset peaks, at least `min_gap_s` apart.

    The old version reported the 200 highest envelope frames, which on a 10 s track is a 2.3 s
    smear of points ~11 ms apart; any cut then "coincided" with an onset and on_onset_pct was
    always ~100 %. This picks local maxima with a real separation instead.
    """
    e = np.asarray(env, float)
    if len(e) < 3:
        return []
    thresh = float(e.max()) * 0.30 if min_peak is None else float(min_peak)
    thresh = max(thresh, 1.5)          # env is z-scored, so 1.5 sigma is a weak peak
    fps_env = SR / HOP
    gap = max(1, int(round(min_gap_s * fps_env)))
    cand = [i for i in range(1, len(e) - 1)
            if e[i] >= thresh and e[i] >= e[i - 1] and e[i] > e[i + 1]]
    cand.sort(key=lambda i: -e[i])
    chosen = []
    for i in cand:
        if all(abs(i - j) >= gap for j in chosen):
            chosen.append(i)
        if len(chosen) >= 400:
            break
    return sorted(round(float(i / fps_env), 3) for i in chosen)


def estimate_period(env):
    n = len(env)
    f = np.fft.rfft(env, 2 * n)
    ac = np.fft.irfft(np.abs(f) ** 2)[:n]
    lags = np.arange(1, n)
    bpm = 60.0 * SR / HOP / lags
    ok = (bpm >= 70) & (bpm <= 180)
    prior = np.exp(-0.5 * (np.log2(bpm / 120.0) / 0.9) ** 2)
    score = np.where(ok, ac[1:] * prior, -np.inf)
    i = int(np.argmax(score)) + 1
    if 1 < i < n - 1:  # parabolic refine
        a, b, c = ac[i - 1], ac[i], ac[i + 1]
        den = a - 2 * b + c
        i = i + (0.5 * (a - c) / den if den else 0)
    return i  # period in frames


def track_beats(env, P, tight=100.0):
    n = len(env)
    lo, hi = int(round(P / 2)), int(round(2 * P))
    offs = np.arange(lo, hi + 1)
    pen = -tight * np.log(offs / P) ** 2
    score, back = env.copy(), np.full(n, -1)
    for t in range(n):
        idx = t - offs
        m = idx >= 0
        if m.any():
            cand = score[idx[m]] + pen[m]
            j = int(np.argmax(cand))
            if cand[j] > 0:
                score[t] = env[t] + cand[j]
                back[t] = idx[m][j]
    t = int(np.argmax(score[max(0, n - int(P)):]) + max(0, n - int(P)))
    beats = [t]
    while back[t] >= 0:
        t = back[t]
        beats.append(t)
    return np.array(beats[::-1])


def refine_to_peaks(beats, env, P):
    out = []
    r = max(1, int(P * 0.12))
    for b in beats:
        a, z = max(0, b - r), min(len(env), b + r + 1)
        out.append(a + int(np.argmax(env[a:z])))
    return np.array(out)


def silent_result(dur):
    """Deterministic empty analysis for all-zero or empty audio (no beat grid)."""
    return {
        "duration": round(dur, 3), "bpm": 0.0, "beat_confidence": 0.0,
        "downbeat_confidence": 0.0, "time_signature": "n/a (no signal)",
        "beats": [], "downbeat_idx": [], "energy_hz": 2,
        "energy": [0.0] * max(1, int(dur * 2)),
        "sections": [], "drop_candidates": [], "strong_onsets": [],
        "env": np.zeros(1, np.float32), "bars": [], "silent": True,
    }


def analyze(path):
    y = decode_audio(path, 0, None, SR, 1).astype(np.float32)
    dur = len(y) / SR
    if len(y) == 0 or float(np.max(np.abs(y))) < 1e-6:
        return silent_result(dur)
    env, low, mag = onset_envelope(y)
    lowE = mag[:, : int(150 / (SR / NFFT))].sum(1)
    P = estimate_period(env)
    bi = track_beats(env, P)
    # resolve on-beat vs off-beat phase: move the grid half a beat if the kick (low band) clearly sits there
    n_ = len(env)
    half = int(round(P / 2))
    l0 = float(low[np.clip(bi, 0, n_ - 1)].mean())
    l1 = float(low[np.clip(bi + half, 0, n_ - 1)].mean())
    if l1 > 1.5 * l0 and l1 > 1.0:
        bi = np.clip(bi + half, 0, n_ - 1)
    bi = refine_to_peaks(bi, env + 2.0 * low, P)
    bi = np.unique(bi)
    beats = bi * HOP / SR
    bpm = 60.0 / float(np.polyfit(np.arange(len(beats)), beats, 1)[0]) if len(beats) > 3 else 0.0
    # downbeats: assume 4/4, choose phase with strongest low-band energy
    sc = [float(low[bi[p::4]].mean()) if len(bi[p::4]) else 0 for p in range(4)]
    phase = int(np.argmax(sc))
    down_conf = (max(sc) / (np.mean([s for i, s in enumerate(sc) if i != phase]) + 1e-9)) if len(sc) == 4 else 0
    downbeat_idx = list(range(phase, len(beats), 4))
    beat_conf = float(env[bi].mean() / (env.mean() + 1e-9))
    # energy @2Hz
    hop2 = SR // 2
    n2 = len(y) // hop2
    rms = np.array([np.sqrt(np.mean(y[i * hop2:(i + 1) * hop2] ** 2)) for i in range(n2)]) if n2 else np.zeros(1)
    energy = (rms / (rms.max() + 1e-9))
    # bar features (4 beats)
    bars = []
    for j in range(len(downbeat_idx)):
        a = beats[downbeat_idx[j]]
        z = beats[downbeat_idx[j + 1]] if j + 1 < len(downbeat_idx) else min(dur, a + 4 * 60 / max(bpm, 1))
        ia, iz = int(a * SR), int(z * SR)
        seg = y[ia:iz]
        e = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
        l = float(lowE[int(a * SR / HOP):int(z * SR / HOP) + 1].mean()) if iz > ia else 0.0
        bars.append((a, e, l))
    be = np.array([b[1] for b in bars]) if bars else np.zeros(1)
    bl = np.array([b[2] for b in bars]) if bars else np.zeros(1)
    be_n = be / (be.max() + 1e-9)
    bl_n = bl / (bl.max() + 1e-9)
    feat = 0.6 * be_n + 0.4 * bl_n
    cands = []
    W = 4 if len(feat) >= 24 else 2
    for j in range(W, len(feat) - 1):
        after = feat[j:j + W].mean()
        before = feat[max(0, j - W):j].mean()
        rise = after - before
        lowjump = bl_n[j:j + W].mean() / (bl_n[max(0, j - W):j].mean() + 1e-3)
        cands.append((j, rise, lowjump))
    sections = [0]
    for j, rise, _ in sorted(cands, key=lambda c: -abs(c[1])):
        if abs(rise) >= 0.18 and all(abs(j - s) >= 4 for s in sections):
            sections.append(j)
    sections = sorted(sections)
    secs = []
    for a, b in zip(sections, sections[1:] + [len(bars)]):
        e = float(feat[a:b].mean()) if b > a else 0.0
        secs.append({"start": round(bars[a][0], 3), "bar": a, "bars": b - a, "energy": round(e, 3)})
    if secs:
        es = sorted(s["energy"] for s in secs)
        for s in secs:
            r = es.index(s["energy"]) / max(1, len(es) - 1)
            s["level"] = "low" if r < .34 else ("mid" if r < .67 else "high")
    drops = []
    for j, rise, lowjump in cands:
        if rise >= 0.12 and lowjump >= 1.25:
            drops.append({"t": round(bars[j][0], 3), "beat": int(downbeat_idx[j]), "strength": round(rise * min(lowjump, 3), 3)})
    drops = sorted(drops, key=lambda d: -d["strength"])[:5]
    onset_peaks = pick_onsets(env)
    return {
        "duration": round(dur, 3), "bpm": round(bpm, 2), "beat_confidence": round(beat_conf, 2),
        "downbeat_confidence": round(float(down_conf), 2), "time_signature": "4/4 (assumed)",
        "beats": [round(float(b), 4) for b in beats], "downbeat_idx": downbeat_idx,
        "energy_hz": 2, "energy": [round(float(e), 3) for e in energy],
        "sections": secs, "drop_candidates": drops, "strong_onsets": sorted(onset_peaks),
        "env": env, "bars": bars,
    }


def overview_png(m, out):
    import cv2
    Wd, Ht = 1600, 260
    img = np.full((Ht, Wd, 3), 24, np.uint8)
    dur = max(float(m["duration"]), 1e-3)
    x = lambda t: int(t / dur * (Wd - 1))
    en = np.array(m["energy"])
    pts = np.array([[x(i * .5 + .25), int(Ht - 30 - e * (Ht - 80))] for i, e in enumerate(en)], np.int32)
    if len(pts) > 1:
        cv2.polylines(img, [pts], False, (80, 200, 255), 2)
    dset = set(m["downbeat_idx"])
    for i, b in enumerate(m["beats"]):
        cv2.line(img, (x(b), Ht - 30), (x(b), Ht - (50 if i in dset else 38)), (200, 200, 200) if i in dset else (110, 110, 110), 1)
    for s in m["sections"]:
        cv2.line(img, (x(s["start"]), 20), (x(s["start"]), Ht - 30), (90, 220, 90), 1)
        cv2.putText(img, s.get("level", ""), (x(s["start"]) + 3, 34), cv2.FONT_HERSHEY_SIMPLEX, .45, (90, 220, 90), 1)
    for d in m["drop_candidates"]:
        cv2.line(img, (x(d["t"]), 20), (x(d["t"]), Ht - 30), (60, 60, 255), 2)
        cv2.putText(img, f"drop? {d['t']:.1f}s", (x(d["t"]) + 3, 56), cv2.FONT_HERSHEY_SIMPLEX, .5, (60, 60, 255), 1)
    for t in range(0, int(dur) + 1, 5):
        cv2.putText(img, f"{t}s", (x(t), Ht - 8), cv2.FONT_HERSHEY_SIMPLEX, .4, (170, 170, 170), 1)
    cv2.imwrite(str(out), img)


def extract_reference_audio(P, arg):
    cands = [Path(arg), P.p(arg)] if arg else sorted(P.p("sources").glob("reference.*"))
    ref = next((c for c in cands if c.exists()), None)
    if ref is None:
        die("no reference video found: pass its path or run reference_analyze.py first")
    if not probe(str(ref))["has_audio"]:
        die("the reference video has no audio track; ask the user for a music file")
    dst = P.p("sources", "reference_audio.wav")
    run([FFMPEG, "-y", "-v", "error", "-i", ref, "-vn", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", dst])
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="?")
    ap.add_argument("--from-reference", nargs="?", const="", default=None, metavar="VIDEO",
                    help="take the music from the reference video's audio track")
    ap.add_argument("--mark", action="append", default=[], help="name=seconds (music time), e.g. drop=34.2")
    add_project_arg(ap)
    a = ap.parse_args()
    P = get_project(a.project)
    mp = P.p("analysis", "music.json")
    marks_in = {}
    for kv in a.mark:
        k, v = kv.split("=")
        marks_in[k] = float(v)
    origin = "file"
    if a.from_reference is not None:
        if a.audio:
            die("pass either an audio file or --from-reference, not both")
        a.audio, origin = str(extract_reference_audio(P, a.from_reference)), "reference"
    if not a.audio:
        m = load_json(mp) or die("no analysis yet: pass an audio file")
        m["marks"].update(marks_in)
        save_json(mp, m)
        emit({"ok": True, "marks": m["marks"]})
    src = Path(a.audio)
    if not src.exists():
        src = P.p(a.audio)
    if not src.exists():
        die(f"audio not found: {a.audio}")
    P.p("sources").mkdir(exist_ok=True)
    dst = P.p("sources", src.name)
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    m = analyze(str(dst))
    old = load_json(mp) or {}
    marks = dict(old.get("marks", {})) if old.get("sha256") == sha256(dst) else {}
    marks.update(marks_in)
    env, bars = m.pop("env"), m.pop("bars")
    m.update(source=P.rel(dst), sha256=sha256(dst), marks=marks, origin=origin)
    P.p("analysis").mkdir(exist_ok=True)
    save_json(mp, m)
    overview_png(m, P.p("analysis", "music_overview.png"))
    with P.locked():
        st = P.state()
        if st["stage"] in ("init", "analysis"):
            st["stage"] = "analysis"
        P.event(st, "music_analyzed", bpm=m["bpm"])
        P.save_state(st)
    emit({"ok": True, "file": P.rel(mp), "overview_image": "analysis/music_overview.png", "bpm": m["bpm"],
          "beats": len(m["beats"]), "first_beat_s": m["beats"][0] if m["beats"] else None,
          "beat_confidence": m["beat_confidence"], "downbeat_confidence": m["downbeat_confidence"],
          "silent": bool(m.get("silent", False)),
          "duration": m["duration"], "sections": m["sections"], "drop_candidates": m["drop_candidates"],
          "marks": marks, "audio_origin": origin,
          "note": "VIEW analysis/music_overview.png. Beat tracking is heuristic: confirm the drop with the user "
                  "and pin it with --mark drop=<seconds>. Low confidence (<1.5) means treat the grid as unreliable."})


if __name__ == "__main__":
    main()