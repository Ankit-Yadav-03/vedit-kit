"""Extract a measurable style spec from a reference edit.

What is measured now (not guessed):
  * transition windows: start / perceptual cut / end / duration in frames and seconds
  * transition type, direction and parameters (blur, zoom, dip depth, block ratio, ...)
  * which part of the transition sits on the beat (start / cut / end) and by how many ms
  * sound design at each cut: impact, whoosh, riser, pre-cut duck/mute, silence gap
  * pacing, shot lengths in beats, downbeat/onset alignment, signed cut offsets
  * per-section pacing and colour when the music analysis found sections

usage: reference_analyze.py <reference.mp4> [--max-seconds 90]
"""
import argparse
import shutil

import cv2
import numpy as np

import _audio_events
import _capabilities
import _refseg
import music_analyze
from _common import *  # noqa: F401,F403
from _timeline import ANCHORS, FX_TYPES, SFX_TYPES, TRANSITIONS
from contact_sheet import make_sheet
from footage_index import make_proxy

AN_W = 256


def lab_offset_rgb(a, b):
    patch = np.uint8([[[128, np.clip(128 + a, 0, 255), np.clip(128 + b, 0, 255)]]])
    bgr = cv2.cvtColor(patch, cv2.COLOR_LAB2BGR)[0, 0].astype(float) / 255
    rgb = bgr[::-1]
    off = (rgb - rgb.mean()) * 1.2
    return [round(float(x), 3) for x in np.clip(off, -0.12, 0.12)]


def _smooth(x, k):
    """Moving average that never returns more samples than it was given."""
    x = np.asarray(x, float)
    k = max(1, min(int(k), len(x)))
    if k <= 1:
        return x
    return np.convolve(x, np.ones(k) / k, "same")


def _pace(shots, fps):
    if not shots:
        return {"shots": 0, "median_s": 0.0, "mean_s": 0.0, "p10_s": 0.0, "p90_s": 0.0,
                "cuts_per_min": 0.0, "first_half_median_s": 0.0, "second_half_median_s": 0.0}
    lens = np.array([s["dur"] for s in shots], float)
    dur = float(shots[-1]["start"] + shots[-1]["dur"])
    return {"shots": len(shots), "median_s": round(float(np.median(lens)), 2),
            "mean_s": round(float(lens.mean()), 2),
            "p10_s": round(float(np.percentile(lens, 10)), 2),
            "p90_s": round(float(np.percentile(lens, 90)), 2),
            "cuts_per_min": round(max(0, len(shots) - 1) / max(dur / 60.0, 1e-3), 1),
            "first_half_median_s": round(float(np.median(lens[:max(1, len(lens) // 2)])), 2),
            "second_half_median_s": round(float(np.median(lens[len(lens) // 2:])), 2)}


def _beat_stats(times, beats, downbeats, onsets, shot_lens_s, fps):
    if beats is None or len(beats) < 4 or not times:
        return None
    beats = np.asarray(beats, float)
    per = float(np.median(np.diff(beats)))
    signed = []
    on_down = 0
    on_onset = 0
    for t in times:
        j = int(np.argmin(np.abs(beats - t)))
        signed.append(float((t - beats[j]) * 1000.0))
        if downbeats:
            db = np.asarray([beats[i] for i in downbeats if i < len(beats)], float)
            if len(db) and float(np.min(np.abs(db - t))) <= 1000.0 / fps:
                on_down += 1
        if onsets:
            if float(min(abs(float(o) - t) for o in onsets)) <= 0.030:
                on_onset += 1
    a = np.abs(np.asarray(signed, float))
    lens = np.asarray(shot_lens_s, float) / per if len(shot_lens_s) else np.array([0.0])
    half = np.round(lens * 2) / 2
    hist = {str(k): int((half == k).sum()) for k in sorted(set(half.tolist()))}
    med_signed = float(np.median(signed))
    return {
        "bpm": None,  # filled by caller
        "cuts": len(times),
        "cuts_within_40ms_pct": round(100 * float(np.mean(a <= 40)), 1),
        "within_1_frame_pct": round(100 * float(np.mean(a <= 1000.0 / fps)), 1),
        "within_20ms_pct": round(100 * float(np.mean(a <= 20)), 1),
        "median_cut_offset_ms": round(float(np.median(a)), 1),
        "median_signed_ms": round(med_signed, 1),
        "p95_abs_ms": round(float(np.percentile(a, 95)), 1),
        "iqr_ms": round(float(np.percentile(signed, 75) - np.percentile(signed, 25)), 1),
        "systematic_offset_ms": round(med_signed, 1),
        "suggested_cut_shift_ms": round(-med_signed, 1) if abs(med_signed) >= 8 else 0.0,
        "on_downbeat_pct": round(100.0 * on_down / len(times), 1),
        "on_onset_pct": round(100.0 * on_onset / len(times), 1) if onsets else None,
        "shot_length_in_beats_median": round(float(np.median(lens)), 2),
        "shot_length_in_beats_histogram_half_beat_bins": hist,
    }


def _colour(feats):
    samples = feats.get("samples") or []
    if not samples:
        return {"luma_p1_p50_p99": [0, 0, 0], "saturation_mean": 0, "palette": [],
                "suggested_grade": {}}
    L = np.concatenate([cv2.cvtColor(s, cv2.COLOR_BGR2GRAY).ravel() for s in samples]).astype(float)
    labs = [cv2.cvtColor(cv2.resize(s, (96, int(96 * s.shape[0] / s.shape[1]))), cv2.COLOR_BGR2LAB).reshape(-1, 3)
            for s in samples]
    lab = np.concatenate(labs).astype(float)
    hsvs = np.concatenate([cv2.cvtColor(cv2.resize(s, (96, 96)), cv2.COLOR_BGR2HSV).reshape(-1, 3) for s in samples])
    lq = np.percentile(lab[:, 0], [25, 75])
    sh_m, hi_m = lab[lab[:, 0] <= lq[0]], lab[lab[:, 0] >= lq[1]]
    mid = lab.mean(0)
    p1, p5, p95, p99 = np.percentile(L, [1, 5, 95, 99])
    c0 = np.mean([s[s.shape[0] // 4:3 * s.shape[0] // 4, s.shape[1] // 4:3 * s.shape[1] // 4].mean() for s in samples])
    cr = np.mean([np.mean([s[:s.shape[0] // 6, :s.shape[1] // 6].mean(), s[-s.shape[0] // 6:, -s.shape[1] // 6:].mean()])
                  for s in samples])
    pts = np.float32(lab[np.random.default_rng(0).choice(len(lab), min(20000, len(lab)), replace=False)])
    _, lbl, cen = cv2.kmeans(pts, 5, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
                             2, cv2.KMEANS_PP_CENTERS)
    share = np.bincount(lbl.ravel(), minlength=5) / len(lbl)
    palette = []
    for k in np.argsort(-share):
        bgr = cv2.cvtColor(np.uint8([[cen[k]]]), cv2.COLOR_LAB2BGR)[0, 0]
        palette.append({"hex": "#%02x%02x%02x" % (bgr[2], bgr[1], bgr[0]), "share": round(float(share[k]), 2)})
    sat = float(hsvs[:, 1].mean() / 255)
    suggested = {"saturation": round(float(np.clip(sat / 0.35, 0.8, 1.5)), 2),
                 "contrast": round(float(np.clip((p95 - p5) / 150, 0.85, 1.4)), 2),
                 "fade": round(float(np.clip(p1 / 255, 0, 0.12)), 3),
                 "shadows_tint": lab_offset_rgb(sh_m[:, 1].mean() - mid[1], sh_m[:, 2].mean() - mid[2]),
                 "highlights_tint": lab_offset_rgb(hi_m[:, 1].mean() - mid[1], hi_m[:, 2].mean() - mid[2]),
                 "vignette": round(float(np.clip(1 - cr / max(c0, 1), 0, 0.6) * 1.2), 2),
                 "bloom": 0.15 if float((L > 240).mean()) > 0.02 else 0.0}
    return {"luma_p1_p50_p99": [round(float(x), 1) for x in np.percentile(L, [1, 50, 99])],
            "saturation_mean": round(sat, 3), "palette": palette, "suggested_grade": suggested}


def _observed(tr):
    """The measured signature a registry entry is matched against."""
    return {"kind": tr["kind"], "direction": tr["direction"],
            "dur_ms": round(tr["dur_s"] * 1000.0, 1), "features": tr["features"],
            "confidence": tr["confidence"]}


def _sections_style(shots, samples, fps, music):
    secs = (music or {}).get("sections") or []
    out = []
    for i, s in enumerate(secs):
        t0 = float(s["start"])
        t1 = float(secs[i + 1]["start"]) if i + 1 < len(secs) else (shots[-1]["start"] + shots[-1]["dur"] if shots else t0)
        sl = [x for x in shots if t0 <= x["start"] < t1]
        row = {"start": round(t0, 2), "end": round(t1, 2), "level": s.get("level"),
               "median_shot_s": round(float(np.median([x["dur"] for x in sl])), 2) if sl else None,
               "cuts_per_min": round(max(0, len(sl) - 1) / max((t1 - t0) / 60.0, 1e-3), 1) if sl else None}
        idxs = [j for j in range(len(samples)) if t0 <= (6 * j) / fps < t1]
        if idxs:
            hsv = [cv2.cvtColor(cv2.resize(samples[j], (48, 48)), cv2.COLOR_BGR2HSV) for j in idxs]
            gray = [float(cv2.cvtColor(samples[j], cv2.COLOR_BGR2GRAY).mean()) for j in idxs]
            row["saturation"] = round(float(np.mean([h[..., 1].mean() for h in hsv]) / 255), 3)
            row["luma"] = round(float(np.mean(gray)), 1)
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--max-seconds", type=float, default=90)
    add_project_arg(ap)
    a = ap.parse_args()
    P = get_project(a.project)
    src = Path(a.video)
    if not src.exists():
        src = P.p(a.video)
    if not src.exists():
        die(f"reference not found: {a.video}")
    dst = P.p("sources", "reference" + src.suffix.lower())
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    info = probe(str(dst))
    fps = info["fps"]
    proxy = P.p("proxies", "reference.proxy.mp4")
    make_proxy(str(dst), str(proxy), info)

    feats = _refseg.scan(str(proxy), a.max_seconds)
    n = len(feats["luma"])
    d = _refseg.change_series(feats)
    windows = _refseg.detect_windows(d, fps, feats)

    music = None
    if info["has_audio"]:
        try:
            music = music_analyze.analyze(str(dst))
        except SystemExit:
            music = None
    beats = list(music["beats"]) if music else []
    downbeats = list(music.get("downbeat_idx", [])) if music else []
    onsets = list(music.get("strong_onsets", [])) if music else []

    transitions = []
    for w in windows:
        a0, b0 = w["a"], w["b"]
        k = _refseg.refine_cut(d, a0, b0)
        sp = _refseg.spatial_features(str(proxy), a0, b0, k, fps)
        tr = _refseg.classify(feats, a0, b0, k, fps, sp)
        k = int(tr["cut_frame"])
        anchor = _refseg.recommend_anchor(a0, b0, k, fps, beats, tr["type"])
        # The anchor point is the moment the edit "lands": the midpoint for a centred effect,
        # the last frame for an end-anchored one. Beat sync and audio must be measured there,
        # otherwise an end-anchored whip is judged against a frame in the middle of its blur.
        anchor_name = (anchor or {}).get("anchor", "cut")
        anchor_frame = k if anchor_name == "cut" else (b0 if anchor_name == "end" else a0)
        beat_off = None
        if beats:
            bt = np.asarray(beats, float)
            beat_off = round(float((anchor_frame / fps - bt[int(np.argmin(np.abs(bt - anchor_frame / fps)))]) * 1000.0), 1)
        tr.update({"i": len(transitions), "t": round(k / fps, 3),
                   "start": round(a0 / fps, 3), "end": round(b0 / fps, 3),
                   "dur_s": round((b0 - a0) / fps, 3),
                   "anchor_frame": int(anchor_frame), "anchor_time": round(anchor_frame / fps, 3),
                   "beat_offset_ms": beat_off,
                   "on_beat": (abs(beat_off) <= 1000.0 / fps) if beat_off is not None else None,
                   "anchor_evidence": anchor})
        transitions.append(tr)

    audio = None
    if music:
        audio = _audio_events.analyze(str(dst), [tr["anchor_time"] for tr in transitions], beats, onsets, fps)
        by_t = {round(x["t"], 3): x for x in audio.get("cuts", [])}
        for tr in transitions:
            tr["audio"] = by_t.get(round(tr["anchor_time"], 3))
    audio_style = (audio or {}).get("style")

    # Registry resolution: match each measured transition against effects the harness has been
    # taught. This is what turns "we measured something we cannot name" into a pasteable fragment.
    reg = _capabilities.load(P.root)
    reg_errors = _capabilities.validate(reg, TRANSITIONS, FX_TYPES, SFX_TYPES, ANCHORS)
    matched = 0
    for tr in transitions:
        hit = _capabilities.match(reg, _observed(tr), TRANSITIONS)
        if not hit:
            tr["effect"] = None
            continue
        entry = reg["effects"][hit["id"]]
        frag = _capabilities.to_timeline(hit["id"], entry, dict(
            start=tr["start_frame"], cut=tr["cut_frame"], end=tr["end_frame"],
            anchor="cut", fps=fps, direction=tr["direction"], total=n))
        # the measured length beats the registry default: this fragment is for *this* transition
        frag["transitions"][0]["dur"] = {"t": tr["dur_s"]}
        tr["effect"] = {"id": hit["id"], "specificity": hit["specificity"],
                        "priority": hit["priority"], "checks": hit["checks"],
                        "runner_up": hit["runner_up"], "timeline": frag}
        measured = (tr.get("anchor_evidence") or {}).get("anchor")
        if measured and measured != frag["transitions"][0].get("anchor"):
            # the effect is defined on a different side of the cut than this one measured: the
            # fragment is still the effect, but say so instead of hiding the disagreement
            tr["effect"]["anchor_conflict"] = measured
        matched += 1

    boundary_frames = sorted({tr["cut_frame"] for tr in transitions if tr["shot_change"] and 0 < tr["cut_frame"] < n})
    bounds = [0] + boundary_frames + [n]
    in_win = np.zeros(n, bool)
    for tr in transitions:
        in_win[max(0, tr["start_frame"]):min(n, tr["end_frame"])] = True

    shots = []
    for i, (s, z) in enumerate(zip(bounds, bounds[1:])):
        dur = (z - s) / fps
        if dur <= 0:
            continue
        idx = np.array([f for f in range(s, z) if not in_win[f]], dtype=int)
        if len(idx) < 3:
            idx = np.arange(s, z)
        # a shot between two transitions can be 3-4 frames long; np.convolve('same') then
        # returns more samples than it was given, so clamp the kernel to the signal length
        tx = _smooth(feats["tx"][idx], 5)
        ty = _smooth(feats["ty"][idx], 5)
        jit = float(np.hypot(feats["tx"][idx] - tx, feats["ty"][idx] - ty).mean()) if len(idx) > 3 else 0.0
        zr = float(feats["logs"][idx].sum() / max(dur, 1e-3))
        pan = float(np.hypot(feats["tx"][idx].mean(), feats["ty"][idx].mean()) * fps / AN_W)
        cam = "push_in" if zr > .08 else "pull_out" if zr < -.08 else "pan" if pan > .15 else "shaky" if jit > 1.2 else "static"
        motion = feats["diff"][idx][1:] if len(idx) > 2 else feats["diff"][idx]
        mp = []
        if len(motion) > 8:
            sm = _smooth(motion, 5)
            for j in np.argsort(-sm)[:30]:
                t = (int(idx[j]) + 1) / fps
                if all(abs(t - x) > 0.5 for x in mp):
                    mp.append(round(float(t), 2))
                if len(mp) >= 3:
                    break
        shots.append({"i": i, "start": round(s / fps, 3), "dur": round(dur, 3), "camera": cam,
                      "zoom_rate_per_s": round(zr, 3), "pan_widths_per_s": round(pan, 3),
                      "motion_px": round(float(feats["mag"][idx].mean()), 2),
                      "motion_peaks": mp})

    ramps = []
    for sh in shots:
        s, z = int(sh["start"] * fps), int((sh["start"] + sh["dur"]) * fps)
        idx = np.array([f for f in range(s, z) if not in_win[f]], dtype=int)
        if len(idx) < 12:
            continue
        m = np.convolve(feats["mag"][idx], np.ones(5) / 5, "same")[2:-2]
        if len(m) < 6:
            continue
        lo_i, hi_i = int(np.argmin(m)), int(np.argmax(m))
        if m.max() / (m.min() + 0.4) >= 3.0:
            ramps.append({"shot": sh["i"], "slow_at": round(int(idx[lo_i + 2]) / fps, 2),
                          "fast_at": round(int(idx[hi_i + 2]) / fps, 2),
                          "ratio": round(float(m.max() / (m.min() + 0.4)), 1),
                          "shape": "slow_then_fast" if lo_i < hi_i else "fast_then_slow"})

    times = [tr["anchor_time"] for tr in transitions]
    shot_lens = [sh["dur"] for sh in shots]
    sync = _beat_stats(times, beats, downbeats, onsets, shot_lens, fps)
    if sync is not None and music:
        sync["bpm"] = music["bpm"]
        sync["beat_confidence"] = music.get("beat_confidence")
        sync["downbeat_confidence"] = music.get("downbeat_confidence")

    colour = _colour(feats)
    kinds = {}
    for tr in transitions:
        kinds[tr["kind"]] = kinds.get(tr["kind"], 0) + 1
    camc = {}
    for s in shots:
        camc[s["camera"]] = camc.get(s["camera"], 0) + 1

    unmapped = [{"t": tr["t"], "kind": tr["kind"], "type": tr["type"], "confidence": tr["confidence"],
                 "dur_frames": tr["dur_frames"], "direction": tr["direction"], "params": tr["params"],
                 "features": tr["features"],
                 "signature": f"{tr['kind']}:{tr['direction'] or '-'}:{tr['dur_frames']}",
                 "candidates": _capabilities.near_misses(reg, _observed(tr))}
                for tr in transitions if tr["type"] is None or tr["confidence"] < 0.40]

    capabilities = {"registry": _capabilities.REGISTRY_NAME, "effects": len(_capabilities.effect_ids(reg)),
                    "matched": matched, "unmatched": len(transitions) - matched,
                    "errors": reg_errors,
                    "hint": "an entry that matches gives a paste-ready `effect.timeline`; add effects to "
                            "capabilities.json and run tools/capabilities.py --check --doc --write"}

    spec = {
        "source": P.rel(dst), "duration": round(n / fps, 2), "fps": fps,
        "resolution": f"{info['width']}x{info['height']}",
        "pacing": _pace(shots, fps),
        "beat_sync": sync,
        "transitions": {"counts": kinds, "list": transitions[:80],
                        "longest_s": round(max([tr["dur_s"] for tr in transitions] or [0]), 3)},
        "unmapped": unmapped,
        "capabilities": capabilities,
        "audio_style": audio_style,
        "camera": {"shot_counts": camc,
                   "mean_abs_zoom_rate_per_s": round(float(np.mean([abs(s['zoom_rate_per_s']) for s in shots])), 3)
                   if shots else 0.0},
        "speed_ramp_candidates": ramps[:25],
        "colour": colour,
        "sections": _sections_style(shots, feats.get("samples") or [], fps, music),
        "shots": shots[:120],
    }
    save_json(P.p("analysis", "reference.json"), spec)
    sd = P.p("analysis", "contact_sheets")
    make_sheet(proxy, list(np.linspace(0, n / fps - .1, 24)), sd / "reference_overview.jpg", 6, 200)
    ts, lb = [], []
    for tr in transitions[:10]:
        cand = [((tr["start_frame"] - 1) / fps, "pre"), (tr["start_frame"] / fps, "start"),
                (tr["cut_frame"] / fps, "cut"), ((tr["end_frame"] - 1) / fps, "end"),
                ((tr["end_frame"] + 1) / fps, "post")]
        seen = []
        for t, nm in cand:
            if not any(abs(t - x) < 0.5 / fps for x in seen):
                seen.append(t)
                ts.append(t)
                lb.append(f"{tr['type'] or tr['kind']} {nm}")
    if ts:
        make_sheet(proxy, ts, sd / "reference_cuts.jpg", 5, 170, lb)
    with P.locked():
        st = P.state()
        P.event(st, "reference_analyzed", transitions=len(transitions), unmapped=len(unmapped))
        P.save_state(st)
    emit({"ok": True, "file": "analysis/reference.json",
          "sheets": ["analysis/contact_sheets/reference_overview.jpg", "analysis/contact_sheets/reference_cuts.jpg"],
          "summary": {k: spec[k] for k in ("duration", "pacing", "beat_sync", "camera")},
          "transition_counts": kinds, "unmapped": unmapped,
          "capabilities": {k: capabilities[k] for k in ("effects", "matched", "unmatched", "errors")},
          "audio_style": audio_style, "speed_ramp_candidates": len(ramps),
          "suggested_grade": colour["suggested_grade"], "palette": colour["palette"],
          "caveats": [
              "Transition types/directions are measured from frame statistics and flow; confidence <0.5 means treat the label as a hint and check reference_cuts.jpg.",
              "Durations are measured in frames and are the real length of the effect, not a guess.",
              "Audio events (impact/whoosh/riser/duck) are detected in the mixed track; a reference sample cannot be extracted cleanly.",
              "Text, fonts, exact LUTs and easing curves are NOT recoverable: view reference_overview.jpg for typography."]
                 + ([f"Capability registry has {len(reg_errors)} error(s): fix capabilities.json "
                     "(python tools/capabilities.py --check); effect suggestions are unreliable until then."]
                    if reg_errors else [])})


if __name__ == "__main__":
    main()
