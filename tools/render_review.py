"""Measure the RENDERED file (not the plan): sync, defects, loudness; emit contact sheets for visual review.
usage: render_review.py [--version N] [--file path]
"""
import argparse, re
import cv2, numpy as np
from _common import *
from _timeline import *
from contact_sheet import make_sheet


def loudness(path):
    return measure_loudness(path)


def runs(mask, min_len):
    out, s = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and s is None:
            s = i
        if not m and s is not None:
            if i - s >= min_len:
                out.append((s, i))
            s = None
    return out


def sync_metrics(offsets, fps):
    """Common beat-offset statistics; offsets are signed milliseconds."""
    if not offsets:
        return {"median_abs_ms": None, "max_abs_ms": None, "within_1_frame_pct": None, "offsets_ms": []}
    a = np.abs(np.asarray(offsets, dtype=float))
    return {"median_abs_ms": round(float(np.median(a)), 1),
            "max_abs_ms": round(float(np.max(a)), 1),
            "within_1_frame_pct": round(100 * float(np.mean(a <= 1000 / fps)), 1),
            "offsets_ms": [round(float(x), 1) for x in offsets]}


def planned_beat_sync(plan):
    """Offsets for planned clip boundaries and transition anchor points (not render evidence)."""
    res, fps = plan["res"], plan["fps"]
    if not res.has_beats:
        return None
    best = {}
    for c in plan["clips"][1:]:
        best[float(c.f0)] = "clip_boundary"
    for tr in plan["transitions"]:
        anchor = tr.get("anchor", "cut")
        frame = float(tr["cut"] if anchor in ("cut", "end") else tr["start"])
        # a transition anchor is the more specific label for the same instant
        best[frame] = f"transition_{anchor}"
    offsets = []
    rows = []
    for frame in sorted(best):
        kind = best[frame]
        music_t = frame / fps + res.offset
        off = (music_t - res.beat_music_t(round(res.beat_index(music_t)))) * 1000
        offsets.append(off)
        rows.append({"frame": round(frame, 3), "time_s": round(frame / fps, 4), "kind": kind,
                     "off_beat_ms": round(float(off), 1)})
    out = {"boundaries": len(rows), "samples": rows,
           "note": "from the timeline, not independent render evidence; transition rows use the anchor point, not the window centre"}
    out.update(sync_metrics(offsets, fps))
    return out


def compare_to_reference(ref, plan, res, sat_s, gray_s, fps):
    """Measurable-only comparison of the rendered preview against analysis/reference.json."""
    rows = []

    def add(metric, r, p, tol, rel=False):
        if r is None or p is None:
            return
        d = p - r
        bad = abs(d) > (tol * abs(r) if rel else tol)
        rows.append({"metric": metric, "reference": round(float(r), 2), "preview": round(float(p), 2),
                     "flag": bool(bad), "note": f"differs by {d:+.2f}"})

    add("median_shot_s", ref["pacing"]["median_s"], float(np.median([(c.f1 - c.f0) / fps for c in plan["clips"]])), 0.25, rel=True)
    bs = ref.get("beat_sync")
    if res.has_beats and bs:
        bl = [res.beat_index(c.f1 / fps + res.offset) - res.beat_index(c.f0 / fps + res.offset) for c in plan["clips"]]
        offs = []
        for c in plan["clips"][1:]:
            t = c.f0 / fps + res.offset
            offs.append(abs(t - res.beat_music_t(round(res.beat_index(t)))) * 1000)
        add("median_shot_beats", bs.get("shot_length_in_beats_median"), float(np.median(bl)), 0.25, rel=True)
        if offs:
            add("cuts_within_40ms_pct", bs.get("cuts_within_40ms_pct"), 100 * float(np.mean(np.array(offs) <= 40)), 20)
    col = ref.get("colour", {})
    if sat_s:
        add("saturation_mean", col.get("saturation_mean"), float(np.mean(sat_s)), 0.2, rel=True)
    if gray_s and col.get("luma_p1_p50_p99"):
        L = np.concatenate(gray_s).astype(float)
        p1, p50, p99 = np.percentile(L, [1, 50, 99])
        r1, r50, r99 = col["luma_p1_p50_p99"]
        add("luma_p1 (black level)", r1, p1, 15)
        add("luma_p50 (exposure)", r50, p50, 20)
        add("luma_p99 (highlights)", r99, p99, 20)
    return {"rows": rows, "flagged": sum(r["flag"] for r in rows),
            "scope": "pacing, beat sync, saturation and exposure only. NOT compared: transition look, ramps, text, fonts, hue/palette, layering"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int)
    ap.add_argument("--file")
    add_project_arg(ap)
    a = ap.parse_args()
    P = get_project(a.project)
    st = P.state()
    v = a.version or st["current_version"]
    video = Path(a.file) if a.file else P.render_path(v)
    if not video.exists():
        die(f"render not found: {video}")
    canonical_preview = video.resolve() == P.render_path(v).resolve()
    try:
        file_label = P.rel(video)
    except ValueError:
        file_label = str(video)
    tl = load_json(P.timeline_path(v))
    footage = load_json(P.p("analysis", "footage.json"), {"sources": {}})
    music = load_json(P.p("analysis", "music.json"))
    plan, err, _ = build_plan(tl, footage, music, P)
    if err:
        die("timeline invalid", errors=err)
    fps, res = plan["fps"], plan["res"]
    info = probe(str(video))
    issues = []
    exp = plan["total_frames"] / fps
    if abs(info["duration"] - exp) > 0.1:
        issues.append({"sev": "high", "what": f"duration {info['duration']:.2f}s != timeline {exp:.2f}s"})
    if not info["has_audio"]:
        issues.append({"sev": "high", "what": "no audio stream"})
    hists, luma, sharp, diff, sat_s, gray_s = [], [], [], [], [], []
    prev = None
    for i, t, sm in scan_frames(video, 192):
        g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
        hists.append(hist_feature(sm))
        luma.append(float(g.mean()))
        sharp.append(float(cv2.Laplacian(g, cv2.CV_32F).var()))
        diff.append(0.0 if prev is None else float(cv2.absdiff(g, prev).mean()))
        if i % 6 == 0:
            sat_s.append(float(cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)[..., 1].mean()) / 255)
            gray_s.append(g.ravel())
        prev = g
    luma, sharp, diff = map(np.array, (luma, sharp, diff))
    n = len(luma)
    for a_, b_ in runs(luma < 8, 3):
        issues.append({"sev": "high", "what": f"black frames {a_ / fps:.2f}-{b_ / fps:.2f}s"})
    for a_, b_ in runs(diff < 0.12, 4):
        slow = any(c.f0 <= a_ < c.f1 and c.v.min() * c.k < 0.3 for c in plan["clips"])
        issues.append({"sev": "info" if slow else "medium",
                       "what": f"frozen/duplicate frames {a_ / fps:.2f}-{b_ / fps:.2f}s" + (" (inside planned deep slow-mo)" if slow else "")})
    jump = np.abs(np.diff(luma))
    for i in np.where(jump > 40)[0]:
        near_tr = any(tr["start"] - 1 <= i <= tr["start"] + tr["d"] + 1 for tr in plan["transitions"])
        if not near_tr:
            issues.append({"sev": "medium", "what": f"abrupt brightness jump at {i / fps:.2f}s (not at a planned transition)"})
    detected = detect_cuts(hist_dists(hists), min_gap=3, diff=diff)
    planned_hard = [c.f0 for c in plan["clips"][1:] if not any(tr["cut"] == c.f0 for tr in plan["transitions"])]
    unmatched = [d for d in detected if not any(abs(d - p) <= 2 for p in planned_hard) and
                 not any(tr["start"] - 2 <= d <= tr["start"] + tr["d"] + 2 for tr in plan["transitions"])]
    for d in unmatched:
        issues.append({"sev": "high", "what": f"unplanned visual cut at {d / fps:.2f}s (scene change inside a clip's source range?)"})
    missing = [p for p in planned_hard if not any(abs(d - p) <= 2 for d in detected)]
    if missing:
        issues.append({"sev": "low", "what": f"{len(missing)} planned hard cuts not detected as cuts (similar-looking shots?): {[round(m / fps, 2) for m in missing[:6]]}"})
    rendered_sync = None
    if res.has_beats:
        offs = []
        for d in detected:
            if any(abs(d - p) <= 2 for p in planned_hard):
                t = d / fps + res.offset
                offs.append((t - res.beat_music_t(round(res.beat_index(t)))) * 1000)
        rendered_sync = {"cuts_measured": len(offs), "note": "detected hard cuts in the rendered file"}
        rendered_sync.update(sync_metrics(offs, fps))
        if len(offs) < 3:
            issues.append({"sev": "info", "what": f"rendered beat-sync sample has only {len(offs)} detected hard cuts (<3); rendered sync is weak evidence"})
        if offs and rendered_sync["within_1_frame_pct"] < 80:
            issues.append({"sev": "medium", "what": f"only {rendered_sync['within_1_frame_pct']}% of measured hard cuts land within 1 frame of a beat"})
    planned_sync = planned_beat_sync(plan)
    comparison = None
    refj = load_json(P.p("analysis", "reference.json"))
    if refj:
        comparison = compare_to_reference(refj, plan, res, sat_s, gray_s, fps)
        for r in comparison["rows"]:
            if r["flag"]:
                issues.append({"sev": "low", "what": f"vs reference: {r['metric']} preview {r['preview']} vs reference {r['reference']} ({r['note']})"})
    ld = loudness(str(video))
    if ld["true_peak_db"] is not None and ld["true_peak_db"] > -0.5:
        issues.append({"sev": "medium", "what": f"true peak {ld['true_peak_db']} dBFS: clipping risk after platform transcode"})
    if ld["lufs"] is not None and ld["lufs"] < -20:
        issues.append({"sev": "low", "what": f"quiet mix ({ld['lufs']} LUFS); short-form platforms expect about -14"})
    rd = P.p("renders", f"v{v:03d}.review")
    rd.mkdir(exist_ok=True)
    sheets = {}
    sheets["overall"] = make_sheet(video, list(np.linspace(0, max(0, info["duration"] - .1), 24)), rd / "overall.jpg", 6, 200)
    trs = plan["transitions"][:8]
    if trs:
        # identical sampling to reference_cuts.jpg (pre/start/cut/end/post) so the two sheets can
        # be read tile-for-tile; sampling the window centre hid where the effect actually started
        ts, lb = [], []
        for tr in trs:
            anchor = tr.get("anchor", "cut")
            pts = [((tr["start"] - 1) / fps, "pre"), (tr["start"] / fps, "start"),
                   (tr["cut"] / fps, "cut"), ((tr["start"] + tr["d"] - 1) / fps, "end"),
                   ((tr["start"] + tr["d"] + 1) / fps, "post")]
            for t, nm in pts:
                ts.append(t)
                lb.append(f"{tr['type']} {nm}" + ("*" if nm == anchor else ""))
        sheets["transitions"] = make_sheet(video, ts, rd / "transitions.jpg", 5, 200, lb)
    transition_timing = []
    if res.has_beats:
        for tr in plan["transitions"]:
            anchor = tr.get("anchor", "cut")
            rep = tr["cut"] if anchor in ("cut", "end") else tr["start"]
            mt = rep / fps + res.offset
            off = (mt - res.beat_music_t(round(res.beat_index(mt)))) * 1000
            row = {"after": tr["after"], "type": tr["type"], "anchor": anchor, "frames": tr["d"],
                   "capability": tr.get("capability"),
                   "lead_ms": round(1000.0 * (tr["cut"] - tr["start"]) / fps, 1),
                   "tail_ms": round(1000.0 * (tr["start"] + tr["d"] - tr["cut"]) / fps, 1),
                   "anchor_off_beat_ms": round(float(off), 1)}
            inside = []
            for f in range(tr["start"], tr["start"] + tr["d"]):
                bi = round(res.beat_index(f / fps + res.offset))
                if abs(res.beat_music_t(bi) - res.offset - f / fps) <= 0.5 / fps and abs(f - rep) > 0.5:
                    inside.append({"t": round(f / fps, 3), "progress": round((f - tr["start"]) / tr["d"], 2)})
            if inside:
                row["beats_inside"] = inside
            if abs(off) > 1000.0 / fps:
                issues.append({"sev": "low", "what": f"transition after {tr['after']} ({tr['type']}, anchor={anchor}) "
                                                     f"lands {off:+.0f} ms off the beat"})
            transition_timing.append(row)
    else:
        transition_timing = [{"after": tr["after"], "type": tr["type"], "anchor": tr.get("anchor", "cut"),
                              "capability": tr.get("capability"), "frames": tr["d"]}
                             for tr in plan["transitions"]]
    if plan["text"]:
        sheets["text"] = make_sheet(video, [(t["t0"] + t["t1"]) / 2 for t in plan["text"][:12]], rd / "text.jpg", 4, 300)
    clip_rows = []
    for c in plan["clips"][:60]:
        sl = slice(c.f0, min(c.f1, n))
        if sl.stop - sl.start > 2:
            clip_rows.append({"id": c.id, "mean_luma": round(float(luma[sl].mean()), 1), "sharp": round(float(np.median(sharp[sl])), 1)})
    sev = {"high": 0, "medium": 1, "low": 2, "info": 3}
    issues.sort(key=lambda x: sev[x["sev"]])
    high_count = sum(i["sev"] == "high" for i in issues)
    out = {"ok": True, "version": v, "file": file_label, "canonical_preview": canonical_preview,
           "preview_sha": sha256(video), "timeline_sha": sha256(P.timeline_path(v)), "high_count": high_count,
           "duration": round(info["duration"], 2),
           "format": f"{info['width']}x{info['height']}@{info['fps']}",
           "beat_sync_rendered": rendered_sync, "beat_sync_planned": planned_sync,
           "beat_sync_measured": rendered_sync,  # backwards-compatible alias
           "transition_timing": transition_timing,
           "reference_comparison": comparison, "audio": ld,
           "issues": issues, "sheets": {k: P.rel(x) for k, x in sheets.items() if x}, "per_clip": clip_rows,
           "NOT_MEASURABLE_HERE": ["ramp smoothness/feel", "whether transitions look good", "taste, story, subject interest",
                                   "text legibility on busy backgrounds - LOOK at sheets.text",
                                   "whether transitions match the reference - compare sheets/transitions.jpg with reference_cuts.jpg by eye"]}
    save_json(P.p("renders", f"v{v:03d}.review.json"), out)
    with P.locked():
        st = P.state()
        P.event(st, "reviewed", version=v, issues=len(issues), high_count=high_count)
        st["stage"] = "review" if st["stage"] in ("preview", "review") else st["stage"]
        P.save_state(st)
    emit(out)


if __name__ == "__main__":
    main()
