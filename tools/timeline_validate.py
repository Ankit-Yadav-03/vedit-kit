"""Validate a timeline and print the resolved cut table (cut time, beat offset, source range, speed).
usage: timeline_validate.py [--version N]
"""
import argparse

import numpy as np

from _common import *
from _timeline import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int)
    ap.add_argument("--file")
    add_project_arg(ap)
    a = ap.parse_args()
    P = get_project(a.project)
    st = P.state()
    v = a.version or st["current_version"]
    path = Path(a.file) if a.file else P.timeline_path(v)
    tl = load_json(path) or die(f"timeline not found: {path}")
    footage = load_json(P.p("analysis", "footage.json"), {"sources": {}})
    music = load_json(P.p("analysis", "music.json"))
    plan, err, warn = build_plan(tl, footage, music, P)
    if err:
        emit({"ok": False, "errors": err, "warnings": warn}, 1)
    res, fps = plan["res"], plan["fps"]
    cuts, hard_off = [], []
    for c in plan["clips"]:
        row = {"id": c.id, "src": c.src, "start": round(c.f0 / fps, 3), "end": round(c.f1 / fps, 3), "frames": c.f1 - c.f0,
               "src_range": [round(c.src_in, 2), round(c.src_out, 2)],
               "speed": f"{float(c.v.min() * c.k):.2f}-{float(c.v.max() * c.k):.2f}x"}
        if res.has_beats and c.f0 > 0:
            bt = res.beat_index(c.f0 / fps + res.offset)
            off_ms = (c.f0 / fps + res.offset - res.beat_music_t(round(bt))) * 1000
            row["cut_beat"] = round(bt, 2)
            row["off_beat_ms"] = round(off_ms, 1)
            hard_off.append(abs(off_ms))
            if abs(off_ms) > 1000 / fps:
                warn.append(f"cut into {c.id} is {off_ms:+.0f} ms from the nearest beat (>1 frame); intended?")
        if c.interp == "nearest" and c.v.min() * c.k < 0.8:
            warn.append(f"{c.id}: slow-motion with interp=nearest will judder; use blend or flow")
        if c.v.min() * c.k < 0.5 and c.interp == "blend":
            warn.append(f"{c.id}: <0.5x with interp=blend ghosts; use flow (slower render) or accept")
        src = footage["sources"][c.src]
        bad = [(s['start'], s['end']) for s in src["scenes"] if s["start"] < c.src_out and s["end"] > c.src_in and not s.get("usable", True)]
        if bad:
            warn.append(f"{c.id}: source range overlaps scenes flagged unusable {bad}")
        inner = [s["start"] for s in src["scenes"][1:] if c.src_in + 0.05 < s["start"] < c.src_out - 0.05]
        if inner:
            warn.append(f"{c.id}: source range contains a scene cut at {inner} - will show as an unplanned jump")
        cuts.append(row)
    dur = plan["total_frames"] / fps
    trs = []
    for t in plan["transitions"]:
        anchor = t.get("anchor", "cut")
        rep = t["cut"] if anchor in ("cut", "end") else t["start"]
        row = {"after": t["after"], "type": t["type"], "anchor": anchor, "frames": t["d"],
               "capability": t.get("capability"),
               "start": round(t["start"] / fps, 3), "cut": round(t["cut"] / fps, 3),
               "end": round((t["start"] + t["d"]) / fps, 3),
               "lead_ms": round(1000.0 * t.get("lead_frames", t["cut"] - t["start"]) / fps, 1),
               "tail_ms": round(1000.0 * t.get("tail_frames", t["start"] + t["d"] - t["cut"]) / fps, 1)}
        if res.has_beats:
            mt = rep / fps + res.offset
            off = (mt - res.beat_music_t(round(res.beat_index(mt)))) * 1000
            row["off_beat_ms"] = round(off, 1)
            # a beat that lands inside the effect but is not the anchor is where the effect is
            # only partly done: worth knowing, since the cut will read as soft there
            inner = []
            for bi in range(int(np.floor(res.beat_index(t["start"] / fps + res.offset))), 
                            int(np.ceil(res.beat_index((t["start"] + t["d"]) / fps + res.offset))) + 1):
                bt = res.beat_music_t(bi) - res.offset
                bf = bt * fps
                if t["start"] < bf < t["start"] + t["d"] and abs(bf - rep) > 0.5:
                    inner.append({"beat_s": round(bt, 3), "progress": round((bf - t["start"]) / t["d"], 2)})
            if inner:
                row["beats_inside"] = inner
            if abs(off) > 1000 / fps:
                warn.append(f"transition after {t['after']} ({t['type']}, anchor={anchor}) lands {off:+.0f} ms "
                            f"off the beat (>1 frame); the cut will read as early/late")
        trs.append(row)
    emit({"ok": True, "version": v, "duration_s": round(dur, 3), "frames": plan["total_frames"], "fps": fps,
          "output": f"{plan['W']}x{plan['H']}", "clips": len(cuts),
          "median_abs_off_beat_ms": round(sorted(hard_off)[len(hard_off) // 2], 1) if hard_off else None,
          "transitions": trs,
          "fx": [{"type": f["type"], "triggers": len(f["trig"])} for f in plan["fx"]],
          "text": len(plan["text"]), "sfx": len(plan["sfx"]), "warnings": warn, "table": cuts})


if __name__ == "__main__":
    main()
