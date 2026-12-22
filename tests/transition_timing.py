"""Anchor math for transitions: where the effect sits relative to the cut.

This is the regression test for the original timing bug: a transition was always centred on
the cut, so a 0.5-beat effect began ~133 ms *before* the beat and was only 56 % complete when
the beat arrived. Anchors make that a choice, and make the choice explicit in the plan.

Run: python tests/transition_timing.py
"""
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KIT / "tools"))

from _timeline import build_plan, default_anchor  # noqa: E402

FPS = 30.0
BEAT_S = 0.5                      # 120 BPM
FOOTAGE = {"sources": {k: {"duration": 10.0, "scenes": [], "width": 640, "height": 360}
                       for k in ("a", "b", "c")}}
FAILED = []


def check(name, got, want, tol=None):
    ok = (abs(got - want) <= tol) if (tol is not None and isinstance(got, (int, float))) else (got == want)
    if not ok:
        FAILED.append(f"{name}: got {got!r}, want {want!r}")
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f"  (want {want!r})"))


def timeline(transitions, clips=None):
    clips = clips or [
        {"id": "A", "src": "a", "src_in": 1.0, "dur": {"t": 2.0}},
        {"id": "B", "src": "b", "src_in": 1.0, "dur": {"t": 2.0}},
    ]
    return {"schema": 1, "output": {"width": 640, "height": 360, "fps": FPS}, "clips": clips,
            "transitions": transitions}


def plan_of(tl):
    plan, err, warn = build_plan(tl, FOOTAGE, None)
    if err:
        raise SystemExit(f"plan errors: {err}")
    return plan, warn


def case_defaults():
    print("default anchors by type")
    expect = {"dissolve": "cut", "dip_black": "cut", "flash": "cut", "whip_left": "end",
              "whip_up": "end", "push_right": "end", "slide_down": "end", "wipe_left": "cut",
              "zoom_in": "cut", "glitch": "cut"}
    for typ, want in expect.items():
        check(f"default_anchor({typ})", default_anchor(typ), want)


def case_start_math():
    print("start/cut/end and lead/tail for a 9-frame effect on the frame-60 cut")
    for anchor, want in (("cut", 56), ("end", 51), ("start", 60)):
        tl = timeline([{"after": "A", "type": "dissolve", "dur": {"t": 0.3}, "anchor": anchor}])
        plan, _ = plan_of(tl)
        tr = plan["transitions"][0]
        check(f"anchor={anchor} start frame", tr["start"], want)
        check(f"anchor={anchor} cut frame", tr["cut"], 60)
        check(f"anchor={anchor} d", tr["d"], 9)
        check(f"anchor={anchor} lead+tail == d", tr["lead_frames"] + tr["tail_frames"], 9)
        # how much of the effect is done when the beat (the cut) arrives
        p = (tr["cut"] - tr["start"]) / tr["d"]
        check(f"anchor={anchor} progress at cut", round(p, 2), {"cut": 0.44, "end": 1.0, "start": 0.0}[anchor], 0.06)


def case_type_defaults_apply():
    print("type-driven defaults reach the plan")
    tl = timeline([{"after": "A", "type": "whip_left", "dur": {"t": 0.3}},
                   {"after": "B", "type": "dissolve", "dur": {"t": 0.3}}],
                  clips=[{"id": "A", "src": "a", "src_in": 1.0, "dur": {"t": 2.0}},
                         {"id": "B", "src": "b", "src_in": 1.0, "dur": {"t": 2.0}},
                         {"id": "C", "src": "c", "src_in": 1.0, "dur": {"t": 2.0}}])
    plan, _ = plan_of(tl)
    by = {t["after"]: t for t in plan["transitions"]}
    check("whip_left anchor", by["A"]["anchor"], "end")
    check("dissolve anchor", by["B"]["anchor"], "cut")
    check("whip ends on the cut", by["A"]["start"] + by["A"]["d"], by["A"]["cut"])


def case_handle_warning():
    print("end anchoring needs twice the pre-roll, and says so when the source has none")
    clips = [{"id": "A", "src": "a", "src_in": 1.0, "dur": {"t": 2.0}},
             {"id": "B", "src": "b", "src_in": 0.02, "dur": {"t": 2.0}}]
    _, warn_end = plan_of(timeline([{"after": "A", "type": "whip_left", "dur": {"t": 0.5}}], clips))
    _, warn_cut = plan_of(timeline([{"after": "A", "type": "dissolve", "dur": {"t": 0.5}}], clips))
    end_pre = [w for w in warn_end if "pre-roll" in w]
    cut_pre = [w for w in warn_cut if "pre-roll" in w]
    check("end-anchored warns about pre-roll", len(end_pre), 1)
    check("centred also warns, but for half as many frames", len(cut_pre), 1)
    check("end-anchored pre-roll frames == d", "15 pre-roll frames" in end_pre[0], True)
    check("centred pre-roll frames == d/2", "7 pre-roll frames" in cut_pre[0], True)


def case_bad_anchor():
    print("invalid anchor is an error, not a silent fallback")
    plan, err, _ = build_plan(timeline([{"after": "A", "type": "dissolve", "dur": {"t": 0.3},
                                         "anchor": "middle"}]), FOOTAGE, None)
    check("unknown anchor rejected", any("unknown anchor" in e for e in err), True)


def case_shorter_than_effect():
    print("a transition longer than the clip is an error, not a frozen frame")
    clips = [{"id": "A", "src": "a", "src_in": 1.0, "dur": {"t": 1.0}},
             {"id": "B", "src": "b", "src_in": 1.0, "dur": {"t": 1.0}}]
    _, err, _ = build_plan(timeline([{"after": "A", "type": "dissolve", "dur": {"t": 1.1}}], clips),
                           FOOTAGE, None)
    check("d longer than the clip rejected", any("longer than an adjacent clip" in e for e in err), True)


if __name__ == "__main__":
    for fn in (case_defaults, case_start_math, case_type_defaults_apply, case_handle_warning,
               case_bad_anchor, case_shorter_than_effect):
        fn()
    if FAILED:
        print("\nFAILED:")
        for f in FAILED:
            print("  -", f)
        sys.exit(1)
    print("\nall anchor checks passed")
