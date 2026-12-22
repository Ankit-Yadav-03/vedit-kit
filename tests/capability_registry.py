"""Capability registry: validation, matching, expansion, and the full plan round-trip.

The registry is the Phase-2 answer to `unmapped[]`: an effect the vocabulary cannot name is
written down as a composition of primitives that already render, then matched against future
measurements. This test holds it to three promises:

  * a broken entry is rejected loudly (no silent fallback to the built-in vocabulary);
  * matching is deterministic and explainable (hard constraints, then specificity, priority, id);
  * an id and a suggested fragment actually compile into a plan the renderer can draw.

Run: python tests/capability_registry.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KIT / "tools"))

import _capabilities as C  # noqa: E402
import _refseg  # noqa: E402
from _timeline import ANCHORS, FX_TYPES, SFX_TYPES, TRANSITIONS, build_plan  # noqa: E402

FPS = 30.0
BEAT_S = 0.5                      # 120 BPM
FOOTAGE = {"sources": {k: {"duration": 10.0, "scenes": [], "width": 640, "height": 360}
                       for k in ("a", "b", "c")}}
VOCAB = (TRANSITIONS, FX_TYPES, SFX_TYPES, ANCHORS)
FAILED = []


def check(name, cond, detail=""):
    if not cond:
        FAILED.append(f"{name} {detail}")
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  {detail}" if detail else ""))


def close(name, got, want, tol=1e-6):
    ok = isinstance(got, (int, float)) and abs(got - want) <= tol
    if not ok:
        FAILED.append(f"{name}: got {got!r}, want {want!r}")
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f"  (want {want!r})"))


def effect(transition="flash", match=None, fx=None, sfx=None, timing=None):
    return {"layers": {"transition": {"type": transition}, "timing": timing or {},
                       "fx": fx or [], "sfx": sfx or []},
            "match": {"kind": ["flash"]} if match is None else match}


# ---------------------------------------------------------------- cases
def case_shipped_registry():
    print("shipped registry")
    reg = C.load()
    check("validates clean", C.validate(reg, *VOCAB) == [], str(C.validate(reg, *VOCAB)))
    check("has effects", len(C.effect_ids(reg)) >= 5, f"{len(C.effect_ids(reg))} entries")
    check("generated doc is in sync", C.doc_in_sync(reg, *VOCAB)[0], "run capabilities.py --doc --write")
    for eid in C.effect_ids(reg):
        e = reg["effects"][eid]
        for d in ("left", "right", "up", "down", None):
            if d is None and "{" in e["layers"]["transition"]["type"]:
                continue
            base = C.base_type(e, d)
            check(f"'{eid}' base '{base}' exists", base in TRANSITIONS)
    check("no effect shadows a built-in name",
          all(eid not in TRANSITIONS for eid in C.effect_ids(reg)))


def case_rejects():
    print("validation rejects")
    good = {"ok": effect()}
    cases = {
        "unknown base transition": (effect(transition="spin_lol"), "not a transition"),
        "base cut without any layer": (effect(transition="cut"), "at least one fx or sfx"),
        "base cut with a duration": (effect(transition="cut", fx=[{"type": "chroma"}],
                                            timing={"dur_ms": 200}), "dur_ms is"),
        "unknown fx": (effect(fx=[{"type": "sparkle"}]), "is not one of"),
        "unknown sfx": (effect(sfx=[{"type": "boom"}]), "is not one of"),
        "bad anchor": (effect(timing={"anchor": "middle"}), "is not one of"),
        "unresolvable template": (effect(transition="{foo}"), "not a usable template"),
        "empty match": (effect(match={}), "never be selected"),
        "unmeasured feature": (effect(match={"kind": ["flash"], "features": {"shakiness": [0, 1]}}),
                               "is not a measured feature"),
        "inverted range": (effect(match={"kind": ["flash"], "features": {"luma_max": [9, 1]}}),
                           "[min, max]"),
        "direction-specific base without direction":
            (effect(transition="whip_left", match={"kind": ["whip"]}), "direction-specific"),
        "bad at spec": (effect(fx=[{"type": "chroma", "at": {"frame": 3}}]), "'at' must be"),
        "non-integer priority": (effect(match={"kind": ["flash"], "priority": 1.5}), "must be an integer"),
    }
    check("the shared good entry validates", C.validate({"effects": good}, *VOCAB) == [])
    for name, (bad, needle) in cases.items():
        errs = C.validate({"effects": {"bad": bad}}, *VOCAB)
        check(name, any(needle in e for e in errs), str(errs)[:160])


def case_features_are_measured():
    """A constraint on a key classify() never emits would silently never match."""
    n = 30
    feats = {"luma": np.full(n, 120.0), "sharp": np.full(n, 50.0), "mag": np.zeros(n),
             "tx": np.zeros(n), "ty": np.zeros(n), "logs": np.zeros(n), "rot": np.zeros(n),
             "coh": np.zeros(n),
             "h": [np.full(8 ** 3, 1 / 8 ** 3, np.float32) for _ in range(n)]}
    rec = _refseg.classify(feats, 10, 14, 12, FPS, {})
    check("OBSERVABLE_FEATURES matches classify()",
          set(rec["features"]) == set(C.OBSERVABLE_FEATURES),
          f"missing {sorted(set(C.OBSERVABLE_FEATURES) - set(rec['features']))}, "
          f"extra {sorted(set(rec['features']) - set(C.OBSERVABLE_FEATURES))}")


def case_match():
    print("matching")
    reg = C.load()
    flash = {"kind": "flash", "direction": None, "dur_ms": 400.0, "confidence": 0.8,
             "features": {"luma_max": 245.0, "zoom_log_total": 0.0}}
    hit = C.match(reg, flash, TRANSITIONS)
    check("flash -> flash_boom", (hit or {}).get("id") == "flash_boom", str(hit and hit["id"]))

    zoomed = dict(flash, features={"luma_max": 245.0, "zoom_log_total": 0.2})
    hit = C.match(reg, zoomed, TRANSITIONS)
    check("zoomier flash -> flash_punch (more specific wins)", (hit or {}).get("id") == "flash_punch",
          str(hit and hit["id"]))
    check("runner-up is reported", bool(hit and hit["runner_up"]), str(hit and hit["runner_up"]))
    check("winner has no failed check", all(c["ok"] for c in (hit or {}).get("checks") or []))

    whip = {"kind": "whip", "direction": "right", "dur_ms": 500.0, "confidence": 0.8,
            "features": {"luma_max": 120.0}}
    check("whip right -> whip_whoosh", (C.match(reg, whip, TRANSITIONS) or {}).get("id") == "whip_whoosh")
    check("whip without direction matches nothing",
          C.match(reg, dict(whip, direction=None), TRANSITIONS) is None)
    check("unknown kind matches nothing",
          C.match(reg, dict(whip, kind="iris"), TRANSITIONS) is None)
    check("duration outside the range matches nothing",
          C.match(reg, dict(whip, dur_ms=5000.0), TRANSITIONS) is None)
    check("duration range is inclusive",
          (C.match(reg, dict(whip, dur_ms=80.0), TRANSITIONS) or {}).get("id") == "whip_whoosh")
    check("a base type outside the vocabulary is not suggested",
          C.match(reg, whip, {"dissolve"}) is None)

    print("determinism")
    syn = {"effects": {
        "aaa_specific": effect(match={"kind": ["flash"], "features": {"luma_max": [0, 255]}}),
        "bbb_generic": effect(match={"kind": ["flash"]}),
        "ccc_priority": effect(match={"kind": ["flash"], "features": {"luma_max": [0, 255]},
                                     "priority": 7}),
    }}
    obs = {"kind": "flash", "direction": None, "dur_ms": 400.0, "confidence": 0.8,
           "features": {"luma_max": 200.0}}
    check("priority beats an alphabetical tie", C.match(syn, obs)["id"] == "ccc_priority")
    del syn["effects"]["ccc_priority"]
    check("specificity beats generality", C.match(syn, obs)["id"] == "aaa_specific")
    syn["effects"]["aaa_specific"]["match"]["priority"] = 2
    syn["effects"]["bbb_generic"]["match"]["priority"] = 3
    check("specificity beats priority (a general entry cannot bury a specific one)",
          C.match(syn, obs)["id"] == "aaa_specific")
    syn["effects"]["bbb_generic"]["match"]["priority"] = 2
    check("exact tie resolves by id", C.match(syn, obs)["id"] == "aaa_specific")
    check("same input, same answer",
          C.match(syn, obs)["id"] == C.match(syn, dict(obs))["id"])


def case_near_misses():
    print("near misses are the seed for a new entry")
    reg = C.load()
    obs = {"kind": "flash", "direction": None, "dur_ms": 400.0, "confidence": 0.9,
           "features": {"luma_max": 245.0, "zoom_log_total": 9.0}}
    nm = C.near_misses(reg, obs)
    check("flash with a huge zoom misses only on a feature",
          [x["id"] for x in nm] == ["flash_punch"], str(nm))
    check("the failed constraint is named", nm and "features.zoom_log_total" in nm[0]["failed"], str(nm))
    obs2 = {"kind": "iris", "direction": None, "dur_ms": 300.0, "confidence": 0.5, "features": {}}
    check("a different kind is not a near miss", C.near_misses(reg, obs2) == [])


def case_expand():
    print("expansion")
    e = effect(transition="whip_{direction}",
               timing={"anchor": "end", "dur_ms": 400},
               fx=[{"type": "chroma", "at": {"ms": -100}, "amount": 0.02}],
               sfx=[{"type": "whoosh", "at": "anchor", "dur_ms": 300, "gain_db": -8}],
               match={"kind": ["whip"]})
    ctx = {"start": 50, "cut": 60, "end": 68, "anchor": "cut", "fps": FPS,
           "direction": "right", "total": 300}
    out = C.expand("x", e, ctx)
    check("entry anchor wins over the caller's", out["anchor"], "end")
    close("dur default is ms -> seconds", out["dur_ms"], 400)
    close("fx after -> before the end anchor", out["fx"][0]["trig"][0], (68 - 3) / FPS)
    close("sfx sits on the anchor", out["sfx"][0]["t"], 68 / FPS)
    close("sfx duration", out["sfx"][0]["d"], 0.3)
    check("fx carries the effect id", out["fx"][0]["capability"] == "x")
    check("fx is plan-ready (trig list)", isinstance(out["fx"][0]["trig"], list))

    far = C.expand("x", effect(fx=[{"type": "chroma", "at": {"ms": -99999}}]), dict(ctx, anchor="cut"))
    close("negative instant clamps to 0", far["fx"][0]["trig"][0], 0.0)
    far = C.expand("x", effect(fx=[{"type": "chroma", "at": {"ms": 99999}}]), ctx)
    close("past the end clamps to the timeline", far["fx"][0]["trig"][0], 10.0)

    frag = C.to_timeline("x", e, ctx, after="A")
    row = frag["transitions"][0]
    check("fragment is a real transition", row["type"] == "whip_right", str(row))
    check("fragment keeps the anchor", row["anchor"] == "end")
    check("fragment has a duration", row["dur"] == {"t": 0.4})
    check("fragment fx carries the anchor offset", frag["fx"][0]["anchor_offset_ms"] == -100.0,
          str(frag["fx"][0]))
    check("fragment sfx carries the anchor offset", frag["sfx"][0]["anchor_offset_ms"] == 0.0)
    _assert_valid_timeline("suggested fragment", frag)


def _clips():
    return [{"id": "A", "src": "a", "src_in": 1.0, "dur": {"t": 2.0}},
            {"id": "B", "src": "b", "src_in": 1.0, "dur": {"t": 2.0}},
            {"id": "C", "src": "c", "src_in": 1.0, "dur": {"t": 2.0}}]


def _assert_valid_timeline(name, transitions_fragment, clips=None):
    tl = {"schema": 1, "output": {"width": 640, "height": 360, "fps": FPS},
          "clips": clips or _clips()}
    for k in ("transitions", "fx", "sfx"):
        if transitions_fragment.get(k):
            tl[k] = transitions_fragment[k]
    plan, err, _ = build_plan(tl, FOOTAGE, None)
    if err:
        FAILED.append(f"{name}: plan errors {err}")
        print(f"  FAIL {name}: {err}")
        return None
    print(f"  ok   {name}: compiles")
    return plan


def case_plan_roundtrip():
    print("plan round-trip")
    plan = _assert_valid_timeline("whip_whoosh as a transition type",
                                  {"transitions": [{"after": "A", "type": "whip_whoosh",
                                                    "direction": "right", "dur": {"t": 0.4}}]})
    if plan:
        tr = plan["transitions"][0]
        check("expands to the base primitive", tr["type"] == "whip_right", tr["type"])
        check("carries the capability id", tr["capability"] == "whip_whoosh")
        check("end-anchored", tr["anchor"] == "end" and tr["start"] + tr["d"] == tr["cut"])
        check("one whoosh in the plan", [s["type"] for s in plan["sfx"]] == ["whoosh"],
              str([s["type"] for s in plan["sfx"]]))
        close("whoosh on the cut", plan["sfx"][0]["t"], tr["cut"] / FPS)

    plan = _assert_valid_timeline("flash_punch adds a pulse and an impact",
                                  {"transitions": [{"after": "A", "type": "flash_punch"}]})
    if plan:
        check("flash kept", plan["transitions"][0]["type"] == "flash")
        check("pulse added", [f["type"] for f in plan["fx"]] == ["zoom_pulse"], str(plan["fx"]))
        check("impact added", [s["type"] for s in plan["sfx"]] == ["impact"])
        close("fx trigger on the cut", plan["fx"][0]["trig"][0], 2.0)

    print("every expanded primitive is drawable")
    import timeline_render
    for eid in C.effect_ids(C.load()):
        e = C.load()["effects"][eid]
        base = C.base_type(e, "right")
        check(f"'{eid}' transition renderable", base in timeline_render.TR_FUNCS)
        for it in e["layers"].get("fx") or []:
            check(f"'{eid}' fx {it['type']} known to the renderer", it["type"] in FX_TYPES)


def case_plan_cut_base():
    print("base cut: layers on the boundary, no transition window")
    entry = effect(transition="cut",
                   fx=[{"type": "zoom_pulse", "at": "anchor", "amount": 0.08, "decay": 9}],
                   sfx=[{"type": "impact", "at": "anchor", "gain_db": -4}],
                   match={"kind": ["cut"]})
    reg = {"effects": {"cut_punch": entry}}
    check("cut + layers validates", C.validate(reg, *VOCAB) == [], str(C.validate(reg, *VOCAB)))
    tmp = Path(tempfile.mkdtemp(prefix="vedit_cap_"))
    try:
        (tmp / C.REGISTRY_NAME).write_text(json.dumps(reg))

        class P:
            root = tmp
        tl = {"schema": 1, "output": {"width": 640, "height": 360, "fps": FPS}, "clips": _clips(),
              "transitions": [{"after": "A", "type": "cut_punch"}]}
        plan, err, _ = build_plan(tl, FOOTAGE, None, P)
        check("plan compiles", not err, str(err))
        check("no transition row is emitted", plan["transitions"] == [], str(plan["transitions"]))
        check("the pulse is planned", [f["type"] for f in plan["fx"]] == ["zoom_pulse"], str(plan["fx"]))
        close("pulse on the cut frame", plan["fx"][0]["trig"][0], 2.0)
        check("the impact is planned", [s["type"] for s in plan["sfx"]] == ["impact"], str(plan["sfx"]))
        close("impact on the cut", plan["sfx"][0]["t"], 2.0)

        # bare `cut` in a timeline stays a no-op: it must not need a registry entry
        bare = {"transitions": [{"after": "A", "type": "cut"}]}
        plan2, err2, _ = build_plan({**tl, **bare}, FOOTAGE, None)
        check("bare cut still compiles", not err2, str(err2))
        check("bare cut adds nothing", not plan2["transitions"] and not plan2["fx"] and not plan2["sfx"])

        # the same id with an explicit duration is still fine - duration is ignored for a cut
        d = {"transitions": [{"after": "A", "type": "cut_punch", "dur": {"t": 0.2}}]}
        _, err3, _ = build_plan({**tl, **d}, FOOTAGE, None, P)
        check("an explicit dur on a cut base does not break the plan", not err3, str(err3))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def case_errors():
    print("authoring errors are errors")
    tl = {"schema": 1, "output": {"width": 640, "height": 360, "fps": FPS}, "clips": _clips(),
          "transitions": [{"after": "A", "type": "whip_whoosh"}]}
    _, err, _ = build_plan(tl, FOOTAGE, None)
    check("templated effect without direction", any("direction" in e for e in err), str(err))
    check("the error lists the registry ids", any("whip_whoosh" in e for e in err), str(err))

    tl["transitions"] = [{"after": "A", "type": "whip_whoosh", "direction": "sideways"}]
    _, err, _ = build_plan(tl, FOOTAGE, None)
    check("bad direction", any("direction must be one of" in e for e in err), str(err))

    tl["transitions"] = [{"after": "A", "type": "no_such_effect"}]
    _, err, _ = build_plan(tl, FOOTAGE, None)
    check("unknown effect", any("unknown transition" in e for e in err), str(err))

    print("a broken registry blocks the plan instead of silently degrading")
    tmp = Path(tempfile.mkdtemp(prefix="vedit_cap_"))
    try:
        (tmp / C.REGISTRY_NAME).write_text(json.dumps({"effects": {
            "broken": effect(transition="not_a_transition", match={"kind": ["flash"]})}}))
        class P:  # the only attribute build_plan uses
            root = tmp
        tl["transitions"] = [{"after": "A", "type": "dissolve", "dur": {"t": 0.3}}]
        _, err, _ = build_plan(tl, FOOTAGE, None, P)
        check("registry errors reach the plan", any("capabilities:" in e for e in err), str(err))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def case_writer():
    print("registry writer")
    raw = json.loads((KIT / C.REGISTRY_NAME).read_text(encoding="utf-8"))
    tmpdir = Path(tempfile.mkdtemp(prefix="vedit_cap_"))
    tmp = tmpdir / "capabilities.json"
    try:
        C.write_registry(tmp, raw)
        once = tmp.read_bytes()
        C.write_registry(tmp, json.loads(once))
        check("round-trips every key (incl. _about)", json.loads(once) == raw)
        check("idempotent", tmp.read_bytes() == once)
        check("short ranges stay on one line", b'"luma_max": [200, 255]' in once)
        check("the long _about block is not collapsed", once.count(b"\n") > 50)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def case_project_override():
    print("project-local registry overrides the global one")
    tmp = Path(tempfile.mkdtemp(prefix="vedit_cap_"))
    try:
        (tmp / C.REGISTRY_NAME).write_text(json.dumps({"effects": {
            "whip_whoosh": effect(transition="whip_{direction}",
                                  timing={"anchor": "cut"},
                                  sfx=[{"type": "tick", "at": "start"}],
                                  match={"kind": ["whip"]})}}))
        reg = C.load(tmp)
        e = reg["effects"]["whip_whoosh"]
        check("local entry wins", e["layers"]["timing"]["anchor"] == "cut", str(e["layers"]["timing"]))
        check("global entries are still there", "flash_boom" in reg["effects"])
        check("override validates", C.validate(reg, *VOCAB) == [], str(C.validate(reg, *VOCAB)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    for fn in (case_shipped_registry, case_rejects, case_features_are_measured, case_match,
               case_near_misses, case_expand, case_plan_roundtrip, case_plan_cut_base, case_errors,
               case_writer, case_project_override):
        fn()
    if FAILED:
        print("\nFAILED:")
        for f in FAILED:
            print("  -", f)
        sys.exit(1)
    print("\ncapability registry checks passed")
