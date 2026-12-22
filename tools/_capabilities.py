"""Capability registry: name and compose effects the built-in vocabulary cannot express.

`_refseg` labels every transition window with the strongest *built-in* primitive. When the
reference does something the vocabulary has no word for, `reference_analyze` reports the
measured signature in `unmapped[]` and the loop dead-ends: the timeline validator rejects
invented type names, so the effect could only be approximated by hand and then forgotten.

The registry closes that loop. An effect is a *composition* of primitives that already render:

    transition   exactly one built-in transition type (the base). `{direction}` is filled from
                 the timeline entry or from the measurement. `cut` is allowed as a base when the
                 effect also carries at least one fx or sfx layer, so "hard cut + zoom pulse +
                 impact" is one named thing instead of three loose rows.
    timing       anchor (cut/start/end) and an optional default duration in **milliseconds** -
                 frames are fps-dependent, so durations in the registry never use them. A `cut`
                 base has no window, so `dur_ms` on it is rejected rather than ignored.
    fx[]         0..n built-in overlay effects, each timed relative to the anchor
    sfx[]        0..n built-in sounds, each timed relative to the anchor

`match` decides whether a *measured* transition is this effect. Constraints are hard: kind,
direction, duration range, confidence floor and feature ranges. Every constraint must hold,
then the most specific entry wins (most constraints), then `priority`, then id - so the result
is deterministic and explainable instead of "closest by vibes".

Deliberate limits of v1:
  * constraints live on `features` only, because `params` changes per classifier branch and
    cannot be depended on; a constraint on a key the analyser never emits would silently
    never match, which is worse than saying "features only";
  * a `cut` base is only allowed together with at least one fx/sfx layer: a plain hard cut is not
    an effect, and a `cut` entry with `timing.dur_ms` is an error (there is no window to fill);
  * duck/mute/gap are mixer-level, not `SFX_TYPES`, so they cannot be expressed as a layer.

This module must not import `_timeline` (that would be a cycle). The caller passes the live
vocabulary in, which is also what makes `validate()` testable without a timeline.
"""
from pathlib import Path

import json
import re

from _common import KIT, load_json

REGISTRY_NAME = "capabilities.json"
DOC_PATH = Path(".opencode") / "skills" / "timeline-authoring" / "CAPABILITIES.md"
DIRS = ("left", "right", "up", "down")
ANCHOR_WORDS = ("anchor", "start", "cut", "end")
MAX_LAYERS = 8

# Feature keys `_refseg.classify` emits for every window, whatever the branch. Tests assert this
# set against a real classify() call, so a registry constraint cannot reference a dead key.
OBSERVABLE_FEATURES = (
    "flow_px", "coherence", "pan_widths_per_s", "zoom_log_total", "rotation_deg", "sharp_ratio",
    "hist_separation", "blockiness", "rgb_shift_px", "luma_min", "luma_max",
)


# ---------------------------------------------------------------- loading
def load(project_root=None):
    """Global registry, then an optional project-local one that overrides entries by id."""
    out = {"schema": 1, "effects": {}}
    files = [KIT / REGISTRY_NAME]
    if project_root:
        files.append(Path(project_root) / REGISTRY_NAME)
    for f in files:
        if not Path(f).exists():
            continue
        reg = load_json(f, {}) or {}
        effects = reg.get("effects")
        if not isinstance(effects, dict):
            raise ValueError(f"{f}: 'effects' must be an object")
        out["effects"].update(effects)
    return out


def effect_ids(reg):
    return sorted((reg.get("effects") or {}).keys())


# ---------------------------------------------------------------- writing
_SCALAR = re.compile(r"-?\d+(?:\.\d+)?|true|false|null|\"[^\"\n]*\"")
_ARR = re.compile(r"\[([^\[\]{}]*)\]")


def _collapse(m):
    """Keep short scalar arrays on one line; leave everything else to json.dumps."""
    items = [x.strip() for x in m.group(1).split(",")]
    if not items or len(items) > 4 or not all(_SCALAR.fullmatch(x) for x in items):
        return m.group(0)
    return "[" + ", ".join(items) + "]"


def dump_registry(reg):
    """Canonical registry JSON: 2-space indent, but `[200, 255]` stays on one line.

    Hand-editing `match` ranges is the normal workflow and json.dumps would spread each range
    over four lines; `_about` (8 strings) is deliberately too long to collapse.
    """
    text = json.dumps(reg, indent=2, ensure_ascii=False)
    return _ARR.sub(_collapse, text) + "\n"


def write_registry(path, reg):
    """Write the RAW registry dict. `load()` is a merged, normalised view and drops unknown
    top-level keys such as `_about`, so never write its return value back to the global file."""
    p = Path(path)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(dump_registry(reg), encoding="utf-8")
    tmp.replace(p)


# ---------------------------------------------------------------- validation
def _is_range(v):
    return (isinstance(v, (list, tuple)) and len(v) == 2
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
            and float(v[0]) <= float(v[1]))


def _bad_at(spec):
    if spec is None or spec in ANCHOR_WORDS:
        return False
    if isinstance(spec, dict) and set(spec) == {"ms"}:
        return not isinstance(spec["ms"], (int, float)) or isinstance(spec["ms"], bool)
    return True


def _base_types(typ):
    """Concrete types a base template expands to (`whip_{direction}` -> whip_left...)."""
    if "{" not in typ:
        return [typ]
    if typ.count("{direction}") != 1 or typ.replace("{direction}", "") == "":
        return []
    try:
        return [typ.format(direction=d) for d in DIRS]
    except (KeyError, IndexError, ValueError):
        return []


def validate(reg, transitions, fx_types, sfx_types, anchors, dirs=DIRS):
    """Every way the registry can be wrong, as a list of messages (empty means valid)."""
    errs = []
    effects = reg.get("effects") or {}
    if not isinstance(effects, dict):
        return ["'effects' must be an object keyed by effect id"]
    for name, e in effects.items():
        p = f"effect '{name}'"
        if not isinstance(name, str) or not name.strip():
            errs.append("effect ids must be non-empty strings")
            continue
        if name in transitions:
            errs.append(f"{p}: id collides with the built-in transition of the same name")
        if not isinstance(e, dict):
            errs.append(f"{p}: must be an object")
            continue
        layers = e.get("layers")
        if not isinstance(layers, dict):
            errs.append(f"{p}: needs a 'layers' object")
            continue
        unknown = set(layers) - {"transition", "timing", "fx", "sfx"}
        if unknown:
            errs.append(f"{p}: unknown layer(s) {sorted(unknown)} (have transition, timing, fx, sfx)")
        tr = layers.get("transition")
        if not isinstance(tr, dict) or not tr.get("type"):
            errs.append(f"{p}: needs layers.transition.type (the base transition)")
        else:
            typ = tr["type"]
            tim0 = layers.get("timing")
            if typ == "cut":
                if not (layers.get("fx") or layers.get("sfx")):
                    errs.append(f"{p}: base 'cut' needs at least one fx or sfx layer - a plain cut is "
                                "not an effect")
                if isinstance(tim0, dict) and tim0.get("dur_ms"):
                    errs.append(f"{p}: base 'cut' has no transition window, so timing.dur_ms is "
                                "meaningless (all layers are timed from the cut)")
            else:
                concrete = _base_types(typ)
                if not concrete:
                    errs.append(f"{p}: base type '{typ}' is not a usable template (only {{direction}} is supported)")
                elif any(c not in transitions for c in concrete):
                    bad = [c for c in concrete if c not in transitions]
                    errs.append(f"{p}: base type '{typ}' expands to {bad} which is not a transition")
            if "strength" in tr and not (isinstance(tr["strength"], (int, float)) and 0 <= tr["strength"] <= 1):
                errs.append(f"{p}: layers.transition.strength must be a number in 0..1")
        tim = layers.get("timing")
        if tim is not None:
            if not isinstance(tim, dict):
                errs.append(f"{p}: layers.timing must be an object")
            else:
                if set(tim) - {"anchor", "dur_ms"}:
                    errs.append(f"{p}: layers.timing has unknown key(s) {sorted(set(tim) - {'anchor', 'dur_ms'})}")
                if tim.get("anchor") is not None and tim["anchor"] not in anchors:
                    errs.append(f"{p}: timing.anchor '{tim['anchor']}' is not one of {list(anchors)}")
                d = tim.get("dur_ms")
                if d is not None and not (isinstance(d, (int, float)) and not isinstance(d, bool) and d > 0):
                    errs.append(f"{p}: timing.dur_ms must be a positive number of milliseconds or null")
        for kind, vocab in (("fx", fx_types), ("sfx", sfx_types)):
            items = layers.get(kind) or []
            if not isinstance(items, list):
                errs.append(f"{p}: layers.{kind} must be a list")
                continue
            if len(items) > MAX_LAYERS:
                errs.append(f"{p}: layers.{kind} has {len(items)} items (max {MAX_LAYERS})")
            for i, it in enumerate(items):
                q = f"{p} layers.{kind}[{i}]"
                if not isinstance(it, dict):
                    errs.append(f"{q}: must be an object")
                    continue
                if it.get("type") not in vocab:
                    errs.append(f"{q}: type '{it.get('type')}' is not one of {sorted(vocab)}")
                if _bad_at(it.get("at")):
                    errs.append(f"{q}: 'at' must be anchor/start/cut/end, {{\"ms\": number}} or omitted")
                if "dur_ms" in it and not (isinstance(it["dur_ms"], (int, float)) and it["dur_ms"] >= 0):
                    errs.append(f"{q}: dur_ms must be a non-negative number")
                for num in ("amount", "decay", "gain_db"):
                    if num in it and not isinstance(it[num], (int, float)):
                        errs.append(f"{q}: {num} must be a number")
        m = e.get("match")
        if not isinstance(m, dict):
            errs.append(f"{p}: needs a 'match' object (otherwise it can never be selected)")
            continue
        if not m:
            errs.append(f"{p}: match is empty - the effect would never be selected")
            continue
        unknown = set(m) - {"kind", "direction", "dur_ms", "features", "min_confidence", "priority"}
        if unknown:
            errs.append(f"{p}: match has unknown key(s) {sorted(unknown)}")
        kinds = m.get("kind")
        if kinds is not None and (not isinstance(kinds, list) or not kinds
                                  or not all(isinstance(k, str) and k for k in kinds)):
            errs.append(f"{p}: match.kind must be a non-empty list of classifier kinds")
        dr = m.get("direction")
        if dr is not None and (not isinstance(dr, list) or not all(d in dirs for d in dr)):
            errs.append(f"{p}: match.direction must be a list of {list(dirs)}")
        base_now = str(tr.get("type", "")) if isinstance(tr, dict) else ""
        suffix = base_now.rsplit("_", 1)[-1] if "_" in base_now else None
        if suffix in dirs and "{" not in base_now and dr != [suffix]:
            errs.append(f"{p}: base type '{base_now}' is direction-specific but match.direction is "
                        f"{dr if dr is not None else 'unset'}; it would match the opposite whip/push")
        if m.get("dur_ms") is not None and not _is_range(m["dur_ms"]):
            errs.append(f"{p}: match.dur_ms must be [min, max] milliseconds")
        mc = m.get("min_confidence")
        if mc is not None and not (isinstance(mc, (int, float)) and 0 <= mc <= 1):
            errs.append(f"{p}: match.min_confidence must be in 0..1")
        pr = m.get("priority", 0)
        if not isinstance(pr, int) or isinstance(pr, bool):
            errs.append(f"{p}: match.priority must be an integer")
        feats = m.get("features")
        if feats is not None:
            if not isinstance(feats, dict):
                errs.append(f"{p}: match.features must be an object of [min, max] ranges")
            else:
                for k, r in feats.items():
                    if k not in OBSERVABLE_FEATURES:
                        errs.append(f"{p}: match.features['{k}'] is not a measured feature "
                                    f"(have {list(OBSERVABLE_FEATURES)})")
                    elif not _is_range(r):
                        errs.append(f"{p}: match.features['{k}'] must be [min, max]")
    return errs


# ---------------------------------------------------------------- matching
def base_type(entry, direction=None):
    typ = entry["layers"]["transition"]["type"]
    if "{" not in typ:
        return typ
    if not direction:
        raise ValueError(f"effect needs a direction for '{typ}'")
    return typ.format(direction=direction)


def _holds(value, spec):
    return value is not None and float(spec[0]) <= float(value) <= float(spec[1])


HARD = ("kind", "direction", "dur_ms", "min_confidence")


def _checks(m, obs):
    """Evaluate one entry's match block against a measurement. Returns (checks, failed_labels)."""
    feats = obs.get("features") or {}
    dur = obs.get("dur_ms")
    checks, failed = [], []
    for label, spec in (("kind", m.get("kind")), ("direction", m.get("direction"))):
        if spec is None:
            continue
        value = obs.get(label)
        ok = value in spec
        checks.append({"constraint": label, "value": value, "allowed": spec, "ok": ok})
        if not ok:
            failed.append(label)
    if m.get("dur_ms") is not None:
        ok = _holds(dur, m["dur_ms"])
        checks.append({"constraint": "dur_ms", "value": dur, "allowed": m["dur_ms"], "ok": ok})
        if not ok:
            failed.append("dur_ms")
    if m.get("min_confidence") is not None:
        c = obs.get("confidence")
        ok = c is not None and c >= m["min_confidence"]
        checks.append({"constraint": "min_confidence", "value": c,
                       "allowed": m["min_confidence"], "ok": ok})
        if not ok:
            failed.append("min_confidence")
    for k, r in (m.get("features") or {}).items():
        ok = _holds(feats.get(k), r)
        checks.append({"constraint": f"features.{k}", "value": feats.get(k), "allowed": r, "ok": ok})
        if not ok:
            failed.append(f"features.{k}")
    return checks, failed


def match(reg, obs, transitions=None):
    """Best registry effect for one measured transition, or None.

    `obs` is {kind, direction, dur_ms, features, confidence}. Any failed constraint means "not
    this effect" - a partial match is not evidence. Returns the winner plus the constraints it
    satisfied, so the choice can be shown to a human.
    """
    obs = obs or {}
    ranked = []
    for name in effect_ids(reg):
        e = reg["effects"][name]
        m = e.get("match") or {}
        if transitions is not None:
            try:
                base = base_type(e, obs.get("direction"))
            except ValueError:
                continue
            if base not in transitions:
                continue
        elif "{" in str((e.get("layers") or {}).get("transition", {}).get("type", "")) and not obs.get("direction"):
            continue
        checks, failed = _checks(m, obs)
        if failed or not checks:
            continue
        ranked.append((len(checks), int(m.get("priority", 0)), name, checks))
    if not ranked:
        return None
    ranked.sort(key=lambda r: (-r[0], -r[1], r[2]))
    spec, prio, name, checks = ranked[0]
    return {"id": name, "specificity": spec, "priority": prio, "checks": checks,
            "runner_up": [{"id": r[2], "specificity": r[0], "priority": r[1]} for r in ranked[1:4]]}


def near_misses(reg, obs, limit=3):
    """Entries that fail only on measured features: the seed for writing a new entry.

    A near miss says "this is a flash, but its zoom/rotation is outside what flash_punch allows" -
    which is exactly the measurement a human needs to widen a range or add an effect.
    """
    obs = obs or {}
    out = []
    for name in effect_ids(reg):
        m = (reg["effects"][name].get("match") or {})
        checks, failed = _checks(m, obs)
        if not failed or any(f in HARD for f in failed):
            continue
        out.append({"id": name, "failed": failed,
                    "detail": [c for c in checks if not c["ok"]]})
    out.sort(key=lambda r: (len(r["failed"]), r["id"]))
    return out[:limit]


# ---------------------------------------------------------------- expansion
def _anchor_frame(ctx):
    anchor = ctx.get("anchor") or "cut"
    return {"start": ctx.get("start"), "cut": ctx.get("cut"), "end": ctx.get("end")}.get(anchor, ctx.get("cut"))


def _instant(spec, ctx, fps):
    """Resolve an `at` spec to seconds. Anything outside the timeline is clamped, not fatal."""
    base = _anchor_frame(ctx)
    if base is None:
        raise ValueError("expand(): context needs start/cut/end frames")
    if spec is None or spec == "anchor":
        frame = base
    elif spec in ("start", "cut", "end"):
        frame = ctx.get(spec)
        if frame is None:
            raise ValueError(f"expand(): context has no '{spec}'")
    elif isinstance(spec, dict) and "ms" in spec:
        frame = base + float(spec["ms"]) * fps / 1000.0
    else:
        raise ValueError(f"expand(): bad 'at' spec {spec!r}")
    t = frame / fps
    total = ctx.get("total")
    if total is not None:
        t = min(max(t, 0.0), total / fps)
    return max(t, 0.0)


def expand(eid, entry, ctx):
    """Concrete primitives for one timeline use of an effect.

    `ctx` = {start, cut, end, anchor, fps, direction, total}. Times are seconds; the returned
    transition/anchor/dur_ms are what the plan should use when the timeline does not override them.
    """
    layers = entry.get("layers") or {}
    tr = layers.get("transition") or {}
    tim = layers.get("timing") or {}
    fps = float(ctx["fps"])
    anchor = tim.get("anchor") or ctx.get("anchor") or "cut"
    local = dict(ctx, anchor=anchor)
    out = {"capability": eid, "anchor": anchor, "dur_ms": tim.get("dur_ms"),
           "strength": tr.get("strength")}
    fx, sfx = [], []
    for spec in layers.get("fx") or []:
        t = _instant(spec.get("at"), local, fps)
        item = {"type": spec["type"], "trig": [t], "amount": float(spec.get("amount", 0.05)),
                "decay": float(spec.get("decay", 8.0)), "capability": eid}
        fx.append(item)
    for spec in layers.get("sfx") or []:
        t = _instant(spec.get("at"), local, fps)
        d = spec.get("dur_ms")
        item = {"type": spec["type"], "t": t, "d": (float(d) / 1000.0) if d else None,
                "gain_db": float(spec.get("gain_db", -6)), "capability": eid}
        sfx.append(item)
    out["fx"], out["sfx"] = fx, sfx
    return out


def to_timeline(eid, entry, ctx, after=None):
    """A pasteable timeline fragment for this effect at this instant.

    Absolute `at` times (seconds) plus `anchor_offset_ms` on each fx/sfx, so the fragment is
    valid JSON that can be retargeted to another beat instead of silently keeping stale times.
    """
    po = expand(eid, entry, ctx)
    fps = float(ctx["fps"])
    af = _anchor_frame(dict(ctx, anchor=po["anchor"]))
    tr = entry["layers"]["transition"]
    typ = base_type(entry, ctx.get("direction"))
    row = {"type": typ, "anchor": po["anchor"]}
    if after is not None:
        row["after"] = after
    if tr.get("strength") is not None:
        row["strength"] = tr["strength"]
    if po["dur_ms"]:
        row["dur"] = {"t": round(po["dur_ms"] / 1000.0, 4)}
    frag = {"transitions": [row], "fx": [], "sfx": []}
    for it in po["fx"]:
        frag["fx"].append({"type": it["type"], "at": [{"t": round(it["trig"][0], 3)}],
                           "amount": it["amount"], "decay": it["decay"],
                           "anchor_offset_ms": round((it["trig"][0] - af / fps) * 1000.0, 1)})
    for it in po["sfx"]:
        row2 = {"type": it["type"], "at": {"t": round(it["t"], 3)}, "gain_db": it["gain_db"],
                "anchor_offset_ms": round((it["t"] - af / fps) * 1000.0, 1)}
        if it["d"]:
            row2["dur"] = {"t": round(it["d"], 3)}
        frag["sfx"].append(row2)
    return frag


# ---------------------------------------------------------------- generated doc
def render_markdown(reg, transitions, fx_types, sfx_types, anchors):
    """Deterministic documentation of the registry. Regenerate with tools/capabilities.py --doc."""
    effects = reg.get("effects") or {}
    L = ["<!-- GENERATED by `python tools/capabilities.py --doc --write`. Do not edit by hand. -->",
         "",
         "# Capability registry (generated)",
         "",
         "Effects the built-in transition vocabulary cannot name, expressed as a composition of",
         "primitives that already render. A registry id is valid anywhere a transition type is:",
         "",
         "```json",
         '{"after": "c03", "type": "whip_whoosh", "direction": "right", "dur": {"t": 0.4}}',
         "```",
         "",
         "The plan expands it into the base transition plus its `fx`/`sfx`, and carries the id as",
         "`capability` so validation and review can name what was actually authored. `dur_ms` in a",
         "registry entry is only a default: an explicit `dur` (and `anchor`, and `strength`) in the",
         "timeline always wins. An effect whose base is templated (`{direction}`) requires",
         "`direction` in the timeline entry. A base of `cut` means \"hard cut plus fx/sfx on the",
         "boundary\": it needs at least one layer, has no transition window, and rejects `dur_ms`.",
         "",
         f"{len(effects)} effect(s). Built-in vocabulary: {len(transitions)} transitions, "
         f"{len(fx_types)} fx, {len(sfx_types)} sfx, anchors {list(anchors)}.",
         ""]
    for name in sorted(effects):
        e = effects[name]
        layers = e.get("layers") or {}
        tr = layers.get("transition") or {}
        tim = layers.get("timing") or {}
        m = e.get("match") or {}
        L.append(f"## `{name}` — {e.get('label') or name}")
        L.append("")
        L.append("| layer | value |")
        L.append("|---|---|")
        L.append(f"| transition | `{tr.get('type')}`"
                 + (f", strength {tr['strength']}" if tr.get("strength") is not None else "") + " |")
        d = tim.get("dur_ms")
        L.append(f"| timing | anchor `{tim.get('anchor') or 'type default'}`, "
                 + (f"dur {d} ms by default" if d else "duration from the timeline") + " |")
        for it in layers.get("fx") or []:
            L.append(f"| fx | `{it['type']}` at {_fmt_at(it.get('at'))}"
                     + (f", amount {it['amount']}" if "amount" in it else "")
                     + (f", decay {it['decay']}" if "decay" in it else "") + " |")
        for it in layers.get("sfx") or []:
            L.append(f"| sfx | `{it['type']}` at {_fmt_at(it.get('at'))}"
                     + (f", {it['gain_db']} dB" if "gain_db" in it else "")
                     + (f", {it['dur_ms']} ms" if "dur_ms" in it else "") + " |")
        L.append("")
        sel = []
        if m.get("kind"):
            sel.append("kind " + "|".join(f"`{k}`" for k in m["kind"]))
        if m.get("direction"):
            sel.append("direction " + "|".join(f"`{d}`" for d in m["direction"]))
        if m.get("dur_ms"):
            sel.append(f"duration {m['dur_ms'][0]}–{m['dur_ms'][1]} ms")
        if m.get("min_confidence") is not None:
            sel.append(f"confidence ≥ {m['min_confidence']}")
        for k, r in (m.get("features") or {}).items():
            sel.append(f"`{k}` {r[0]}–{r[1]}")
        L.append("Matches a measured transition when: " + ("; ".join(sel) if sel else "always") + ".")
        if e.get("notes"):
            L.append("")
            L.append(e["notes"])
        ev = e.get("evidence") or {}
        if ev:
            L.append("")
            L.append("Evidence: " + ", ".join(f"{k} `{v}`" for k, v in sorted(ev.items())) + ".")
        L.append("")
    L += ["## Adding an effect", "",
          "1. Read `unmapped[]` / `transitions[].effect.runner_up` in `analysis/reference.json`.",
          "2. Add an entry to `capabilities.json` (or `projects/<name>/capabilities.json` to try it",
          "   locally - a project file overrides the global registry by id).",
          "3. `python tools/capabilities.py --check` then `--doc --write`.",
          "4. `python tests/capability_registry.py` (it also asserts this file is in sync).", ""]
    return "\n".join(L)


def _fmt_at(spec):
    if spec is None or spec == "anchor":
        return "the anchor"
    if isinstance(spec, dict):
        return f"anchor{spec['ms']:+g} ms"
    return f"the {spec}"


def doc_text(reg, transitions, fx_types, sfx_types, anchors):
    return render_markdown(reg, transitions, fx_types, sfx_types, anchors)


def doc_in_sync(reg, transitions, fx_types, sfx_types, anchors, path=None):
    """(in_sync, expected_text) for the generated doc on disk."""
    want = doc_text(reg, transitions, fx_types, sfx_types, anchors)
    p = Path(path) if path else KIT / DOC_PATH
    have = p.read_text(encoding="utf-8") if p.exists() else None
    return have == want, want
