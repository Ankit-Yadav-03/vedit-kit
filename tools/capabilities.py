"""Inspect, validate and document the capability registry.

usage:
  capabilities.py --check                 validate the registry (and that the generated doc is in sync)
  capabilities.py --list                  print every effect with its layers
  capabilities.py --doc [--write]         print the generated skill doc, or write it
  capabilities.py --promote <id>          copy a project-local effect into the global registry
common: --project <name|path>
"""
import argparse
from pathlib import Path

import _capabilities
from _common import KIT, add_project_arg, emit, get_project, load_json, log
from _timeline import ANCHORS, FX_TYPES, SFX_TYPES, TRANSITIONS


def _vocab():
    return TRANSITIONS, FX_TYPES, SFX_TYPES, ANCHORS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="validate the registry and the generated doc")
    ap.add_argument("--list", action="store_true", help="print every effect")
    ap.add_argument("--doc", action="store_true", help="print the generated doc")
    ap.add_argument("--write", action="store_true", help="with --doc: write the generated doc to disk")
    ap.add_argument("--promote", metavar="ID", help="copy a project-local effect into the global registry")
    add_project_arg(ap)
    a = ap.parse_args()
    if not any((a.check, a.list, a.doc, a.promote)):
        ap.error("nothing to do: pass --check, --list, --doc or --promote")

    project_root = None
    if a.promote:
        project_root = get_project(a.project).root
    elif a.project:
        project_root = get_project(a.project).root
    reg = _capabilities.load(project_root)
    transitions, fx_types, sfx_types, anchors = _vocab()
    errors = _capabilities.validate(reg, transitions, fx_types, sfx_types, anchors)

    if a.promote:
        eid = a.promote
        local_path = Path(project_root) / _capabilities.REGISTRY_NAME
        local = (load_json(local_path, {}) or {}).get("effects") or {}
        if eid not in local:
            emit({"ok": False, "error": f"'{eid}' is not in {local_path}"}, 1)
        global_path = KIT / _capabilities.REGISTRY_NAME
        base = load_json(global_path, {"schema": 1, "effects": {}}) or {"schema": 1, "effects": {}}
        base.setdefault("effects", {})[eid] = local[eid]
        _capabilities.write_registry(global_path, base)
        log(f"promoted '{eid}' from {local_path} to {global_path}")
        log("now run: capabilities.py --check && capabilities.py --doc --write")

    if a.doc:
        if a.write:
            want = _capabilities.doc_text(reg, transitions, fx_types, sfx_types, anchors)
            out = KIT / _capabilities.DOC_PATH
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(want, encoding="utf-8")
            log(f"wrote {out} ({len(want.splitlines())} lines)")
        else:
            print(_capabilities.doc_text(reg, transitions, fx_types, sfx_types, anchors))
            return

    doc_ok = None
    if a.check or a.write:
        ok, _ = _capabilities.doc_in_sync(reg, transitions, fx_types, sfx_types, anchors)
        doc_ok = ok
        if not ok:
            errors.append(f"{_capabilities.DOC_PATH} is out of date: run capabilities.py --doc --write")

    rows = []
    for eid in _capabilities.effect_ids(reg):
        e = reg["effects"][eid]
        lay = e.get("layers") or {}
        rows.append({"id": eid, "label": e.get("label"),
                     "transition": (lay.get("transition") or {}).get("type"),
                     "anchor": (lay.get("timing") or {}).get("anchor"),
                     "dur_ms": (lay.get("timing") or {}).get("dur_ms"),
                     "fx": [x.get("type") for x in lay.get("fx") or []],
                     "sfx": [x.get("type") for x in lay.get("sfx") or []],
                     "priority": (e.get("match") or {}).get("priority", 0)})
    out = {"ok": not errors, "registry": _capabilities.REGISTRY_NAME, "effects": rows,
           "doc_in_sync": doc_ok, "errors": errors,
           "vocabulary": {"transitions": len(transitions), "fx": len(fx_types), "sfx": len(sfx_types)}}
    if not a.check and not a.list and a.write:
        out.pop("effects")          # --doc --write already wrote the file; keep the report short
    emit(out, 0 if not errors else 1)


if __name__ == "__main__":
    main()
