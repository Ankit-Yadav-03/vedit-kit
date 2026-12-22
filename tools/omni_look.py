"""Describe what is in the footage with a local vision model — semantic context, not measurement.

The harness can measure pixels but it cannot tell you *what is in the shot*. `footage_index`
knows sharpness, motion and luma; it does not know that clipB is a product on a table and clipC is
a person walking. That gap is what this fills, using `lfm3-omni` through Ollama.

It is deliberately narrow. The model was measured (tests/omni_probe.py) and is at chance on
naming transitions, wrong on BPM and invents audio events, so nothing here is numeric and nothing
here belongs in `reference.json`, a timeline or a review. Ask it only for what the harness cannot
measure: subject, setting, visible text, people.

    python tools/omni_look.py --project smoke                 # one frame per shot of every source
    python tools/omni_look.py --project smoke --reference     # also the reference edit's shots
    python tools/omni_look.py --project smoke --source clipC --shots 3
    python tools/omni_look.py --project smoke --force --width 512   # faster, but on-screen text is unreadable
    python tools/omni_look.py --project smoke --check         # offline: validate looks.json, no model

Frames are sent at 1024 px wide by default. That is not cosmetic: the same four frames that carry a
burned-in timecode were transcribed 0/4 correct at 512 px and 4/4 at 1024 px (frame counters below
the timecode were still 2/4). At ~5 s per frame either way, the default buys readable text for
almost nothing.

Writes `analysis/looks.json`. Results are cached by the hash of the encoded frame, so a re-run
only describes new frames, and a partial run (one `--source`) keeps the other blocks. `--force`
ignores the cache. `--check` validates an existing file with no network at all. If Ollama is not
reachable the tool says so and exits non-zero; nothing else in the pipeline ever calls it, so it
cannot break an edit.
"""
import argparse
import base64
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import add_project_arg, die, emit, get_project, load_json, log, save_json, sha256  # noqa: E402

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "lfm3-omni"
NOTE = ("Model-generated description (lfm3-omni via Ollama). SEMANTIC CONTEXT ONLY: never use these "
        "fields for transition type, duration, anchor, timing, beat sync or audio - those are measured "
        "in reference.json. The model was measured at chance on transition naming (tests/omni_probe.py) "
        "and its own reports disagree with themselves on frame numbers and durations. text_lines are a "
        "transcription to check against a frame, not a measurement: at the default 1024 px width "
        "burned-in timecodes read correctly but small counters and digits do not (measured 4/4 "
        "timecodes, 2/4 frame counters).")

SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "subjects": {"type": "array", "items": {"type": "string"}},
        "dominant_colors": {"type": "array", "items": {"type": "string"}},
        "text_lines": {"type": "array", "items": {"type": "string"}},
        "style_note": {"type": "string"},
        "contains_people": {"type": "boolean"},
    },
    "required": ["description", "subjects", "dominant_colors", "text_lines"],
}

PROMPT = ("You describe one video frame for a video editor. Report only what is actually visible. "
          "Do not guess place names, brands or people's names, and do not invent timings or numbers. "
          "If the frame is a graphic, test pattern or abstract image, say that plainly. Fill every "
          "field of the JSON object: description (one or two sentences that also say where or "
          "against what background the scene happens), subjects (the two or three main things in "
          "frame), dominant_colors (the main colours), text_lines (every on-screen caption or title "
          "exactly as written, one line per text block, copied verbatim; an empty list if there is "
          "no text), style_note (one sentence on typography, lighting and look, e.g. bloom around a "
          "light, vignette, motion blur, grade), contains_people (true/false).")

PROMPT_FRAGMENTS = ("one or two sentences", "copied verbatim", "use an empty list", "style_note:",
                    "dominant_colors:")


def clean_text(s, limit=400):
    """Drop an echoed instruction block. The 1.7B model sometimes starts its answer by repeating
    the prompt; that text is not a description and must not reach looks.json."""
    s = (s or "").strip()
    if any(f in s.lower() for f in PROMPT_FRAGMENTS):
        i = s.lower().rfind("description:")
        if i >= 0:
            s = s[i + len("description:"):].strip()
    return s[:limit]


# ---------------------------------------------------------------- model
def show(host, model):
    req = urllib.request.Request(f"{host}/api/show", data=json.dumps({"model": model}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as f:
        return json.loads(f.read())


def describe(host, model, png):
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps({
            "model": model, "stream": False, "format": SCHEMA,
            "options": {"temperature": 0},
            "messages": [{"role": "system", "content": PROMPT},
                         {"role": "user", "content": "Describe this frame.",
                          "images": [base64.b64encode(png).decode()]}],
        }).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as f:
        body = json.loads(f.read())
    raw = (body.get("message") or {}).get("content", "")
    try:
        obs = json.loads(raw)
    except ValueError:
        return {"description": clean_text(raw), "parse_error": True}
    if not isinstance(obs, dict):
        return {"description": clean_text(raw), "parse_error": True}
    row = {k: tidy(k, obs.get(k)) for k in SCHEMA["properties"]}
    if not isinstance(row.get("description"), str):
        row["description"] = ""
    row["description"] = clean_text(row["description"])
    for k in ("subjects", "dominant_colors", "text_lines"):
        if not isinstance(row.get(k), list):
            row[k] = []
    if isinstance(row.get("style_note"), str):
        row["style_note"] = clean_text(row["style_note"], 240)
    return row


FIELDS = ("t", "frame", "hash", "description", "subjects", "dominant_colors", "text_lines",
          "style_note", "contains_people", "parse_error")


def keep(row):
    """Rows only carry the fields the schema declares, so a schema change cannot leave stale keys."""
    return {k: row[k] for k in FIELDS if k in row}


def _uniq(seq):
    out = []
    for v in seq:
        v = (v or "").strip()
        if v and v.lower() not in {o.lower() for o in out}:
            out.append(v)
    return out


def summarise(rows, start, dur):
    """Per-shot rollup of the sampled frames. Still prose/text only - no timing, no numbers."""
    if not rows:
        return None
    desc = max((r.get("description") or "" for r in rows), key=len, default="")
    return {
        "start": round(float(start), 3),
        "dur": round(float(dur), 3),
        "frames": [r.get("frame") for r in rows],
        "description": desc,
        "subjects": _uniq([s for r in rows for s in (r.get("subjects") or [])]),
        "dominant_colors": _uniq([c for r in rows for c in (r.get("dominant_colors") or [])]),
        "text_lines": _uniq([t for r in rows for t in (r.get("text_lines") or [])]),
        "style_note": max((r.get("style_note") or "" for r in rows), key=len, default=""),
        "contains_people": any(r.get("contains_people") for r in rows) if any(
            "contains_people" in r for r in rows) else None,
    }


def tidy(key, v):
    """The model sometimes packs a whole list into one comma-joined string despite the schema.

    Only array fields are split; prose fields must keep their commas.
    """
    if SCHEMA["properties"].get(key, {}).get("type") != "array":
        return v
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list):
        return v
    out = []
    for item in v:
        if isinstance(item, str):
            parts = [p.strip(" .;") for p in item.split(",")]
            out += [p for p in parts if p]
        elif item is not None:
            out.append(item)
    return out


# ---------------------------------------------------------------- frames
def grab(path, t, width):
    """One frame at time t, encoded to PNG at the given width. Returns (frame_index, png_bytes)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = max(0, int(round(t * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, fr = cap.read()
    cap.release()
    if not ok:
        return None
    h = max(2, int(round(fr.shape[0] * width / fr.shape[1])))
    ok, buf = cv2.imencode(".png", cv2.resize(fr, (width, h), interpolation=cv2.INTER_AREA))
    if not ok:
        return None
    return idx, buf.tobytes()


BANNED = ("brightness", "motion_blur", "luma", "sharp", "confidence", "bpm", "transition")


def check(path):
    """Offline shape check: no model, no network. Exits 1 when a row is malformed."""
    data = load_json(path)
    if not data:
        die(f"{path} missing; run omni_look.py --project <p> first")
    rows = []
    if isinstance(data.get("sources"), dict):
        rows += [r for b in data["sources"].values() for r in b.get("shots") or []]
    if isinstance(data.get("reference"), dict):
        rows += data["reference"].get("shots") or []
    if not rows:
        die(f"{path} has no described shots")
    if not data.get("_note"):
        log("  warning: no _note field; this file may not have been written by omni_look.py")

    problems = []
    for r in rows:
        where = f"f{r.get('frame')}@{r.get('t')}"
        for k in ("description", "subjects", "dominant_colors", "text_lines"):
            if k not in r:
                problems.append(f"{where}: missing {k}")
        if not isinstance(r.get("description"), str):
            problems.append(f"{where}: description is not a string")
        for k in ("subjects", "dominant_colors", "text_lines"):
            if k in r and not isinstance(r[k], list):
                problems.append(f"{where}: {k} is {type(r[k]).__name__}, not a list")
        if "style_note" in r and not isinstance(r["style_note"], str):
            problems.append(f"{where}: style_note is not a string")
        for k in r:
            if any(k.startswith(b) for b in BANNED):
                problems.append(f"{where}: measurement field {k!r} leaked into looks.json")

    if problems:
        for p in problems:
            log(f"  {p}")
        die(f"{len(problems)} problem(s) in {path}")
    emit({"ok": True, "file": str(path.relative_to(path.parents[1])), "rows": len(rows),
          "fields": sorted({k for r in rows for k in r}),
          "note": "descriptions only; nothing numeric, nothing authoritative"})


def main():
    ap = argparse.ArgumentParser(description="Describe frames with a local vision model (semantic context only).")
    add_project_arg(ap)
    ap.add_argument("--source", action="append", help="source id to describe (repeatable; default: all)")
    ap.add_argument("--reference", action="store_true", help="also describe the reference edit's shots")
    ap.add_argument("--shots", type=int, default=2, help="samples per shot (default 2)")
    ap.add_argument("--width", type=int, default=1024,
                    help="frame width sent to the model (default 1024: on-screen text is unreadable at 512, "
                         "measured 0/4 timecodes right at 512 vs 4/4 at 1024, for ~5 s/frame either way)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--force", action="store_true", help="ignore cached descriptions")
    ap.add_argument("--check", action="store_true", help="validate the existing looks.json offline (no model call)")
    a = ap.parse_args()

    if a.check:
        check(get_project(a.project).p("analysis", "looks.json"))
        return

    host = a.host.rstrip("/")
    try:
        info = show(host, a.model)
    except urllib.error.HTTPError as e:
        die(f"model {a.model!r} not available at {host} (HTTP {e.code}); run `ollama pull {a.model}`")
    except (urllib.error.URLError, OSError) as e:
        die(f"ollama not reachable at {host}: {e}")

    proj = get_project(a.project)
    foot = load_json(proj.p("analysis", "footage.json"))
    if not foot:
        die("analysis/footage.json missing; run footage_index.py first")
    ref = load_json(proj.p("analysis", "reference.json")) if a.reference else None
    if a.reference and not ref:
        die("--reference needs analysis/reference.json; run reference_analyze.py first")

    path = proj.p("analysis", "looks.json")
    old = load_json(path, default={}) or {}
    cache = {}
    prev = []
    if isinstance(old.get("sources"), dict):
        prev += list(old["sources"].values())
    if isinstance(old.get("reference"), dict):
        prev.append(old["reference"])
    for block in prev:
        for row in block.get("shots") or []:
            if row.get("hash"):
                cache[row["hash"]] = row

    out = {"_note": NOTE, "model": a.model, "created": int(time.time()), "width": a.width,
           "sources": {k: v for k, v in (old.get("sources") or {}).items()}}
    if a.reference or isinstance(old.get("reference"), dict):
        out["reference"] = old.get("reference") or {"shots": []}

    wanted = a.source or list(foot.get("sources", {}))
    unknown = [s for s in wanted if s not in foot.get("sources", {})]
    if unknown:
        die(f"unknown source(s): {', '.join(unknown)}")

    described = skipped = failed = 0
    t0 = time.time()

    def run_block(block_id, src_path, scenes, dst, dst_summary):
        nonlocal described, skipped, failed
        for s in scenes or []:
            start, dur = float(s.get("start", 0.0)), float(s.get("dur", 0.0))
            if dur <= 0:
                continue
            rows = []
            for k in range(max(1, a.shots)):
                t = round(start + dur * (k + 0.5) / max(1, a.shots), 3)
                got = grab(src_path, t, a.width)
                if not got:
                    failed += 1
                    log(f"  {block_id}@{t}s: frame unreadable")
                    continue
                idx, png = got
                h = hashlib.sha256(png).hexdigest()[:16]
                if not a.force and h in cache and all(
                        k in cache[h] for k in ("description", "subjects", "dominant_colors", "text_lines")):
                    row = {**cache[h], "t": t, "frame": idx, "hash": h}
                    skipped += 1
                else:
                    try:
                        obs = describe(host, a.model, png)
                    except (urllib.error.URLError, OSError) as e:
                        failed += 1
                        log(f"  {block_id}@{t}s: {e}")
                        continue
                    row = {"t": t, "frame": idx, "hash": h, **obs}
                    described += 1
                row = keep(row)
                dst.append(row)
                rows.append(row)
                log(f"  {block_id}@{t}s f{idx}: {str(row.get('description', ''))[:70]}"
                    + (f" | text: {row['text_lines']}" if row.get("text_lines") else ""))
            summ = summarise(rows, start, dur)
            if summ:
                dst_summary.append(summ)

    for sid in wanted:
        src = foot["sources"][sid]
        src_path = proj.p(src.get("render_source") or src["path"])
        if not src_path.exists():
            log(f"  {sid}: missing {src_path}, skipped")
            failed += 1
            continue
        block = {"path": src["path"], "sha256": src.get("sha256"), "shots": [], "summary": []}
        run_block(sid, src_path, src.get("scenes") or [], block["shots"], block["summary"])
        out["sources"][sid] = block

    if a.reference:
        src = ref.get("source")
        rel = src if isinstance(src, str) else (src or {}).get("path") or ""
        ref_path = proj.p(rel)
        if not rel or not ref_path.exists():
            die("reference source file is missing; re-run reference_analyze.py")
        shots = [{"start": s["start"], "dur": s["dur"]} for s in ref.get("shots") or []]
        out["reference"] = {"shots": [], "summary": [], "path": rel}
        run_block("reference", ref_path, shots, out["reference"]["shots"], out["reference"]["summary"])

    save_json(path, out)
    shots = [s for b in list(out["sources"].values()) + ([out["reference"]] if "reference" in out else [])
             for s in b.get("summary") or []]
    emit({"ok": True, "file": str(path.relative_to(proj.root)), "model": a.model,
          "described": described, "cached": skipped, "failed": failed,
          "shots": len(shots), "shots_with_text": sum(1 for s in shots if s.get("text_lines")),
          "seconds": round(time.time() - t0, 1), "note": NOTE})


if __name__ == "__main__":
    main()
