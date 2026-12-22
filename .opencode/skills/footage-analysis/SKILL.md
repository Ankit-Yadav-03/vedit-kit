---
name: footage-analysis
description: Interpret footage_index output (scenes, sharpness, motion, shake, motion peaks, contact sheets) to choose usable segments and velocity-ramp pivot points. Use after indexing raw clips and before writing a timeline.
---

# Footage analysis

Run `python tools/footage_index.py <clip> ...` (re-run to add clips). It copies originals to `sources/` (never modify them), writes proxies, and `analysis/footage.json`.

Source `<id>`s are the sanitized filename stem (spaces become `_`). If two files share a stem but differ in content, the second gets a `_<sha256-prefix>` suffix (e.g. `clipA_3f9c21`); re-indexing the same file reuses its id. Use the id exactly as it appears in `footage.json` / contact-sheet names.

## Read the output in this order
1. **View each `analysis/contact_sheets/<id>.jpg`.** Metrics cannot tell you the subject, action or composition. Write one line per clip: what happens, where, orientation (horizontal clips need `focus` for 9:16).
2. `footage.json` -> `sources.<id>.scenes[]`: `start,end,dur,sharp,motion,luma,jitter,motion_peaks,usable,issues`.
   - `usable:false` + `issues` (`soft`,`shaky`,`dark`,`blown_out`,`too_short`) = avoid unless the user asked for it.
   - `motion_peaks` = times of strongest frame-to-frame change: use them as the **fast** side of a velocity ramp or as the hit moment on a beat.
   - `sharp` is relative (compare across clips, not absolute); `jitter` high = handheld shake.
3. Pick segments: need `src_in` + consumed source length inside one scene (a source range crossing a scene cut shows as an unplanned jump; the validator warns).

## Selection heuristics
- Prefer high-`sharp`, low-`jitter` segments with a clear peak for hero shots; use soft/shaky ones only for 0.3 s flashes.
- Slow motion needs source fps >= 50 or accept interpolation artefacts (`interp:"flow"`).
- Check `warnings` per source (VFR, HDR, codec). HDR sources look washed out: tell the user.
- Keep a shot list (clip id, src_in, why) before authoring. Do not use a segment twice unless deliberate.
