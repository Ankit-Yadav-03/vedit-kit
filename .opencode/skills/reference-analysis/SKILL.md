---
name: reference-analysis
description: Turn a reference edit into a measurable style spec (pacing, beat sync, transitions with real durations and anchors, camera motion, audio events, ramp candidates, colour/grade) and map it onto the user's own footage. Use when the user supplies a reference video.
---

# Reference analysis

`python tools/reference_analyze.py <reference.mp4>` -> `analysis/reference.json` + two sheets. **View `reference_overview.jpg` (typography, framing, grade) and `reference_cuts.jpg` (five tiles per transition).**

## What a transition record actually contains

A transition is a **window**, not a frame. Each entry in `transitions.list` has:

| field | meaning |
|---|---|
| `start`, `end`, `t` | window start, window end (exclusive), and the perceptual **cut** (midpoint of the change path; luma extremum for flash/dip) |
| `dur_frames`, `dur_s` | the real length of the effect, measured |
| `kind`, `type`, `direction` | e.g. `whip` / `whip_left` / `left`; `type` is the name you put in a timeline |
| `confidence`, `params`, `features` | why it was labelled that way (blur ratio, pan speed, dip depth, block ratio...) |
| `anchor_evidence.anchor` | which point sits on a beat: `cut`, `start` or `end` |
| `anchor_evidence.ambiguous` | true when the offsets could not decide (an effect exactly one beat long has both edges on beats); the type's default was used |
| `anchor_time`, `beat_offset_ms` | the instant the edit lands, and its offset to the nearest beat |
| `effect` | the registry effect that matched a measured signature (`id`, `checks`, `runner_up`), with a paste-ready `timeline` fragment — or `null` when the built-in type is enough |
| `audio.events` | `impact`, `whoosh`, `riser`, `duck`, `mute`, `gap` at that cut |

`reference_cuts.jpg` shows `pre / start / cut / end / post` for each transition, with the anchor tile marked `*`. For an end-anchored whip the `cut` tile is mid-blur and `end` is already the new shot: that is correct, not a bug.

## What is measured vs guessed
| Measured (reliable) | Heuristic (verify on sheet) | Not recoverable |
|---|---|---|
| shot lengths, cuts/min, pacing trend | direction of a whip/push when `confidence < 0.6` | exact fonts, LUTs, easing curves |
| cut offset to beat, shot length in beats | speed-ramp candidates (motion != speed) | motion-blur method, plugins |
| transition duration, flash/dip/flash-cut | `glitch`/`pixelate`/`iris` labels (rarer, lower confidence) | text content (read it off the sheet) |
| zoom/pan/shake per shot, palette, contrast, saturation | suggested grade | audio samples (see below) |
| whoosh/impact/riser/duck/mute per cut (+ confidence) | the exact synth used for them | |

A local vision/audio model is **not** a measurement source here. `tests/omni_probe.py` measured
`lfm3-omni` (1.7B) at chance on transition naming, wrong on BPM, and inventing audio events; its
"audio out" is text-to-speech. Never copy a transition type, time or audio event from a model
answer into `reference.json` or a timeline — use the numbers in `reference.json`, and if you need a
second opinion, look at `reference_cuts.jpg`.

`tools/omni_look.py --project <p> --reference` is the one sanctioned use: it asks the same model
for prose about content (subject, setting, colours, on-screen text copied verbatim) and writes
`analysis/looks.json`. That is context for your own reasoning — e.g. noticing the reference keeps
returning to one subject, or reading a caption to re-type it — and it is still never a measurement:
do not take a transition type, duration, anchor, timing or audio event from it, and check any
`text_lines` entry against the frame before you author it. On-screen text is resolution-bound: the
default 1024 px frame width reads burned-in timecodes correctly (measured 4/4) while 512 px got 0/4,
and small digits were still wrong half the time (2/4) — so treat it as "there is a caption, roughly
this", and re-read the frame for anything you will actually type.

## Mapping to a plan (write this down before authoring)
- `pacing.median_s` / `shot_length_in_beats_median` -> default clip `dur` in beats; `first_half_median_s` vs `second_half_median_s` shows acceleration.
- `beat_sync.within_1_frame_pct` high -> hard beat-locked cuts; low -> the reference is looser, don't over-sync. `suggested_cut_shift_ms` is a systematic bias you may want to cancel.
- **Transitions: copy the type *and* the duration *and* the anchor.**
  - `dur_s` -> `transitions[].dur` (`{"t": ...}`). Do not round every effect to 0.25 s; the measured length is the point.
  - `anchor_evidence.anchor` -> `transitions[].anchor`. `end` means the effect finishes on the beat (the new shot is fully up when the beat hits), which is how whips/pushes/slides usually read. If you omit `anchor`, whip/push/slide default to `end` and everything else to `cut`.
  - Mapping: `cut`->`cut`, `dissolve`->`dissolve`, `blur_dissolve`->`blur_dissolve`, `dip_black`->`dip_black`, `flash`->`flash`, `whip_<dir>`->`whip_<dir>`, `push_<dir>`/`slide_<dir>`/`wipe_<dir>` likewise, `zoom_in`/`zoom_out`, `spin`, `glitch`, `pixelate`, `iris`, `radial_wipe`. Confirm on the sheet first.
- `camera.shot_counts` push_in share -> use `zoom` keys; shaky -> `shake` fx on beats.
- `speed_ramp_candidates[].shape` -> `speed` keys (slow_then_fast etc.) at similar relative positions.
- `audio_style` -> sound design density: `whoosh_pct`, `impact_pct`, `riser_pct`, `duck_pct`, `median_duck_db`, `median_riser_lead_beats`. Put `sfx` on the same beats with the same lead time. `cuts_measurable_pct` low means the track has no continuous bed, so duck/gap could not be judged — that is a limitation, not a finding.
- `effect` is the capability registry's answer: `id` is a name you can put in `transitions[].type` (see `timeline-authoring/CAPABILITIES.md`), `checks` says exactly which measured constraints it satisfied, and `timeline` is a paste-ready fragment that already carries the measured duration. Prefer it when the built-in type plus its usual sound design is what the reference does; use the plain `type` when you want just the visual. `effect.anchor_conflict` means the reference measured a different anchor than the effect is defined on — trust the measurement, not the fragment, and say so.
- `capabilities` summarises the registry (`effects`, `matched`, `unmatched`, `errors`). Non-empty `errors` means `capabilities.json` is broken: run `python tools/capabilities.py --check` before trusting any suggestion.
- `unmapped[]` lists transitions whose measured signature has no vocabulary entry (or confidence < 0.4). Each row carries `signature`, `features` and `candidates` (near misses: the entries that failed only on a feature range). Either approximate with the closest built-in type and say so, add a registry entry (below), or leave it out. Never invent a type name: `timeline_validate.py` will reject it.
- **Teaching the harness an effect.** When the reference does something the vocabulary cannot name, add an entry to `capabilities.json` (or `projects/<name>/capabilities.json` to try it locally, which overrides the global registry by id), then `python tools/capabilities.py --check` and `--doc --write`. An entry is a composition: one base transition + `timing` + `fx[]` + `sfx[]`, plus a `match` block over measured `kind`, `direction`, `dur_ms` and `features`. It cannot invent a new primitive. `unmapped[].candidates` is exactly the measurement needed to widen a range or add an entry.
- `colour.suggested_grade` -> start values for `grade`; then compare your preview sheet to the reference sheet and adjust. Palette hexes -> `gradient_map` stops if the look is duotone-ish.
- Reproduce the **language** (rhythm, ramp placement, transition vocabulary, sound design), not the pixels. Footage that doesn't suit a technique should not receive it.

## Fidelity check
`render_review.py` compares the rendered preview to `reference.json` (`reference_comparison`) and reports `transition_timing` with the same `pre/start/cut/end/post` sampling as `reference_cuts.jpg`, so the two sheets can be read tile-for-tile. Flagged rows mean the preview drifts from the reference by more than the tolerance. It does **not** compare transition *look*, ramps, text or hue: judge those by viewing the sheets, and say plainly which parts of the reference could not be reproduced.
