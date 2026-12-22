---
name: timeline-authoring
description: Schema and recipes for writing timeline JSON for the vedit renderer: beat-anchored clips, velocity ramps, zooms, transitions, beat fx, colour grading and gradient maps, text animation, audio sound design. Use whenever creating or editing a timeline.
---

# Timeline authoring

File: `timeline/vNNN.json`. Full working example: `examples/timeline.example.json`. Validate with `timeline_validate.py` (prints resolved cut table + beat offsets). Clips **tile** the timeline (no gaps/overlaps); first clip starts at 0.

## Time specs
Absolute: `{"t":sec}` `{"beat":n}` `{"bar":n}` `{"mark":"drop"}` (+ `"plus":sec`). Duration: `{"beats":n}` `{"bars":n}` `{"t":sec}`. Set `"music":{"offset":{"beat":K}}` so t=0 is on a beat (see `music-analysis`). Always prefer beats to seconds.

## Top level
`output{width,height,fps}` (default 1080x1920@30) · `music{offset,gain_db,fade_in,fade_out,lowpass[],duck[],loudness_lufs}` · `motion_blur{samples,shutter}` (default 4 / 0.5; blur is applied only on frames with fast speed or animated camera) · `clips[]` · `transitions[]` · `fx[]` · `grade` · `grade_keys[]` · `text[]` · `sfx[]`.

## Clip
`{"id","src":<source id>,"src_in":sec,"dur":{...},"speed","interp","zoom","pan","rot","focus","grade","audio"}`
- `speed`: number, or keys `[{"p":0..1,"v":mult,"ease"?}]` over the clip's timeline progress. `ease` on a key shapes the segment **ending** at that key. Source consumed = integral of speed; validator reports `src_range`; it must stay inside the source and inside one scene. `speed_fit:true` + `src_out` rescales the curve to consume exactly `src_in..src_out`. Negative speed plays the source backwards: one constant value, `interp` `nearest`/`blend` only (`flow` is rejected), no `speed_fit`, and the range must not reach before source time 0. Reverse seeks every frame, so it renders slowly.
- `interp` (slow-mo quality): `nearest` (judders), `blend` (default, ghosts <0.5x), `flow` (optical-flow, best, slowest; use for any ramp below ~0.5x).
- `audio: {gain_db}` keeps the clip's own sync sound (`atempo` follows a constant speed, `areverse` a reverse clip). Constant speed only: speed keyframes with audio are an error, because the mixer cannot keep sync. A source with no audio stream is skipped with a warning.
- `interp` (slow-mo quality): `nearest` (judders), `blend` (default, ghosts <0.5x), `flow` (optical-flow, best, slowest; use for any ramp below ~0.5x).
- `zoom [{"p","s","ease"}]` s>=1 · `pan [{"p","x","y"}]` fraction of frame · `rot [{"p","deg"}]` · `focus [x,y]` (0-1 source point kept centred; use to reframe 16:9 -> 9:16) or keys `[{"p","x","y"}]`.
- Eases: linear, in/out/in_out_quad, in/out/in_out_cubic, in_expo, out_expo, in_out_sine, out_back.

## Transitions (anchor decides where the effect sits on the cut)
`{"after":"<clip id>","type","dur":{"beats":0.5},"anchor":"cut|start|end","strength":1.0,"sfx":"whoosh"}`. Dur <= shorter neighbouring clip; neighbouring windows must not overlap.

`anchor` is the point of the effect that lands on the cut (and therefore on the beat):

| anchor | the effect... | use for | progress at the cut |
|---|---|---|---|
| `cut` (default most types) | is centred on the cut | dissolve, blur_dissolve, dip_black, flash, zoom, glitch, spin, pixelate, iris, radial_wipe, wipe_* | ~50% |
| `end` (default `whip_*` `push_*` `slide_*`) | finishes on the cut: the new shot is fully up when the beat hits | whips, pushes, slides - anything that "arrives" | 100% |
| `start` | begins on the cut: the motion starts on the beat and resolves after it | rare; a reveal that should be triggered by the hit | 0% |

Why it matters: a 0.5-beat (8-frame) effect centred on a beat starts 133 ms *before* it and is only 56% done when the beat lands, which reads as a late, soft cut. An `end`-anchored effect spends its whole length leading into the beat and lands crisp. Copy the anchor from `reference.json` (`anchor_evidence.anchor`) when a reference exists.

`end` and `start` are unbalanced: an `end`-anchored effect samples the incoming clip *before* its `src_in` for the full duration, and a `start`-anchored one samples the outgoing clip past `src_out`. Missing handle silently freezes a frame, so `timeline_validate.py` warns "those frames will be frozen" - move `src_in`/`src_out` to give handle, or shorten the effect. `cut` needs only half as much on each side.

0.25-0.5 beat for energy. Use at most ~3 types per edit.
| family | types | notes |
|---|---|---|
| plain / calm | `cut` `dissolve` `blur_dissolve` `dip_black` | dissolves only in calm sections; strength = blur / dip depth |
| directional (suffix `_left` `_right` `_up` `_down`; B arrives from the opposite side) | `whip_*` (push + motion blur) `push_*` (push, no blur) `slide_*` (B covers A) `wipe_*` (soft linear wipe; strength = feather) | match the direction to subject motion |
| shape | `radial_wipe` (clock sweep) `iris` (circle opens from centre) | clean, graphic |
| energy | `zoom_in` `zoom_out` (edges mirror-tile) `spin` `shake_cut` `glitch` `pixelate` `flash` | save flash/glitch/shake_cut for the drop; strength scales intensity |
`python tests/transition_gallery.py` renders every transition to `projects/gallery/renders/gallery.jpg` to see them.

## Registry effects (named compositions)
`capabilities.json` names effects the built-in set cannot express, as a composition of a base transition plus `fx`/`sfx` timed to the anchor. A registry id goes exactly where `type` goes:

```json
{"after": "c03", "type": "whip_whoosh", "direction": "right", "dur": {"beats": 0.5}}
```

- `whip_whoosh` / `push_whoosh` require `direction` (`left|right|up|down`): their base is `whip_<dir>` / `push_<dir>`. Every other id is direction-free.
- `dur`, `anchor` and `strength` in the timeline always win over the entry's defaults.
- `timeline_validate.py` and `render_review.py` report the id as `capability`, so the review says "whip_whoosh", not just "whip_right".
- Full table, with the measured signature each entry matches: `CAPABILITIES.md` in this folder. It is **generated** - never edit it by hand.
- `python tools/capabilities.py --check` validates the registry (and that the doc is in sync); `--list` prints ids; `--doc --write` regenerates the doc.
- An effect is only a *composition*: if the base transition and the `fx`/`sfx` types do not already exist, it cannot be registered. A base of `cut` is allowed when the entry also has at least one `fx`/`sfx` layer (hard cut + pulse + impact as one id); it has no transition window, so `timing.dur_ms` on it is an error. Duck/gap/mute are mixer-level, not layer types.

## Beat fx
`{"type":"zoom_pulse|flash|shake|chroma","amount","decay","on":{"from","to","every","downbeats"},"at":[specs]}`. Starting points: zoom_pulse 0.03-0.07 decay 8-12; flash 0.6-0.9 decay 12-16 at the drop; chroma 0.004-0.01; shake 0.006-0.015. Pulse every beat in high sections only; restraint reads as professional.

## Grade (all optional)
`exposure(stops) contrast saturation temperature(-1..1) tint lift[r,g,b] gamma[r,g,b] gain[r,g,b] shadows_tint[r,g,b] highlights_tint[r,g,b] fade(black lift) vignette grain bloom bloom_threshold gradient_map{stops:[[0,"#hex"],...],mix} lut{path,mix}`.
Tints are small (0.02-0.08). `gradient_map` maps luminance to a colour ramp; mix 0.1-0.35 for a graded look, higher = stylised duotone. `lut` imports a 3D `.cube` (project-relative path, trilinear, `mix` 0-1); 1D `.cube`, a truncated grid or a missing file is an error. Per-clip `grade` overrides global. `grade_keys:[{"at","set":{partial},"ease"}]` hold the base grade until the first key, then interpolate key-to-key (to ramp from the base, add an earlier key restating base values). A `lut` inside a keyframe set is not blended over time: between two different LUTs it snaps halfway through the segment. Typical use: desaturate/cool the breakdown, push contrast+saturation+warm at the drop.

## Text
`{"text","at","dur","pos":[x,y],"size":frac of height,"anim":"fade|pop|slide_up|typewriter","color","stroke","stroke_color","font":"bold"|path.ttf,"upper":true}`. Keep inside the safe area (y 0.15-0.8 for 9:16 platforms). Verify legibility on `text.jpg`.

## Sound design
- `music.lowpass:[{"at","dur","cutoff":400-800,"ramp"}]` muffle during slow-mo/freeze; `music.duck`; fades. `music.loudness_lufs` (-40..-5) normalises the whole mix to an integrated target, caps true peak at -1 dBTP, and reports the achieved value; a target is not applied to a `--range` render.
- `clips[].audio:{gain_db}` keeps the shot's own sound, laid under the music at the clip's timeline position (constant speed only). Use it when the source sound is the point; otherwise leave it off and design with sfx.
- `sfx:[{"type":"whoosh|impact|riser|tick","at","dur","gain_db"}]` — whoosh centred on `at`, **riser ends at `at`** (put `at` on the drop), impact starts at `at`. Transition `sfx:"whoosh"` auto-places one. Synthesised: keep gains -3..-12 dB under the music.

## Defaults when neither prompt nor reference specifies (starting points, not measured truths)
| item | default |
|---|---|
| shot length | intro/low 4 beats; build 2 -> 1; drop/high 1 (hero shot 2); break 4; outro 4 |
| transitions (max 3) | plain cuts on beats in low sections; whip_* / zoom_in in builds; flash + glitch only on the drop |
| ramps | one hero ramp per 8-16 beats, min speed 0.2-0.3, `interp:"flow"`, peak at a source `motion_peak` |
| beat fx | zoom_pulse 0.04 only in high sections; flash + shake at the drop |
| grade | calm: contrast 1.05, saturation 0.9, vignette 0.25; drop (grade_keys): contrast 1.2, saturation 1.3, bloom 0.12 |
| sound | whoosh on whip/zoom transitions, riser ending at the drop, impact at the drop, lowpass on slow-mo holds |
Mark every item taken from this table as "default" in the style brief.

## Recipes
- **Velocity edit**: 2-4 beat clip, `speed [1 -> 0.2 (in_out_cubic) hold -> 2.5-4 (in_cubic)]`, `interp:"flow"`, peak at a source `motion_peak`, whip/zoom_in transition out, lowpass during the slow part, impact on the exit.
- **Beat montage**: cuts every 1-2 beats in high sections, 4 beats in low; each cut on a beat; vary src; zoom_pulse on beats; grade_keys at section changes.
- **Drop**: riser ending at the drop, 1-beat black-ish/slow hold before (speed 0.15 + lowpass), flash + impact + shake at the drop, saturation/contrast up via grade_keys.

## Limits (tell the user)
Single video track (clips must tile, so no PiP/keying/masks/stabilisation/compositing); reverse playback exists but is constant-speed only, needs nearest/blend and renders slowly (a seek per frame); clip audio is kept only at a constant speed (`clips[].audio`, atempo/areverse); sound design is synthesised whoosh/impact/riser/tick and approximates, never samples, the reference; `music.loudness_lufs` is an integrated target with a -1 dBTP cap, not a limiter/compressor chain; grade is parametric plus a 3D `.cube` LUT, with no curves or qualifiers; text is one .ttf at a time; 4/4 assumed; transitions are the built-in set plus whatever `capabilities.json` composes from it (a composition cannot invent a new primitive; a `cut` base needs an fx/sfx layer; duck/gap/mute are mixer-level). `music.*`, `motion_blur` and `grade` keys are now validated: bad values are errors and unknown keys are warnings, so a typo cannot render as silently-nothing.