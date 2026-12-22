# vedit-kit

**Agent-driven, beat-synchronised video editing with a deterministic toolchain.** vedit-kit turns OpenCode into a supervised video editor: the model plans and authors an edit from measured evidence, while every frame, cut, grade and audio level comes from scripts you can audit and re-run.

## License

vedit-kit is available under the [PolyForm Noncommercial License 1.0.0](LICENSE) for personal, evaluation, research, educational, and other noncommercial use.

Commercial use requires a separate written commercial license. Fees and terms may apply. See [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md) or contact ankit.ydv989@gmail.com.

- **Timeline as data.** An edit is a versioned `timeline/vNNN.json` validated against a strict schema — not a chain of shell commands.
- **Measured, not guessed.** Footage, music and reference-video analysis emit JSON with contact sheets, beat grids, pacing, transition windows, anchors and loudness numbers.
- **Review before delivery.** Every preview is rendered, measured (`render_review.py`), inspected on sheets and challenged by a read-only `critic` subagent before it is presented to you.
- **Gated output.** Revisions, approval and final export are permission-prompted, budgeted and hash-checked.

> **Status:** all synthetic tests pass (smoke pipeline, failure cases, transition gallery, reference ground truth, capability registry). The harness has **not yet been validated on real footage** — run a short supervised edit first. See [Validation](#validation) and [Known limits](#known-limits).

---

## Contents

- [Capabilities](#capabilities)
- [Requirements and installation](#requirements-and-installation)
- [Quick start](#quick-start)
- [How an edit runs](#how-an-edit-runs)
- [CLI reference](#cli-reference)
- [Timeline format at a glance](#timeline-format-at-a-glance)
- [Capability registry](#capability-registry)
- [Project layout, state and gates](#project-layout-state-and-gates)
- [Validation](#validation)
- [Known limits](#known-limits)
- [Optional semantic description (`omni_look`)](#optional-semantic-description-omni_look)

---

## Capabilities

### Editing

| Area | What the timeline supports |
|---|---|
| **Picture** | One video track that tiles the timeline; per-clip `src_in`, duration, constant or keyed speed (velocity ramps), `speed_fit` to an exact source range, reverse playback (constant speed, strong caveat below), `nearest`/`blend`/`flow` retiming interpolation |
| **Camera** | Keyed zoom, pan, rotation and focus (e.g. reframing 16:9 footage to 9:16) with 11 timing options (linear plus 10 easing curves) |
| **Transitions** | 29 built-in transitions in four families — plain (`cut`, `dissolve`, `blur_dissolve`, `dip_black`), directional (`whip_*`, `push_*`, `slide_*`, `wipe_*` × 4 directions), shape (`radial_wipe`, `iris`) and energy (`zoom_in`, `zoom_out`, `spin`, `shake_cut`, `glitch`, `pixelate`, `flash`) — each with duration, strength and an anchor (`cut`, `end` or `start`) that decides which side of the beat the effect sits on |
| **Beat FX** | `zoom_pulse`, `flash`, `shake`, `chroma`, triggered on beats, bars, downbeats or explicit times |
| **Grade** | Parametric: exposure, contrast, saturation, temperature, tint, lift, gamma, gain, shadows/highlights tint, fade, vignette, grain, bloom, `gradient_map`, 3D `.cube` LUT import; per-clip overrides; `grade_keys` animation across sections |
| **Text** | Positioned overlays with size, colour, stroke, upper-case, font (`bold`/Impact or a `.ttf` path) and `fade`/`pop`/`slide_up`/`typewriter` animation |
| **Sound** | Music track with offset, gain, fades, `lowpass` automation, `duck` automation and an integrated `loudness_lufs` target; per-clip sync audio (`clips[].audio`); synthesised sound design (`whoosh`, `impact`, `riser`, `tick`), including an optional `sfx` cue attached to a transition |
| **Motion** | Configurable `motion_blur` applied on fast speed changes and animated camera moves |
| **Renderers** | Built-in deterministic ffmpeg renderer: frame synthesis, audio mixer and encode in one pipeline |

### Analysis and measurement

- **`footage_index.py`** — copies and hashes sources, builds proxies, detects scene cuts, measures sharpness, motion, shake and motion peaks, and produces timecoded contact sheets.
- **`music_analyze.py`** — beats, downbeats, energy curve, sections, drop candidates, overview image and pinned marks; can take its audio straight from a reference video.
- **`reference_analyze.py`** — transition windows with real duration, type, direction and anchor; pacing, beat sync, audio events (whoosh/impact/riser/duck), camera motion, ramp candidates, palette, suggested grade, `unmapped` effects, and a capability-registry match with a paste-ready timeline fragment.
- **`render_review.py`** — measures a rendered preview: sync, defects, cut timing, loudness (LUFS, true peak, LRA) and review sheets.

### Workflow safety

- Presented timelines are immutable; revisions go through `state.py` with a revision budget.
- `approve` checks the exact timeline hash and preview file hash before `export_final.py` will run.
- Bad values in `music.*`, `motion_blur` and `grade` are errors, and unknown keys are warnings naming the valid keys — a typo cannot silently render as nothing.

---

## Requirements and installation

- **Python 3.10+** with `numpy`, `opencv-python` and `pillow`
- **FFmpeg and ffprobe** on `PATH` (or set `VEDIT_FFMPEG` / `VEDIT_FFPROBE`)
- **OpenCode** with a vision-capable model (the model must inspect contact sheets)
- **Optional:** a local Ollama model for `omni_look.py` (off the default path)

All code in this repository is original to vedit-kit. FFmpeg is invoked as an external tool, and the Python packages in `requirements.txt` plus OpenCode are installed separately by you.

**Windows setup**

```powershell
pip install -r requirements.txt
winget install Gyan.FFmpeg          # or point VEDIT_FFMPEG / VEDIT_FFPROBE at existing binaries
python tools/doctor.py              # verify ffmpeg, codecs, NVENC probe, fonts, git, disk space
opencode                            # run inside this folder
```

Use `py` instead of `python` if that is how Python is installed. `doctor.py` reports both `nvenc_listed` and `nvenc_works` (it runs a real 0.2 s encode); on this machine the probe fails, so previews and exports use libx264.

OpenCode loads `.opencode/skills`, `.opencode/commands`, `.opencode/agents`, `AGENTS.md` and `opencode.json` from the folder it is started in. Skill, agent and command folder names and the `permission.bash` pattern syntax in `opencode.json` should be checked against the current OpenCode docs if your version differs.

---

## Quick start

1. **Put media in the workspace root** (the agent copies it into the project; originals are never edited):

   | folder | contents | fallback |
   |---|---|---|
   | `clips/` | the video clips to consider (required) | pass explicit paths instead |
   | `audio/` | one music track | if empty, use the reference video's audio |
   | `references/` | optional reference edit(s) | no reference: edit to the prompt and defaults |

   Use one track per project unless the prompt names a file. If a folder holds several files, name the file in the prompt; otherwise the agent picks the first sorted file or asks. Do not put music in `clips/`.

2. **Start OpenCode in this folder** and run a command:

   | command | what it does |
   |---|---|
   | `/edit <name> [clips...] \| music=<file> \| ref=<file> \| <brief>` | Creates the project, runs analysis, writes the style brief, authors v001, renders and reviews the preview, then stops for feedback. Missing `music=`/`ref=` are resolved from `audio/` and `references/`. |
   | `/revise <feedback>` | Records feedback, asks you to authorize a revision, authors the next version, re-renders, reviews and presents. |
   | `/final` | Asks you to approve the presented preview, then exports the final render and reports its path and measured review. |

3. **Review the preview** and answer with feedback. Iterate with `/revise`. When you are happy, `/final`.

### Example prompts

**Clips + audio + reference**

```text
Use the vedit-kit harness in this repository. Create a new project named `real01`.
Inputs: all clips in `clips/`, music `audio/<track>`, reference `references/<ref>`.
Task: make a <20 s> vertical 1080x1920 @ 30 fps velocity montage in the reference's style,
<cold teal grade and fast cuts at the drop>.
Follow the video-edit skill: run footage/music/reference analysis in parallel, show me the
STYLE BRIEF, author v001, render a half-res preview, run render_review and the critic, and
present the preview with honest weaknesses. Stop for my feedback; do not approve or export.
```

**Clips + audio, no reference**

```text
Use the vedit-kit harness in this repository. Create a new project named `real02`.
Inputs: all clips in `clips/`, music `audio/<track>`. There is no reference video.
Task: make a <15 s> vertical 1080x1920 @ 30 fps montage of <fastest usable moments with
speed ramps>.
Follow the video-edit skill: run footage/music analysis in parallel, use timeline-authoring
defaults where my prompt is silent, show me the STYLE BRIEF, author v001, render and review
the preview, and stop for my feedback. Do not approve or export.
```

**Clips + reference, no audio**

```text
Use the vedit-kit harness in this repository. Create a new project named `real03`.
Inputs: all clips in `clips/`, reference `references/<ref>`. The `audio/` folder is empty,
so use the reference video's own audio track with
`python tools/music_analyze.py --from-reference references/<ref>`.
Task: make a <20 s> vertical 1080x1920 @ 30 fps edit in the reference's style,
<creative demand>.
Follow the video-edit skill: run footage and reference analysis in parallel, use the
reference audio, show me the STYLE BRIEF, author v001, render and review the preview, and
stop for my feedback. Do not approve or export.
```

---

## How an edit runs

1. **`doctor.py`** — verify the environment before anything else.
2. **`state.py init <name>`** — create the project and its budget.
3. **Analyse in parallel** — one `footage_index.py` call with all clips, `music_analyze.py` and (when a reference exists) `reference_analyze.py` at the same time. The per-project lock makes their `vedit.json` updates safe. View every image the tools produce.
4. **STYLE BRIEF** — the agent summarises format, shot lengths, transitions (with duration and anchor), ramps, beat FX, grade, sound and text, citing `reference.json` numbers, the prompt, or marking each item as a default. **Wait for your OK** unless the prompt already fixes it.
5. **Author and validate** — write `draft.json`, register it with `state.py new-version --from-file draft.json`, and check it with `timeline_validate.py` (resolved cut table, source ranges, beat offsets).
6. **Render and review** — `timeline_render.py` makes a half-resolution preview; `render_review.py` measures it and writes review sheets; the `critic` subagent reads the artefacts independently while you view the sheets. Apply at most the allowed self-fixes.
7. **Present** — preview path, measured numbers, honest weaknesses, suggested changes. Then stop and wait.
8. **Feedback and revision** — `state.py feedback "<words>"`; a new version requires you to approve `state.py authorize-revision`. Edit only what the feedback implies, re-render, review, present. The revision budget is enforced.
9. **Approve and export** — only after you approve the preview: `state.py approve` (prompts you) then `export_final.py` (prompts you).

### Parallelism and agents

- There is **one editor**: one OpenCode session owns the timeline. There is no team of editing agents.
- Independent analysis **runs concurrently**: `footage_index.py`, `music_analyze.py` and `reference_analyze.py` write separate artefacts.
- After `render_review.py`, the read-only **`critic`** subagent starts while the editor views the review sheets. `critic` cannot write or edit; it returns visible defects, intent mismatches, unverifiable risks and ranked fixes.
- Authoring → render → review → present is serial. Never render two versions, and never mutate the project while a render is running.

### Examples

- Full working timeline: `examples/timeline.example.json`
- Rendered 12 s demo (generated media, 1280x720): `examples/demo.mp4`
- Authoring guide and recipes: `.opencode/skills/timeline-authoring/SKILL.md`
- Orchestration rules: `.opencode/skills/video-edit/SKILL.md`

---

## CLI reference

All scripts live in `tools/` and print JSON; read `ok`, `error` and `warnings`. Scripts that need a project take `--project <name|path>` and otherwise use the active project.

| Script | Purpose | Typical invocation |
|---|---|---|
| `doctor.py` | Environment check (ffmpeg, codecs, NVENC probe, fonts, git, disk) | `python tools/doctor.py` |
| `state.py` | Project state machine, budgets, approval, gates | `python tools/state.py status` |
| `footage_index.py` | Copy/hash sources, proxies, scene cuts, sharpness/motion/shake, motion peaks, contact sheets | `python tools/footage_index.py clips/*.mp4` |
| `music_analyze.py` | Beats, downbeats, energy, sections, drops, overview, pinned marks | `python tools/music_analyze.py audio/track.mp3` or `--from-reference references/ref.mp4` |
| `reference_analyze.py` | Transition windows, pacing, beat sync, audio events, ramps, palette, grade suggestion, registry match | `python tools/reference_analyze.py references/ref.mp4` |
| `capabilities.py` | Validate, list, generate docs for and promote capability-registry effects | `python tools/capabilities.py --check` |
| `contact_sheet.py` | Timecoded frame grids for any video | `python tools/contact_sheet.py video.mp4 --out sheet.jpg` |
| `timeline_validate.py` | Schema, range and beat checks; resolved cut table | `python tools/timeline_validate.py --version 1` |
| `timeline_render.py` | Deterministic frame renderer and audio mixer | `python tools/timeline_render.py --version 1 --scale 0.5` |
| `render_review.py` | Measures a rendered file and writes review sheets | `python tools/render_review.py --version 1` |
| `export_final.py` | Approval-gated full-resolution export | `python tools/export_final.py --encoder libx264` |
| `omni_look.py` | Optional semantic description with a local vision model (off by default) | `python tools/omni_look.py --project <p> --reference` |

`timeline_render.py` options: `--version N`, `--scale S` (default `0.5`, half-res preview), `--range START END` (render only an interval in seconds for debugging), `--encoder libx264|nvenc`, `--project`. `export_final.py` accepts `--encoder`.

**State commands**

```powershell
python tools/state.py init <name> [--max-revisions N]
python tools/state.py status
python tools/state.py new-version [--from-file draft.json] [--from-version N]
python tools/state.py feedback "<the user's words>"
python tools/state.py authorize-revision      # prompts the user
python tools/state.py present [--accept-issues REASON]
python tools/state.py approve [--version N]   # prompts the user
```

**Shared libraries** (`tools/`): `_common.py` (paths, state, probing, hashing), `_timeline.py` (resolver, plan builder, schema), `_refseg.py` (reference segmentation/classification), `_audio_events.py` (sound-design analysis at cuts), `_capabilities.py` (capability registry).

---

## Timeline format at a glance

The full schema, easing names, anchor rules and recipes are in `.opencode/skills/timeline-authoring/SKILL.md`.

- **Time specs** — absolute `{"t":sec}`, `{"beat":n}`, `{"bar":n}`, `{"mark":"drop"}` (plus optional `"plus":sec`); durations `{"t":sec}`, `{"beats":n}`, `{"bars":n}`. Set `music.offset` so `t=0` lands on a beat.
- **Top level** — `output{width,height,fps}` (default 1080x1920@30), `music{offset,gain_db,fade_in,fade_out,lowpass[],duck[],loudness_lufs}`, `motion_blur{samples,shutter}`, `clips[]`, `transitions[]`, `fx[]`, `grade`, `grade_keys[]`, `text[]`, `sfx[]`.
- **Clips** — `{id, src, src_in, dur, speed, speed_fit, src_out, interp, zoom, pan, rot, focus, grade, audio}`. Clips tile the timeline with no gaps or overlaps; the first starts at 0.
  - `speed` is a number or keys `[{"p":0..1,"v":mult,"ease"?}]` over timeline progress; `ease` shapes the segment ending at that key. Source consumed is the integral of speed and must stay inside the source and one scene.
  - `interp`: `nearest` (judders), `blend` (default, ghosts below ~0.5x), `flow` (best for slow motion, slowest).
  - `zoom` (`s >= 1`), `pan` (fractions of the frame), `rot` (degrees) and `focus` (0-1 source point kept centred) can be constant or keyed.
- **Transitions** — `{"after":"<clip id>","type","dur":{...},"anchor":"cut|end|start","strength":1.0,"sfx":"whoosh"}`. `anchor` puts the effect's `cut` (centred), `end` (lands on the cut; needs handle on the incoming clip) or `start` (begins on the cut; needs handle on the outgoing clip) on the beat.
- **Beat FX** — `{"type":"zoom_pulse|flash|shake|chroma","amount","decay","on":{...},"at":[specs]}`.
- **Grade** — `exposure contrast saturation temperature tint lift gamma gain shadows_tint highlights_tint fade vignette grain bloom bloom_threshold gradient_map{stops,mix} lut{path,mix}`; per-clip `grade` overrides; `grade_keys:[{"at","set","ease"}]` holds the base grade, then interpolates key to key.
- **Text** — `{"text","at","dur","pos":[x,y],"size":fraction,"anim":"fade|pop|slide_up|typewriter","color","stroke","stroke_color","font":"bold|<file.ttf>","upper":true}`.
- **Sound** — music `lowpass`/`duck` automation, `music.loudness_lufs` (integrated target, −1 dBTP cap, achieved values reported), `clips[].audio:{gain_db}` (constant speed only), and `sfx:[{"type":"whoosh|impact|riser|tick","at","dur","gain_db"}]`.

Every clip in the output renders frame-accurately from the timeline: the renderer never reads creative choices from anywhere else.

---

## Capability registry

`capabilities.json` (repo root) names effects the built-in transition set cannot express, as a **composition**: one base transition + `timing` (anchor, optional default duration) + `fx[]` + `sfx[]` timed to the anchor, plus a `match` block over measured `kind`, `direction`, `dur_ms` and `features`.

- A registry id is valid anywhere a transition `type` is; `_timeline.build_plan` expands it (carrying `capability` for `timeline_validate` and `render_review`).
- `reference_analyze.py` matches every measured transition against the registry and attaches a paste-ready fragment.
- A project-local `projects/<name>/capabilities.json` overrides the global registry by id, so an effect can be tried on one edit before `python tools/capabilities.py --promote <id>` makes it permanent.
- `.opencode/skills/timeline-authoring/CAPABILITIES.md` is generated from the data (`--doc --write`); `--check` fails when it is stale. Registry errors are plan errors, not silent fallbacks.
- Limits: a composition cannot invent a new primitive, cannot express duck/gap/mute (those are mixer-level), and a `cut` base is only valid when the entry carries at least one `fx`/`sfx` layer (no transition window, so a default `timing.dur_ms` on a `cut` base is an error).

---

## Project layout, state and gates

```
projects/<name>/
  vedit.json          state machine, budgets, approval (never edited by hand)
  sources/            originals copied from the workspace (never edited)
  analysis/           JSON results + contact sheets
  proxies/            proxy media
  timeline/vNNN.json  immutable once presented
  renders/            vNNN.preview.mp4, review artefacts, final/<name>_vNNN.mp4
  feedback.md         user feedback
```

- **State:** `editing` → preview rendered → `presented` → approved → `exported`; revisions consume the configured budget and require user authorization.
- **Gates:** `authorize-revision`, `approve` and `export_final` are `ask`-gated in `opencode.json`. This stops a model that skips steps; it is not a defence against a model determined to tamper with `vedit.json` — the permission prompt is the real gate.
- **Approval integrity:** `approve` records the timeline hash and preview hash; `export_final.py` refuses when the project is not approved, or when either file changed since approval.
- **Editing rules (in `AGENTS.md`):** never edit `vedit.json`, anything in `sources/`, or a presented version's timeline; never run the gated commands unless the user asked; be blunt about weaknesses and what was not verifiable.

---

## Validation

Run synthetic tests one at a time — they share `projects/.active`.

| Command | Covers |
|---|---|
| `python tests/smoke_test.py` | Synthetic footage + 128 BPM track, full pipeline including gates |
| `python tests/failure_cases.py` | No-GPU failure modes: bad timelines, missing/silent music, VFR+HDR, review/present/approve gates, music/blur/grade typos, `.cube` LUT, clip audio, loudness target, reverse clips |
| `python tests/transition_gallery.py` | All 28 non-cut transitions + 7 registry effects rendered to one sheet (`projects/gallery/renders/gallery.jpg`) |
| `python tests/reference_ground_truth.py` | Synthetic reference with known transitions/durations/anchors/audio; asserts analysis and registry resolution |
| `python tests/transition_timing.py` | Anchor math (no render) |
| `python tests/capability_registry.py` | Registry validation, matching, expansion, plan round-trip, doc sync |
| `python tests/omni_probe.py` | Manual, needs Ollama: measures what the local omni model can and cannot do (not part of the suite) |
| `python tools/omni_look.py --project <p> --check` | Offline shape check of an existing `looks.json` |

**Ready for the first real test?** The harness is ready for a **supervised** first edit, not an unattended one. Expect the first pass to need feedback:

- Reference transition labelling is measured but not certain — check `reference_cuts.jpg`; ramp detection is still heuristic.
- NVENC fails its probe on this machine, so previews and exports use libx264; encoding speed/quality on a working GPU is unverified.
- The model must inspect contact sheets to judge framing, text and motion feel.

Watch the STYLE BRIEF and the preview review; do not run `approve` or `export_final` until you like the preview.

---

## Known limits

**Picture.** One video track only: clips must tile the timeline contiguously, so there is no picture-in-picture, keying, masking, stabilisation or two-clips-at-once compositing. Reverse playback is supported (`speed` negative, one constant value, `interp` nearest/blend — `flow` is rejected because optical flow is not defined backwards); it decodes by seeking every frame, so it is correct but slow, and it needs handle room on the *other* side of the source range (the validator warns). Retiming uses `nearest`, `blend` or `flow`; `flow` is the usable one and still ghosts on fast or occluded motion, and it is the slowest to render. Overlays are text only, drawn with one font (Impact on this machine, or a `.ttf` you pass per text item) — no font packs, text effects or glyph shaping beyond that.

**Grade.** Parametric by default: exposure, gain, contrast, lift, gamma, temperature, tint, saturation, fade, shadows/highlights tint, plus `gradient_map`, `bloom`, `vignette` and `grain`, animatable with `grade_keys`. `.cube` LUT import is supported (`grade.lut: {path, mix}`, 3D LUTs only, path relative to the project, trilinear sampling in 256-row strips); a 1D `.cube`, a truncated grid or a missing file is an error, not a silent fallback. No curves, no HSL qualifiers or power windows. A LUT inside a `grade_keys` set is not blended over time — between two different LUTs it snaps halfway through the segment, and says so in a warning.

**Sound.** One music track plus each clip's own sync sound: `clips[].audio: {gain_db}` decodes the clip's source audio and lays it on the timeline under the music, with `atempo` for speed changes and `areverse` for reverse clips. It is constant-speed only — with `speed` keyframes the mixer cannot keep sync, so that is an error, and a clip whose source has no audio stream is skipped with a warning rather than failing the render. Sound design is synthesised (`whoosh`, `impact`, `riser`, `tick`) — it approximates the reference's sound design and never reproduces its actual sample, because a mixed reference cannot be de-mixed. Duck, lowpass and fades are authored automation (`music.duck`, `music.lowpass`, `music.fade_in/out`), not inferred. `music.loudness_lufs` sets an integrated target: the mixer measures the real mixed WAV with ffmpeg `ebur128`, applies the gain, caps true peak at −1 dBTP (and tells you when the cap cost you loudness), and reports the achieved LUFS/LRA/true peak in the render output. Without a target the mix is peak-clamped around −1 dBFS. 4/4 is assumed and the beat grid is heuristic (`beat_confidence`).

**Measurement certainty.** Reference transition labelling is measured but not certain: `confidence < 0.6` means check `reference_cuts.jpg`. An effect that is exactly one beat long has both ends on beats, so its anchor is reported as `ambiguous`. Duck/mute/gap are only measurable when the reference has a continuous music bed (`cuts_measurable_pct` tells you); sound design is measured, never sampled.

**Timeline typos are loud.** `music.*`, `motion_blur` and `grade` are read straight off the timeline by the mixer and the blur/grade passes, so an authoring typo used to render as nothing at all. Bad values are now errors (e.g. `music.duck[0].gain_db: 5`, `cutoff: 90000`, `fade_in: -1`, `samples: "four"`); unknown keys are warnings naming the key and listing valid keys. Unknown keys still cannot be caught inside `clips[]`/`transitions[]`, where the schema is checked field by field.

**Environment.** NVENC is probed rather than assumed: `doctor.py` reports both `nvenc_listed` and `nvenc_works` (a real 0.2 s encode), and `timeline_render.py --encoder nvenc` refuses up front when that probe fails instead of dying minutes into a render. The probe fails on this machine, so every render here used libx264; encoding quality and speed on a working GPU are still unverified.

**Judgement.** The harness cannot judge motion feel or taste. It measures sync, defects, pacing, loudness and transition timing; you have to look at the sheets.

---

## Optional semantic description (`omni_look`)

`tools/omni_look.py` is **off the default path**. When a local Ollama model is available, it can describe what is *in* each shot (subjects, setting, dominant colours, on-screen text, style note) into `analysis/looks.json` for semantic context — for example, whether a reference keeps returning to one subject, whether a shot is graphic rather than live action, or what a caption roughly says.

It is not measurement and nothing in the pipeline reads it: never copy its contents into `reference.json`, a timeline or a review.

**What was measured** (local `lfm3-omni`, Ollama, 1.7B Q4):

- Transition classification is at chance — 5/28 = 18% with five options (chance is 20%); it calls a flash a dissolve, reports 80 BPM for a 120 BPM reference, and invents a whoosh in a window that has none.
- Atomic yes/no visual questions scored 56% overall; a derived transition rule set reached 44% at best.
- Prose is the strong part: per-frame descriptions parse as JSON and verify against the frames (recurring subject/outfit, caption wording, vignette, bottom-frame wash). Numbers in the same replies are unusable (it calls frame 293 "8.97 s" when it is 9.77 s, and invents an audio peak grid the waveform does not contain). `omni_look.py` therefore asks only for descriptive fields and puts instructions in a system message.
- On-screen text is resolution-bound: **0/4 correct at 512 px, 4/4 at 1024 px** on burned-in timecodes (1024 px is the default; ~5 s/frame). Read `text_lines` as "roughly this wording" and check any digits against the frame.
- Audio output is text-to-speech only: asking for a whoosh produces the spoken words "a sharp whoosh sound effect".

Re-run `python tests/omni_probe.py` (manual, needs Ollama) when the model or projector changes; it prints the pass/fail bar.
