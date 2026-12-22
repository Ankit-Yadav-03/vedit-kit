---
name: video-edit
description: Orchestrates autonomous beat-synced montage / velocity-edit production with the vedit toolchain (analyse footage, music, reference; author timeline; render preview; review; revise; gated export). Load first for any video-editing request involving clips, music or a reference edit.
---

# Video edit orchestrator

You cannot watch video. You edit through **numbers + contact-sheet images + a deterministic renderer**. All commands: `python tools/<script>.py` (on Windows `py` may replace `python`). Every tool prints JSON; read `ok`, `error`, `warnings`.

## Stages (do not skip, do not reorder)
1. `python tools/doctor.py` once. Fix problems before anything else.
2. `python tools/state.py init <name>`; then `state.py status` whenever unsure.
3. Analyse: **run the independent analysis jobs concurrently** in one message. Start `footage_index.py <all clips>` (one call), `music_analyze.py <audio>` (or `music_analyze.py --from-reference <reference>` with the explicit path), and `reference_analyze.py <ref>` (if given) at the same time; wait for all three. Then load the `footage-analysis`, `music-analysis` and `reference-analysis` skills and **view every image the tools produce**.
4. **Style brief, before authoring.** Reply with this fixed format (reference present or not):
   ```
   STYLE BRIEF
   Format: <seconds>, <WxH@fps>
   Shot length (beats): intro <n> | build <n> | drop <n> | break <n> | outro <n>
   Transitions (max 3 types): <type where section/moment>[, duration: <beats>, anchor <cut|end|start>]
   Velocity ramps: <count>, where, min speed, interp
   Beat fx: <zoom_pulse/flash/shake/chroma> where
   Grade: calm <summary> | drop <summary> (grade_keys at <section>)
   Sound: <lowpass/riser/impact/whoosh> where <audio_style: whoosh/impact/riser/duck %, riser lead beats>
   Text: <items or none>
   Basis: reference (cite reference.json numbers) | prompt | defaults (mark each default item)
   ```
   - With a reference: fill from `reference.json` (see `reference-analysis`). Copy the transition **duration and anchor** (`anchor_evidence.anchor`), not just the type: same type on the wrong side of the beat is still the wrong edit. Copy the sound-design density from `audio_style`, not just the presence of whooshes. A matched `effect.id` (e.g. `whip_whoosh`) is a valid transition type and carries its own fx/sfx; prefer it when it matches the reference's sound design, otherwise use the plain type. List anything in the reference that the built-in transition/effect set **cannot** reproduce (check `unmapped[]`, then `capabilities` - if the effect is a composition that does not exist yet, add it to `capabilities.json` and say so) and what you substitute.
   - Without one: take everything the user's prompt specifies; fill the rest from the defaults table in `timeline-authoring` and mark those items "default".
   - Wait for the user's OK. Skip the wait only if the prompt already fixes the brief or says to proceed without confirming; then show the brief in your reply anyway.
   Then load `timeline-authoring`, write a draft, `state.py new-version --from-file draft.json`, `timeline_validate.py`.
5. `timeline_render.py` (half-res preview) -> `render_review.py` -> view the sheets (use the `critic` subagent for a fresh-eyes pass) -> at most the allowed self-fixes -> `state.py present`.
6. Present: preview path, measured numbers, your honest weaknesses, what you would change. **Then stop and wait.**
7. User feedback -> `state.py feedback "<their words>"`. A new version needs the user to approve `state.py authorize-revision`; then `state.py new-version`, edit, re-render, review, present. Revision budget is enforced by the tool.
8. Only after the user says the preview is approved: `state.py approve` then `export_final.py`. These prompt the user; never try to bypass.

## Parallel execution (hard rule)
Independent work runs concurrently; do not serialise it.

- **Stage 3 analysis**: launch `footage_index.py` (one call with every clip), `music_analyze.py`, and `reference_analyze.py` at the same time (background shell jobs or separate tool calls in one message). `doctor.py` must finish first. When using reference audio, pass the reference path explicitly to `music_analyze.py --from-reference <reference>` so it does not depend on `reference_analyze.py` having copied the file. Their artefacts are separate and the per-project lock makes `vedit.json` writes safe.
- **Review**: after `render_review.py`, start the `critic` subagent and view the review sheets yourself while it runs.
- **Serial by design**: STYLE BRIEF -> author timeline -> validate -> render -> review -> present -> feedback. Never render another version or mutate the project while a render is running.
- **Optional semantic context (off the default path)**: if Ollama is running, `python tools/omni_look.py --project <p> --reference` writes `analysis/looks.json` - model prose about what each shot contains (subject, background/setting, colours, on-screen text copied verbatim). Use it to reason about content (does the reference keep returning to one subject? is a shot a graphic rather than live action? what does the caption say?). It is not measurement: take no transition type, duration, anchor, timing or audio value from it, verify any `text_lines` against the frame, and if Ollama is absent, skip it - it must never block an edit. `--check` validates an existing file without touching the network.
- There is one editor and one read-only reviewer; do not invent extra editing agents. Parallelism is for independent analysis and verification, not for competing timeline authors.

## Hard rules
- Never edit a presented version's timeline; never edit `vedit.json`; never delete anything under `sources/`.
- Never write ffmpeg commands for the edit. The edit is the timeline JSON; the renderer is the only thing that makes frames.
- Debug with `timeline_render.py --range S E` on small sections instead of full re-renders.
- Beat grid is heuristic: if `beat_confidence` < 3 or the user disagrees with the grid, say so and ask for a confirmed drop time or BPM before cutting to beats.
- Report what you could not verify (motion feel, taste). Never claim "looks great"; claim only what was measured or seen on a sheet.
- No unrequested extra passes. If asked for "one more tweak", that is a revision and costs budget.