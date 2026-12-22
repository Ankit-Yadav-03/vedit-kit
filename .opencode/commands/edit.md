---
description: Start a new montage project. Usage - /edit <name> [clips...] | music=<file> | ref=<file> | <brief>
---
Load the `video-edit` skill and follow it exactly. `music=` and `ref=` are optional; if music is missing or I ask for the reference's audio, follow the audio-source table in `music-analysis`.

Resolve inputs without asking when the folders make it unambiguous:
- no clip paths -> use all files in `clips/`
- no `music=` -> use the first file in `audio/`; if `audio/` is empty and a reference exists, use `music_analyze.py --from-reference <reference>`
- no `ref=` -> use the first video in `references/` if it exists; otherwise proceed without a reference

Run `footage_index.py`, `music_analyze.py` and `reference_analyze.py` **concurrently** (one `footage_index.py` call with all clips). Use the explicit reference path for `--from-reference`. Arguments: $ARGUMENTS
Create the project, analyse footage/music/reference (viewing all images), write the creative plan, author v001, render the half-res preview, review, present, and STOP for my feedback.
