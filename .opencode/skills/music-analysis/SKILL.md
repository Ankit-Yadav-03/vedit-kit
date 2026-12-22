---
name: music-analysis
description: Run and interpret the beat/downbeat/energy/section/drop analysis of the music track and pin confirmed marks. Use before any beat-synced cutting.
---

# Music analysis

`python tools/music_analyze.py <audio>` -> `analysis/music.json` + `analysis/music_overview.png` (**view it**: energy curve, beat ticks, section lines, red drop candidates).

## Choosing the audio source (decide before analysing)
| situation | action |
|---|---|
| user gave a track and did not ask for the reference's audio | `music_analyze.py <that file>` (normally the file in `audio/`) |
| user says use / keep / same audio as the reference (any wording) | `music_analyze.py --from-reference <reference>`, even if `audio/` has a track; say you are ignoring that file |
| no track anywhere (`audio/` empty, no `music=`) and the reference has audio | say so in one line, use `music_analyze.py --from-reference <reference>` with the explicit path, and put "audio: reference" in the style brief; don't block on a question unless the user earlier named a different song |
| no track and the reference has no audio (the tool errors) | stop and ask for a track, or offer a seconds-based edit with no beat features |

`--from-reference [video]` extracts the track to `sources/reference_audio.wav` (lossless) and records `"origin":"reference"` in `music.json`. Pass the explicit reference path so this can run concurrently with `reference_analyze.py`. The reference's audio may contain voice-over or effects: check `beat_confidence` and the overview image, and confirm the drop. Rights to use the track are the user's to check.

## Trust levels
- `bpm`, beat grid: solid on steady 4/4 electronic/pop. `beat_confidence` < 3 or tempo-varying music = unreliable; say so.
- `downbeat_idx` assumes 4/4 and is a weak guess (`downbeat_confidence` < 1.5 means bar boundaries may be off by 1-3 beats). Prefer **beat indices** over `bar` specs unless confirmed.
- `sections` / `drop_candidates` are heuristics. **Ask the user to confirm the drop** (give them the candidate times), then pin: `python tools/music_analyze.py --mark drop=<seconds>` (music time). Re-running analysis on the same file keeps marks.

## Using the grid in timelines
- Beat n of `beats[]` is addressed as `{"beat": n}` (fractions allowed: 8.5 = off-beat). Music time -> timeline time is `music.offset`.
- Set `"music": {"offset": {"beat": K}}` so timeline t=0 lands exactly on beat K. Without that, beat-length clips from t=0 are off-beat by the first-beat delay. With offset beat K, timeline-beat n is `{"beat": K+n}`.
- Plan structure from sections: low-energy = long shots, slow ramps; build = shortening shots, risers; drop = flash/impact + fastest cuts; break = slow-mo + lowpass.
- Cuts snap to frames: at 30 fps, error is up to 16 ms; at 60 fps 8 ms. Use 60 fps for tight velocity edits if the hardware budget allows.