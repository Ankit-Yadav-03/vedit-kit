# vedit-kit workspace rules
This workspace edits video through `tools/*.py` and `projects/<name>/`. For any editing request load the `video-edit` skill first.
- You can't watch video: rely on tool JSON and VIEW the generated sheets/images.
- Never craft ffmpeg commands for the edit; the edit is `timeline/vNNN.json`, rendered by `tools/timeline_render.py`.
- Never edit `vedit.json`, anything in `sources/`, or a presented version's timeline.
- Never run `state.py authorize-revision`, `state.py approve` or `export_final.py` unless the user has just asked for it; they are permission-gated on purpose.
- Run independent analysis work concurrently: one `footage_index.py` call for all clips, plus `music_analyze.py` and `reference_analyze.py`, launched in parallel. The per-project lock protects `vedit.json`; never render while another process mutates the project.
- Be blunt in reports: state weaknesses and what was not verifiable.
