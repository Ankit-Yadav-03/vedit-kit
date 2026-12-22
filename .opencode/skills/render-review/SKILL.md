---
name: render-review
description: Review a rendered preview honestly using measured metrics and contact sheets, decide on self-fixes, and write the presentation to the user. Use after every full preview render and before presenting.
---

# Render review

`python tools/render_review.py` measures the **rendered file**: duration/audio sanity, black frames, frozen/duplicate frames, abrupt brightness jumps, unplanned visual cuts, real cut-to-beat offsets, loudness/true peak. It writes `renders/vNNN.review/{overall,transitions,text}.jpg` and `vNNN.review.json`.

## Procedure
1. Fix anything with `sev: high` (self-fix budget is limited: edit the same version's timeline, re-render). `medium`: fix if cheap. `info`/`low`: mention.
2. If `reference_comparison` is present, report its flagged rows and what you will change; state its scope limit. **View all sheets.** Check: wrong/odd frames, transitions actually reading as intended, text clipped or unreadable, colour/grade consistency across clips, black bars, stretched framing, ghosting.
3. Read `transition_timing` before judging `transitions.jpg`. Each row gives `type`, `anchor`, `frames`, `lead_ms`, `tail_ms`, `anchor_off_beat_ms`, and `beats_inside` (a beat that lands *inside* the effect, where the change is only partly done - usually reads as a soft or late cut). A non-zero `anchor_off_beat_ms` beyond one frame is a real timing defect, not taste.
4. `transitions.jpg` samples `pre/start/cut/end/post` per transition, the same five points as the reference sheet, with the anchor tile marked `*`. So you can compare it tile-for-tile with `reference_cuts.jpg`: for an `end`-anchored whip your `cut` tile should be mid-blur and your `end` tile should already be the new shot, exactly like the reference. A tile that looks like the *previous* shot where the reference shows the new one means the effect is anchored on the wrong side.
5. Spawn the `critic` subagent (fresh context: give it only the version number) for an independent pass; reconcile disagreements by looking again.
6. `state.py present`, then reply with:
   - preview path and duration;
   - measured: beat-sync stats, transition timing (lead/tail, off-beat), loudness;
   - 3-5 honest weaknesses/risks (rank by visibility), including what you **could not judge** (ramp smoothness, motion feel, taste);
   - what you would change in the next revision;
   - ask for feedback or approval. Stop.

## Never
- Say it "looks professional" or "feels smooth". You didn't see motion.
- Hide a flagged issue because you can't fix it; report it.
- Re-render the presented version. A change = new revision (user authorizes).