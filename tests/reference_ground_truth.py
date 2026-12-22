"""Ground-truth reference: generate a known edit, measure it, assert the measurement.

The point is to make the analyser falsifiable. Every transition here has a known type,
direction, midpoint, duration and *anchor*, and the audio has known events on known frames.
If the analyser disagrees with this file, the analyser is wrong.

Run: python tests/reference_ground_truth.py [--keep]
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import cv2
import numpy as np

KIT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KIT / "tools"))

W, H, FPS, DUR = 640, 360, 30.0, 10.0
N = int(DUR * FPS)
BEAT = 0.5            # 120 BPM => 15 frames
SHOT = 60             # 4 beats per shot
SR = 22050

# (t, type, anchor, dur_frames, direction) — the truth this test holds the analyser to
TRUTH = [
    {"t": 2.0, "type": "dissolve", "anchor": "cut", "dur": 9, "direction": None},
    {"t": 4.0, "type": "whip_right", "anchor": "end", "dur": 15, "direction": "right"},
    {"t": 6.0, "type": "flash", "anchor": "cut", "dur": 12, "direction": None},
    {"t": 8.0, "type": "dip_black", "anchor": "cut", "dur": 10, "direction": None},
]
TRUTH_AUDIO = [(4.0, "whoosh"), (6.0, "impact"), (8.0, "mute_or_duck")]

PALETTE = [(200, 90, 40), (40, 190, 90), (150, 50, 190), (30, 170, 220), (190, 60, 150)]


def shot_frame(i, f):
    """Deterministic, high-histogram-separation content that moves slowly."""
    base = np.zeros((H, W, 3), np.uint8)
    base[:] = PALETTE[i]
    t = f / FPS
    rng = np.random.default_rng(1000 + i)
    for k in range(7):
        cx = int(W * (0.15 + 0.7 * ((k * 0.37 + t * 0.08 * (i + 1)) % 1.0)))
        cy = int(H * (0.2 + 0.6 * ((k * 0.61 + t * 0.05 * (i + 2)) % 1.0)))
        r = int(28 + 18 * ((k * 0.29) % 1.0))
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        cv2.circle(base, (cx, cy), r, c, -1)
    cv2.putText(base, f"S{i + 1}", (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    return base


def blur_x(img, px):
    if px < 2:
        return img
    px = int(px) | 1
    return cv2.GaussianBlur(img, (px, 1), 0)


def shift(img, dx):
    M = np.float32([[1, 0, dx], [0, 1, 0]])
    return cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT101)


def make_video(path):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for f in range(N):
        i = min(4, f // SHOT)
        img = shot_frame(i, f)
        # --- dissolve at 2.0, centred: frames 56..64
        if 56 <= f < 65:
            u = (f - 56) / 9.0
            img = cv2.addWeighted(shot_frame(0, f), 1 - u, shot_frame(1, f), u, 0)
        # --- whip right ending on 4.0: frames 105..119, incoming shot settles on the cut.
        # A whip is continuous translation: ~85 px per frame here, so the change signal stays
        # elevated for the whole window instead of jumping three times.
        elif 105 <= f < 120:
            u = (f - 105 + 1) / 15.0
            if u >= 1.0:                      # settles exactly on the incoming shot
                img = shot_frame(2, f)
            else:
                src = shot_frame(1, f) if u < 0.5 else shot_frame(2, f)
                dx = int(W * 2 * u) % W
                img = blur_x(np.roll(src, dx, axis=1), 2 + 46 * np.sin(np.pi * u))
        # --- flash-cut at 6.0: frames 174..185
        elif 174 <= f < 186:
            if f <= 180:
                a = (f - 174) / 6.0
                img = cv2.addWeighted(shot_frame(2, f), 1 - a, np.full_like(img, 255), a, 0)
            else:
                b = (f - 180) / 5.0
                img = cv2.addWeighted(np.full_like(img, 255), 1 - b, shot_frame(3, f), b, 0)
        # --- dip to black at 8.0: frames 235..244
        elif 235 <= f < 245:
            u = (f - 235 + 1) / 10.0
            base = cv2.addWeighted(shot_frame(3, f), 1 - u, shot_frame(4, f), u, 0)
            keep = 1.0 - (1.0 - abs(2 * u - 1)) ** 0.7
            img = np.clip(base * keep, 0, 255).astype(np.uint8)
        vw.write(img)
    vw.release()


def kick(n, t0, amp=0.35, f0=55.0):
    a = np.zeros(n, np.float32)
    i0 = int(t0 * SR)
    if i0 >= n:
        return a
    t = np.arange(n - i0) / SR
    env = np.exp(-t / 0.08)
    a[i0:] = amp * env * np.sin(2 * np.pi * f0 * t)
    return a


def make_audio(path):
    n = int(DUR * SR)
    t = np.arange(n) / SR
    # continuous tonal pad with a slow tremolo: a real music bed, and the only reason
    # duck/mute is measurable at all. White noise here would wreck the tempo estimate.
    trem = 0.85 + 0.15 * np.sin(2 * np.pi * 0.4 * t)
    pad = 0.16 * trem * (np.sin(2 * np.pi * 110 * t) + 0.6 * np.sin(2 * np.pi * 165 * t)
                         + 0.35 * np.sin(2 * np.pi * 220 * t))
    duck = np.ones(n, np.float32)
    duck[(t >= 7.35) & (t < 8.0)] = 0.10
    y = pad * duck
    for k in range(int(DUR / BEAT) + 1):
        y = y + kick(n, k * BEAT)
    # whoosh entering the 4.0 cut: noise burst, high-passed
    i0, i1 = int(3.80 * SR), int(4.20 * SR)
    noise = np.random.default_rng(11).standard_normal(i1 - i0).astype(np.float32)
    noise = np.diff(noise, prepend=0.0)
    env = np.hanning(i1 - i0) ** 0.8
    y[i0:i1] += 0.55 * noise * env
    # impact boom on the 6.0 cut
    i0 = int(6.0 * SR)
    tt = np.arange(n - i0) / SR
    y[i0:] += 0.75 * np.exp(-tt / 0.30) * np.sin(2 * np.pi * 45 * tt)
    y = np.clip(y / max(1e-9, np.abs(y).max()) * 0.92, -1, 1)
    pcm = (y * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def mux(silent, audio, out):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(silent), "-i", str(audio),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-c:a", "aac", "-b:a", "128k", "-shortest", str(out)], check=True)


FAILED = []


def check(name, cond, detail=""):
    if not cond:
        FAILED.append(f"{name} {detail}")
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  {detail}" if detail else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="vedit_gt_"))
    silent, wav, ref = tmp / "silent.mp4", tmp / "audio.wav", tmp / "ref.mp4"
    print("generating reference ...")
    make_video(silent)
    make_audio(wav)
    mux(silent, wav, ref)

    proj = "_gt"
    pdir = KIT / "projects" / proj
    active = KIT / "projects" / ".active"
    prev_active = active.read_text() if active.exists() else None
    shutil.rmtree(pdir, ignore_errors=True)
    subprocess.run([sys.executable, str(KIT / "tools" / "state.py"), "init", proj],
                   check=True, capture_output=True, cwd=KIT)
    r = subprocess.run([sys.executable, str(KIT / "tools" / "reference_analyze.py"), str(ref), "--project", proj],
                       capture_output=True, text=True, cwd=KIT)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-3000:])
        raise SystemExit("reference_analyze failed")
    spec = json.loads((KIT / "projects" / proj / "analysis" / "reference.json").read_text())
    trs = spec["transitions"]["list"]

    print(f"\ntransitions measured: {len(trs)} (truth {len(TRUTH)})")
    check("transition count", len(trs) == len(TRUTH), f"{len(trs)} vs {len(TRUTH)}")

    used = set()
    for truth in TRUTH:
        best = min(range(len(trs)), key=lambda i: abs(trs[i]["t"] - truth["t"]) if i not in used else 9e9)
        used.add(best)
        got = trs[best]
        # the moment the edit lands depends on the anchor: an end-anchored whip finishes on
        # the beat, so its midpoint is legitimately half an effect early
        landed = {"cut": got["t"], "end": got["end"], "start": got["start"]}[(got.get("anchor_evidence") or {}).get("anchor", "cut")]
        off = abs(landed - truth["t"]) * FPS
        check(f"lands on {truth['t']}s", off <= 1.5, f"landed {landed}s ({off:.1f} frames off)")
        check(f"type at {truth['t']}s", got["type"] == truth["type"], f"got {got['type']} conf {got['confidence']}")
        if truth["direction"]:
            check(f"direction at {truth['t']}s", got["direction"] == truth["direction"], f"got {got['direction']}")
        anchor = (got.get("anchor_evidence") or {}).get("anchor")
        check(f"anchor at {truth['t']}s", anchor == truth["anchor"], f"got {anchor}")
        check(f"duration at {truth['t']}s", abs(got["dur_frames"] - truth["dur"]) <= 3,
              f"{got['dur_frames']}f vs {truth['dur']}f")

    check("no ghost shots (5 shots)", spec["pacing"]["shots"] == 5, f"got {spec['pacing']['shots']}")
    check("shot length 4 beats", abs(spec["beat_sync"]["shot_length_in_beats_median"] - 4.0) <= 0.3,
          f"got {spec['beat_sync']['shot_length_in_beats_median']}")
    check("bpm ~120", abs(spec["beat_sync"]["bpm"] - 120) <= 3, f"got {spec['beat_sync']['bpm']}")
    check("cuts within 1 frame of a beat", spec["beat_sync"]["within_1_frame_pct"] >= 75,
          f"got {spec['beat_sync']['within_1_frame_pct']}%")

    print("\naudio")
    style = spec["audio_style"] or {}
    check("bed measurable at every cut", style.get("cuts_measurable_pct", 0) >= 99,
          f"got {style.get('cuts_measurable_pct')}%")
    for t, want in TRUTH_AUDIO:
        row = min(spec["transitions"]["list"], key=lambda x: abs(x["t"] - t))
        ev = set((row.get("audio") or {}).get("events") or [])
        if want == "mute_or_duck":
            ok = bool(ev & {"duck", "mute"})
        else:
            ok = want in ev
        check(f"{want} at {t}s", ok, f"got {sorted(ev)}")

    check("no invented whooshes", style.get("whoosh_pct", 100) <= 50, f"got {style.get('whoosh_pct')}%")
    check("no invented gaps", style.get("gap_pct", 100) <= 25, f"got {style.get('gap_pct')}%")

    print("\ncapability registry resolution")
    caps = spec.get("capabilities") or {}
    check("registry validated", caps.get("errors") == [], str(caps.get("errors")))
    check("at least the flash and the whip resolve", caps.get("matched", 0) >= 2, f"{caps.get('matched')}")
    by_type = {}
    for t in trs:
        by_type.setdefault(t["type"], t)
    whip = by_type.get("whip_right") or {}
    check("whip resolves to whip_whoosh", (whip.get("effect") or {}).get("id") == "whip_whoosh",
          str(whip.get("effect") and whip["effect"].get("id")))
    flash = by_type.get("flash") or {}
    fid = (flash.get("effect") or {}).get("id")
    check("flash resolves to a flash capability", fid in ("flash_boom", "flash_punch"), str(fid))
    if flash.get("effect"):
        frag = flash["effect"]["timeline"]
        check("fragment base type is the measured type", frag["transitions"][0]["type"] == flash["type"],
              str(frag["transitions"][0]))
        check("fragment keeps the measured duration",
              abs(frag["transitions"][0]["dur"]["t"] - flash["dur_s"]) < 1e-6,
              f"{frag['transitions'][0]['dur']} vs {flash['dur_s']}")
        check("fragment carries audio the classifier did not measure",
              [s["type"] for s in frag["sfx"]] == ["impact"], str(frag["sfx"]))
    dissolve = by_type.get("dissolve") or {}
    check("dissolve has no registry effect (built-in is enough)", dissolve.get("effect") is None,
          str(dissolve.get("effect")))

    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(pdir, ignore_errors=True)
    if prev_active is not None:
        active.write_text(prev_active)
    elif active.exists() and not a.keep:
        active.unlink()
    if FAILED:
        print("\nFAILED:")
        for f in FAILED:
            print("  -", f)
        sys.exit(1)
    print("\nground truth matched")


if __name__ == "__main__":
    main()
