"""End-to-end smoke test on synthetic footage + a synthetic 128-BPM track.
Run:  python tests/smoke_test.py      (needs ffmpeg + numpy/opencv/pillow)
"""
import json, os, subprocess, sys, tempfile, wave
from pathlib import Path
import numpy as np, cv2

KIT = Path(__file__).resolve().parent.parent
PY = sys.executable
BPM, SR = 128.0, 44100


def force_rmtree(path):
    """Remove a tree even when git objects on Windows are read-only."""
    import shutil, stat
    def onexc(func, p, exc):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError:
            pass
    shutil.rmtree(path, onexc=onexc)


def tool(*args, expect_ok=True):
    r = subprocess.run([PY, str(KIT / "tools" / args[0]), *map(str, args[1:])], capture_output=True, text=True, cwd=KIT)
    try:
        out = json.loads(r.stdout)
    except Exception:
        raise SystemExit(f"{args[0]} gave non-JSON output:\n{r.stdout}\n{r.stderr[-1500:]}")
    if expect_ok and not out.get("ok"):
        raise SystemExit(f"{args[0]} FAILED: {json.dumps(out, indent=1)[:2500]}")
    return out


def make_music(path, dur=26.0):
    n = int(dur * SR)
    y = np.zeros(n, np.float32)
    spb = 60 / BPM
    t = np.arange(int(0.25 * SR)) / SR
    kick = np.sin(2 * np.pi * (45 * t + 90 / 22 * (1 - np.exp(-22 * t)))) * np.exp(-9 * t)
    hat = np.random.default_rng(1).standard_normal(int(0.05 * SR)) * np.exp(-np.arange(int(0.05 * SR)) / (0.008 * SR)) * 0.25
    b = 0
    while b * spb < dur - 0.3:
        s = int(b * spb * SR)
        bar = b // 4
        in_break = 3 <= bar < 5
        if not in_break:
            y[s:s + len(kick)] += kick[:n - s] * 0.9
        h = int((b + 0.5) * spb * SR)
        y[h:h + len(hat)] += hat[:max(0, min(len(hat), n - h))]
        if bar >= 5:
            tt = np.arange(int(spb * SR)) / SR
            bass = np.sin(2 * np.pi * 55 * tt) * 0.8
            seg = y[s:s + len(bass)]
            seg += bass[:len(seg)]
        b += 1
    y = np.clip(y, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((y * 32767).astype("<i2").tobytes())


def make_clips(d):
    specs = {"clipA": "testsrc2=size=1280x720:rate=30:duration=8",
             "clipB": "mandelbrot=size=1280x720:rate=30",
             "clipC": "testsrc2=size=1080x1920:rate=25:duration=8"}
    out = []
    for name, src in specs.items():
        p = d / f"{name}.mp4"
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", src, "-t", "8", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(p)]
        subprocess.run(cmd, check=True)
        out.append(p)
    return out


def make_reference(path, music_wav):
    tmp = path.with_suffix(".silent.mp4")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 30, (360, 640))
    rng = np.random.default_rng(3)
    bases = []
    for col in ((200, 60, 40), (40, 200, 70), (50, 80, 220), (210, 190, 40)):
        b = np.zeros((640, 360, 3), np.uint8); b[:] = col
        cv2.circle(b, (int(rng.integers(80, 280)), int(rng.integers(150, 500))), 90, (255 - col[0], 255 - col[1], 255 - col[2]), -1)
        bases.append(b)
    spb = 60 / BPM
    shot_frames = int(round(spb * 30 * 2))
    for f in range(int(12 * 30)):
        k = f // shot_frames
        img = bases[k % 4].copy()
        z = 1 + 0.002 * (f % shot_frames) * (1 if k % 2 else 0)
        M = cv2.getRotationMatrix2D((180, 320), 0, z)
        vw.write(cv2.warpAffine(img, M, (360, 640)))
    vw.release()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp), "-i", str(music_wav), "-t", "12", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", str(path)], check=True)
    tmp.unlink()


def main():
    d = Path(tempfile.mkdtemp(prefix="vedit_smoke_"))
    music = d / "track.wav"
    make_music(music)
    clips = make_clips(d)
    ref = d / "ref.mp4"
    make_reference(ref, music)
    name = "smoke"
    shutil_rm = KIT / "projects" / name
    if shutil_rm.exists():
        force_rmtree(shutil_rm)
    print("doctor:", tool("doctor.py")["env"].get("nvenc_works"))
    tool("state.py", "init", name)
    fi = tool("footage_index.py", *clips)
    print("footage:", {k: (v["scenes"], v["usable_s"]) for k, v in fi["sources"].items()})
    m = tool("music_analyze.py", music)
    print(f"music: bpm={m['bpm']} (true {BPM}) beats={m['beats']} conf={m['beat_confidence']}/{m['downbeat_confidence']} drops={m['drop_candidates']}")
    assert abs(m["bpm"] - BPM) < 1.5, "bpm off"
    r = tool("reference_analyze.py", ref)
    print("reference pacing:", r["summary"]["pacing"], r["transition_counts"], r["summary"]["beat_sync"])
    ra = tool("music_analyze.py", "--from-reference")
    assert ra["audio_origin"] == "reference" and abs(ra["bpm"] - BPM) < 1.5, ra
    print("reference audio ->", ra["audio_origin"], ra["bpm"])
    tool("music_analyze.py", music)
    P = KIT / "projects" / name
    mj = json.loads((P / "analysis" / "music.json").read_text())
    tl = json.loads((KIT / "examples" / "timeline.example.json").read_text())
    (d / "draft.json").write_text(json.dumps(tl))
    tool("state.py", "new-version", "--from-file", d / "draft.json")
    v = tool("timeline_validate.py")
    print("validate warnings:", v["warnings"])
    print("table:", [(c["id"], c["start"], c.get("off_beat_ms")) for c in v["table"]])
    rr = tool("timeline_render.py", "--scale", 0.25)
    print("render:", rr["frames"], "frames in", rr["seconds"], "s", rr["size"])
    rv = tool("render_review.py")
    print("review sync:", rv["beat_sync_measured"], "audio:", rv["audio"])
    for i in rv["issues"]:
        print("  issue:", i)
    tool("state.py", "present")
    bad = tool("state.py", "new-version", expect_ok=False)
    assert not bad["ok"], "gate failed: new-version without authorization must be refused"
    tool("state.py", "feedback", "cut faster in the second half")
    tool("state.py", "authorize-revision")
    tool("state.py", "new-version")
    ap = tool("state.py", "approve", "--version", 1, "--allow-older")
    print("approved:", ap["approved_version"], "superseded:", ap["superseded"])
    print("status:", tool("state.py", "status")["stage"])
    ex = tool("export_final.py")
    print("final:", ex)
    print("SMOKE OK ->", P)


if __name__ == "__main__":
    main()