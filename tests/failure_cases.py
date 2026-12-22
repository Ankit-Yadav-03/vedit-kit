"""Failure-mode regression tests: no GPU needed, every case must return clean JSON.

Run: python tests/failure_cases.py
Projects are created under projects/_failure_<pid>_* and removed at the end.
"""
import hashlib, json, os, shutil, stat, subprocess, sys, tempfile, wave
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parent.parent
PY = sys.executable
PROJECTS = KIT / "projects"
STATE = PROJECTS / ".active"
sys.path.insert(0, str(KIT / "tools"))


def force_rmtree(path):
    p = Path(path)
    if not p.exists():
        return
    def onexc(func, q, exc):
        try:
            os.chmod(q, stat.S_IWRITE)
            func(q)
        except OSError:
            pass
    shutil.rmtree(p, onexc=onexc)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tool(*args, expect_ok=None):
    """Run a tool and require clean JSON; optionally assert ok true/false."""
    argv = [str(KIT / "tools" / str(args[0])), *map(str, args[1:])]
    # state.py attaches --project to the root parser, so it must precede the subcommand.
    if args[0] == "state.py" and "--project" in argv:
        i = argv.index("--project")
        proj = argv[i + 1]
        del argv[i:i + 2]
        argv[1:1] = ["--project", proj]
    r = subprocess.run([PY, *argv], capture_output=True, text=True, cwd=KIT)
    try:
        out = json.loads(r.stdout)
    except Exception:
        raise AssertionError(
            f"{args[0]} produced non-JSON output (traceback?)\n"
            f"STDOUT:\n{r.stdout[-3000:]}\nSTDERR:\n{r.stderr[-3000:]}")
    if expect_ok is True and not out.get("ok"):
        raise AssertionError(f"{args[0]} unexpectedly failed: {json.dumps(out)[:2500]}")
    if expect_ok is False and out.get("ok"):
        raise AssertionError(f"{args[0]} unexpectedly succeeded: {json.dumps(out)[:2500]}")
    return out


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, args)], check=True)


def run_case(name, fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        print(f"FAIL {name}: {e}")
        raise
    print(f"ok   {name}")


class Ctx:
    """One isolated project per case group."""

    def __init__(self, prefix):
        self.name = f"_failure_{os.getpid()}_{prefix}"
        self.dir = PROJECTS / self.name
        if self.dir.exists():
            force_rmtree(self.dir)
        out = tool("state.py", "init", self.name)
        assert out["ok"], out

    def arg(self):
        return ["--project", self.name]

    def write_tl(self, filename, clips, transitions=None, output=(108, 192), fps=30):
        tl = {"output": {"width": output[0], "height": output[1], "fps": fps},
              "music": {}, "clips": clips}
        if transitions:
            tl["transitions"] = transitions
        p = self.dir / filename
        p.write_text(json.dumps(tl), encoding="utf-8")
        return p

    def timeline(self, clips, **kw):
        return self.write_tl("timeline.json", clips, **kw)


def make_clip(path, seconds=3.0, size="320x240", rate=30, source="testsrc2"):
    ffmpeg("-f", "lavfi", "-i", f"{source}=size={size}:rate={rate}",
           "-t", seconds, "-c:v", "libx264", "-pix_fmt", "yuv420p", path)


def make_silent_wav(path, seconds=3.0, rate=44100):
    n = int(seconds * rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * n)


# ------------------------------- cases -------------------------------
def case_duplicate_filenames(root):
    d = Path(tempfile.mkdtemp(prefix="vedit_dupe_", dir=root))
    (d / "a").mkdir(); (d / "b").mkdir()
    make_clip(d / "a" / "clip.mp4", 2.0, source="testsrc2")
    make_clip(d / "b" / "clip.mp4", 2.0, source="mandelbrot")
    ctx = Ctx("dup")
    out = tool("footage_index.py", d / "a" / "clip.mp4", d / "b" / "clip.mp4", *ctx.arg())
    ids = sorted(out["sources"])
    assert len(ids) == 2, ids
    assert "clip" in ids, ids
    assert any(i.startswith("clip_") and i != "clip" for i in ids), ids
    foot = json.loads((ctx.dir / "analysis" / "footage.json").read_text())
    hashes = []
    for sid in ids:
        rec = foot["sources"][sid]
        src = ctx.dir / rec["path"]
        assert src.exists(), src
        h = sha(src)
        assert h == rec["sha256"], (sid, h, rec["sha256"])
        hashes.append(h)
    assert len(set(hashes)) == 2, hashes


def case_silent_music_and_missing_music(root):
    d = Path(tempfile.mkdtemp(prefix="vedit_silent_", dir=root))
    wav = d / "silence.wav"
    make_silent_wav(wav)
    clip = d / "c.mp4"
    make_clip(clip, 3.0)

    ctx = Ctx("silent")
    fi = tool("footage_index.py", clip, *ctx.arg())
    sid = next(iter(fi["sources"]))
    m = tool("music_analyze.py", wav, *ctx.arg())
    assert m["beats"] == 0, m
    assert m["beat_confidence"] == 0, m
    assert m["silent"] is True, m
    beat_tl = ctx.timeline([{"id": "a", "src": sid, "src_in": 0, "dur": {"beats": 4}}])
    bad = tool("timeline_validate.py", "--file", beat_tl, *ctx.arg(), expect_ok=False)
    msg = " ".join(bad.get("errors", []))
    assert "beat" in msg.lower() and "grid" in msg.lower(), bad

    ctx2 = Ctx("nomusic")
    fi2 = tool("footage_index.py", clip, *ctx2.arg())
    sid2 = next(iter(fi2["sources"]))
    assert not (ctx2.dir / "analysis" / "music.json").exists()
    beat_tl2 = ctx2.timeline([{"id": "a", "src": sid2, "src_in": 0, "dur": {"beats": 4}}])
    bad2 = tool("timeline_validate.py", "--file", beat_tl2, *ctx2.arg(), expect_ok=False)
    msg2 = " ".join(bad2.get("errors", []))
    assert "beat" in msg2.lower() and "grid" in msg2.lower(), bad2


def case_transition_validation(root):
    d = Path(tempfile.mkdtemp(prefix="vedit_trans_", dir=root))
    clip = d / "c.mp4"
    make_clip(clip, 3.0)
    ctx = Ctx("trans")
    fi = tool("footage_index.py", clip, *ctx.arg())
    sid = next(iter(fi["sources"]))
    dur = fi["sources"][sid]["dur"]

    long_tl = ctx.write_tl("long.json",
                           [{"id": "a", "src": sid, "src_in": 0, "dur": {"t": 0.2}},
                            {"id": "b", "src": sid, "src_in": 0.5, "dur": {"t": 0.2}}],
                           [{"after": "a", "type": "dissolve", "dur": {"t": 0.5}}])
    bad = tool("timeline_validate.py", "--file", long_tl, *ctx.arg(), expect_ok=False)
    msg = " ".join(bad.get("errors", []))
    assert "longer than an adjacent clip" in msg, bad

    handle_tl = ctx.write_tl("handle.json",
                             [{"id": "a", "src": sid, "src_in": dur - 0.3, "dur": {"t": 0.3}},
                              {"id": "b", "src": sid, "src_in": 0.3, "dur": {"t": 0.3}}],
                             [{"after": "a", "type": "dissolve", "dur": {"t": 0.3}}])
    warn = tool("timeline_validate.py", "--file", handle_tl, *ctx.arg(), expect_ok=True)
    w = " ".join(warn.get("warnings", []))
    assert "handle frames" in w, warn


def case_vfr_and_hdr(root):
    d = Path(tempfile.mkdtemp(prefix="vedit_feat_", dir=root))
    vfr = d / "vfr.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=4",
           "-vf", "select='not(eq(mod(n\\,7)\\,3))'", "-fps_mode", "vfr",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", vfr)
    hdr = d / "hdr.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=2",
           "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-color_trc", "arib-std-b67", "-color_primaries", "bt2020", "-colorspace", "bt2020nc",
           "-x264-params", "colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc", hdr)

    ctx = Ctx("feat")
    out = tool("footage_index.py", vfr, hdr, *ctx.arg())
    foot = json.loads((ctx.dir / "analysis" / "footage.json").read_text())
    warnings = " ".join(w for rec in foot["sources"].values() for w in rec.get("warnings", []))
    assert "variable frame rate" in warnings, warnings
    assert "HDR source" in warnings, warnings
    vfr_rec = next(r for r in foot["sources"].values() if r["vfr"])
    assert vfr_rec["render_source"].endswith(".cfr.mp4"), vfr_rec
    assert (ctx.dir / vfr_rec["render_source"]).exists(), vfr_rec


def case_invalid_timelines(root):
    d = Path(tempfile.mkdtemp(prefix="vedit_invalid_", dir=root))
    clip = d / "c.mp4"
    make_clip(clip, 3.0)
    ctx = Ctx("invalid")
    fi = tool("footage_index.py", clip, *ctx.arg())
    sid = next(iter(fi["sources"]))

    bad_json = ctx.dir / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    bad = tool("timeline_validate.py", "--file", bad_json, *ctx.arg(), expect_ok=False)
    assert "invalid JSON" in bad.get("error", ""), bad

    unknown_src = ctx.write_tl("unknown_src.json",
                               [{"id": "a", "src": "no_such_source", "src_in": 0, "dur": {"t": 0.5}}])
    bad = tool("timeline_validate.py", "--file", unknown_src, *ctx.arg(), expect_ok=False)
    assert "unknown src" in " ".join(bad.get("errors", [])), bad

    unknown_trans = ctx.write_tl("unknown_trans.json",
                                 [{"id": "a", "src": sid, "src_in": 0, "dur": {"t": 0.5}},
                                  {"id": "b", "src": sid, "src_in": 0.5, "dur": {"t": 0.5}}],
                                 [{"after": "a", "type": "not_a_transition", "dur": {"t": 0.2}}])
    bad = tool("timeline_validate.py", "--file", unknown_trans, *ctx.arg(), expect_ok=False)
    assert "unknown transition" in " ".join(bad.get("errors", [])), bad

    underscan = ctx.write_tl("underscan.json",
                             [{"id": "a", "src": sid, "src_in": 0, "dur": {"t": 0.5},
                               "zoom": [{"p": 0, "s": 0.8}]}])
    bad = tool("timeline_validate.py", "--file", underscan, *ctx.arg(), expect_ok=False)
    assert "below 1.0" in " ".join(bad.get("errors", [])), bad

    speed = ctx.write_tl("speed.json",
                         [{"id": "a", "src": sid, "src_in": 0, "dur": {"t": 0.5}, "speed_fit": True}])
    bad = tool("timeline_validate.py", "--file", speed, *ctx.arg(), expect_ok=False)
    assert "requires src_out" in " ".join(bad.get("errors", [])), bad


def case_music_automation(root):
    """`music.lowpass`/`duck` and `motion_blur` are read straight off the timeline by the mixer and
    the blur pass, so an authoring typo used to render as nothing at all. It must be loud now."""
    d = Path(tempfile.mkdtemp(prefix="vedit_automation_", dir=root))
    clip = d / "c.mp4"
    make_clip(clip, 3.0)
    ctx = Ctx("automation")
    fi = tool("footage_index.py", clip, *ctx.arg())
    sid = next(iter(fi["sources"]))
    clips = [{"id": "a", "src": sid, "src_in": 0, "dur": {"t": 1.0}}]

    def tl_with(name, music, blur=None):
        tl = {"output": {"width": 108, "height": 192, "fps": 30}, "music": music, "clips": clips}
        if blur is not None:
            tl["motion_blur"] = blur
        p = ctx.dir / name
        p.write_text(json.dumps(tl), encoding="utf-8")
        return p

    cases = {
        "duck_missing_at.json": ({"duck": [{"dur": {"t": 0.2}}]}, None, "missing 'at'"),
        "duck_gain.json": ({"duck": [{"at": {"t": 0.5}, "dur": {"t": 0.2}, "gain_db": 5}]}, None, "gain_db must be -60..0"),
        "lowpass_cutoff.json": ({"lowpass": [{"at": {"t": 0.2}, "dur": {"t": 0.2}, "cutoff": 90000}]}, None,
                                "cutoff must be 20..20000"),
        "bad_fade.json": ({"fade_in": -1}, None, "fade_in must be"),
        "blur_samples.json": ({}, {"samples": "four"}, "samples must be an integer"),
        "music_not_object.json": (["not", "an", "object"], None, "music must be an object"),
    }
    for name, (music, blur, needle) in cases.items():
        bad = tool("timeline_validate.py", "--file", tl_with(name, music, blur), *ctx.arg(), expect_ok=False)
        assert needle in " ".join(bad.get("errors", [])), (name, bad)

    # A typo'd key is not silently ignored either - it is a warning, so a valid plan still passes.
    ok = tool("timeline_validate.py", "--file",
              tl_with("typo.json", {"ducks": [{"at": {"t": 0.5}, "dur": {"t": 0.2}}], "gain_db": 0},
                      {"samples": 4, "shutters": 0.5}), *ctx.arg(), expect_ok=True)
    w = " ".join(ok.get("warnings", []))
    assert "unknown key 'ducks'" in w and "unknown key 'shutters'" in w, ok

    # The grade key list in _timeline must match the renderer's defaults, or this check lies.
    from _timeline import GRADE_KEYS  # noqa: PLC0415
    from timeline_render import GRADE_DEFAULT  # noqa: PLC0415
    assert set(GRADE_KEYS) == set(GRADE_DEFAULT), (set(GRADE_KEYS) ^ set(GRADE_DEFAULT))

    grade_tl = ctx.dir / "grade_typo.json"
    grade_tl.write_text(json.dumps({"output": {"width": 108, "height": 192, "fps": 30},
                                    "grade": {"saturaton": 1.2},
                                    "grade_keys": [{"at": {"t": 0.2}, "set": {"exposur": 0.2}}],
                                    "clips": clips}), encoding="utf-8")
    g = tool("timeline_validate.py", "--file", grade_tl, *ctx.arg(), expect_ok=True)
    gw = " ".join(g.get("warnings", []))
    assert "unknown key 'saturaton'" in gw and "unknown key 'exposur'" in gw, g


def setup_render_project(root, prefix):
    d = Path(tempfile.mkdtemp(prefix=f"vedit_{prefix}_", dir=root))
    clip = d / "c.mp4"
    make_clip(clip, 2.0)
    ctx = Ctx(prefix)
    fi = tool("footage_index.py", clip, *ctx.arg())
    sid = next(iter(fi["sources"]))
    tl = ctx.write_tl("draft.json",
                      [{"id": "a", "src": sid, "src_in": 0, "dur": {"t": 1.0}}],
                      output=(216, 384))
    tool("state.py", "new-version", "--from-file", tl, *ctx.arg())
    rr = tool("timeline_render.py", "--scale", "0.5", *ctx.arg())
    assert rr["ok"] and rr["frames"] == 30, rr
    rv = tool("render_review.py", *ctx.arg())
    assert rv["canonical_preview"] is True, rv
    assert (ctx.dir / "renders" / "v001.review.json").exists()
    return ctx, rv


def case_review_hash_and_high_issues(root):
    ctx, rv = setup_render_project(root, "review")
    preview = ctx.dir / "renders" / "v001.preview.mp4"

    # Review must record hashes of exactly what it measured.
    assert rv["preview_sha"] == sha(preview), rv
    rec = json.loads((ctx.dir / "renders" / "v001.review.json").read_text())
    assert rec["preview_sha"] == sha(preview) and rec["timeline_sha"] == sha(ctx.dir / "timeline" / "v001.json"), rec
    assert isinstance(rec.get("high_count"), int), rec

    # Make the preview shorter than the timeline -> the review must raise a high-severity issue.
    cut = ctx.dir / "cut.mp4"
    ffmpeg("-i", preview, "-t", "0.4", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "24", "-c:a", "aac", cut)
    cut.replace(preview)
    rv2 = tool("render_review.py", *ctx.arg())
    high = [i for i in rv2["issues"] if i.get("sev") == "high"]
    assert high, rv2
    assert rv2["high_count"] == len(high), rv2

    refused = tool("state.py", "present", *ctx.arg(), expect_ok=False)
    assert "high-severity" in refused.get("error", ""), refused
    accepted = tool("state.py", "present", "--accept-issues", "duration cut for test", *ctx.arg())
    assert accepted["accepted_issues"], accepted
    assert accepted["accept_issues_reason"] == "duration cut for test", accepted
    st = json.loads((ctx.dir / "vedit.json").read_text())
    assert any(e.get("event") == "issues_accepted" and e.get("reason") == "duration cut for test"
               for e in st["history"]), st["history"]

    # Stale review: change the preview after review, present must refuse.
    with open(preview, "ab") as f:
        f.write(b"tampered")
    stale = tool("state.py", "present", *ctx.arg(), expect_ok=False)
    assert "preview changed after the review" in stale.get("error", ""), stale


def case_approve_non_current(root):
    ctx, rv = setup_render_project(root, "approve")
    tool("state.py", "present", *ctx.arg())
    tool("state.py", "feedback", "test feedback", *ctx.arg())
    tool("state.py", "authorize-revision", *ctx.arg())
    tool("state.py", "new-version", *ctx.arg())

    refused = tool("state.py", "approve", "--version", "1", *ctx.arg(), expect_ok=False)
    assert "not the current version" in refused.get("error", ""), refused
    ok = tool("state.py", "approve", "--version", "1", "--allow-older", *ctx.arg())
    assert ok["approved_version"] == 1, ok
    assert ok["superseded"] == [2], ok
    st = json.loads((ctx.dir / "vedit.json").read_text())
    assert st["current_version"] == 1, st
    assert st["versions"]["2"]["status"] == "superseded", st


def case_lut_audio_and_reverse(root):
    """Phase-5 additions: .cube LUT sampling, clip sync sound, loudness target, reverse playback."""
    import timeline_render as R
    from _common import Project, load_json
    from _timeline import build_plan

    d = Path(tempfile.mkdtemp(prefix="vedit_newfeat_", dir=root))
    av = d / "av.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30",
           "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
           "-t", "2.0", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", av)
    ctx = Ctx("newfeat")
    fi = tool("footage_index.py", av, *ctx.arg())
    sid = next(iter(fi["sources"]))
    foot = load_json(ctx.dir / "analysis" / "footage.json")
    src = ctx.dir / foot["sources"][sid]["render_source"]
    proj = Project(ctx.dir)
    out_tl = {"width": 108, "height": 192, "fps": 30}

    def plan_for(clips, music=None, extra=None):
        tl = {"output": out_tl, "music": music or {}, "clips": clips, **(extra or {})}
        return build_plan(tl, foot, None, proj)

    # --- .cube: a 2x2x2 grid that inverts RGB; trilinear interpolation must be exact between corners
    cube = ctx.dir / "invert.cube"
    cube.write_text("LUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n" + "\n".join(
        f"{1-r} {1-g} {1-b}" for b in (0, 1) for g in (0, 1) for r in (0, 1)) + "\n", encoding="utf-8")
    img = np.random.default_rng(3).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    g = R.Grader({"grade": {"lut": {"path": str(cube)}}, "grade_keys": []})
    out = g.apply(img, g.base, 0)
    assert np.abs(out.astype(int) - (255 - img.astype(int))).max() <= 2, "LUT is not a clean trilinear inversion"
    g0 = R.Grader({"grade": {"lut": {"path": str(cube), "mix": 0.0}}, "grade_keys": []})
    assert np.array_equal(g0.apply(img, g0.base, 0), img), "lut.mix 0 must be a no-op"

    bad = ctx.dir / "bad.cube"
    bad.write_text("LUT_3D_SIZE 3\n0 0 0\n", encoding="utf-8")
    try:
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            R.load_cube(bad)
        raise AssertionError("a truncated .cube must not load")
    except SystemExit:
        pass

    _, err, _ = plan_for([{"id": "a", "src": sid, "src_in": 0.0, "dur": {"t": 1.0}}],
                         extra={"grade": {"lut": {"path": "nope.cube"}}})
    assert any("not found in the project" in e for e in err), err
    _, err, _ = plan_for([{"id": "a", "src": sid, "src_in": 0.0, "dur": {"t": 1.0}}],
                         extra={"grade": {"lut": {"path": "sources/x.mp4"}}})
    assert any(".cube" in e for e in err), err
    _, err, _ = plan_for([{"id": "a", "src": sid, "src_in": 0.0, "dur": {"t": 1.0}}],
                         extra={"grade": {"lut": {"path": "x.cube", "mix": 2}}})
    assert any("mix must be a number in 0..1" in e for e in err), err

    # --- loudness target validation and the real measurement
    _, err, _ = plan_for([{"id": "a", "src": sid, "src_in": 0.0, "dur": {"t": 1.0}}],
                         music={"loudness_lufs": 0})
    assert any("loudness_lufs must be a number in -40..-5" in e for e in err), err
    _, err, warn = plan_for([{"id": "a", "src": sid, "src_in": 0.0, "dur": {"t": 1.0}}],
                            music={"loudness_lufss": -14})
    assert not err and any("unknown key 'loudness_lufss'" in w for w in warn), (err, warn)

    clip = {"id": "a", "src": sid, "src_in": 0.4, "dur": {"t": 1.0}, "audio": {"gain_db": -6}}
    plan, err, _ = plan_for([clip], music={"loudness_lufs": -18, "gain_db": -18})
    assert not err, err
    wav = ctx.dir / "mix.wav"
    mus = {"source": foot["sources"][sid]["path"], "duration": 2.0}
    info = R.mix_audio(plan, mus, proj, 0.0, plan["total_frames"] / 30.0, str(wav), {sid: src})
    assert [c["clip"] for c in info["clip_audio"]] == ["a"], info
    assert info["achieved_lufs"] is not None and abs(info["achieved_lufs"] + 18) <= 1.5, info
    assert info["true_peak_db"] is not None and info["true_peak_db"] <= -0.9, info

    # clip audio can be turned on with no music at all, and is not silent
    plan2, err, _ = plan_for([{"id": "a", "src": sid, "src_in": 0.4, "dur": {"t": 1.0},
                               "audio": {"gain_db": -3}}], music={})
    assert not err, err
    wav2 = ctx.dir / "clipaudio.wav"
    info2 = R.mix_audio(plan2, None, proj, 0.0, 1.0, str(wav2), {sid: src})
    with wave.open(str(wav2), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    assert info2["clip_audio"] and np.sqrt(np.mean((pcm / 32768.0) ** 2)) > 0.01, info2

    # --- clip audio rules
    _, err, _ = plan_for([{"id": "a", "src": sid, "src_in": 0.4, "dur": {"t": 1.0},
                           "audio": {"gain_db": 40}}])
    assert any("audio.gain_db must be" in e for e in err), err
    _, err, warn = plan_for([{"id": "a", "src": sid, "src_in": 0.4, "dur": {"t": 1.0},
                              "audio": {"vol": 3}}])
    assert not err and any("unknown key 'vol'" in w for w in warn), (err, warn)
    _, err, _ = plan_for([{"id": "a", "src": sid, "src_in": 0.4, "dur": {"t": 1.0},
                           "speed": [{"p": 0, "v": 1.0}, {"p": 1, "v": 1.5}], "audio": {"gain_db": 0}}])
    assert any("cannot follow speed keyframes" in e for e in err), err

    # --- reverse playback
    plan3, err, _ = plan_for([{"id": "a", "src": sid, "src_in": 1.5, "dur": {"t": 0.5}, "speed": -1}])
    assert not err, err
    assert plan3["clips"][0].src_out < plan3["clips"][0].src_in, "reverse must consume source backwards"
    _, err, _ = plan_for([{"id": "a", "src": sid, "src_in": 1.5, "dur": {"t": 0.5}, "speed": -1,
                           "interp": "flow"}])
    assert any("interp 'flow'" in e for e in err), err
    _, err, _ = plan_for([{"id": "a", "src": sid, "src_in": 0.2, "dur": {"t": 1.0}, "speed": -1}])
    assert any("before source time 0" in e for e in err), err
    _, err, _ = plan_for([{"id": "a", "src": sid, "src_in": 0.4, "dur": {"t": 1.0},
                           "speed": [{"p": 0, "v": 1}, {"p": 1, "v": -1}]}])
    assert any("crosses zero" in e for e in err), err

    # a reverse clip with sync audio: the mixer must not fail (areverse), and must be audible
    plan4, err, _ = plan_for([{"id": "a", "src": sid, "src_in": 1.5, "dur": {"t": 0.5}, "speed": -1,
                               "audio": {"gain_db": 0}}])
    assert not err, err
    wav3 = ctx.dir / "reverse.wav"
    info3 = R.mix_audio(plan4, None, proj, 0.0, 0.5, str(wav3), {sid: src})
    assert info3["clip_audio"] and info3["clip_audio"][0]["reverse"], info3


def main():
    root = Path(tempfile.mkdtemp(prefix="vedit_failure_"))
    old_active = STATE.read_text(encoding="utf-8") if STATE.exists() else None
    created = []
    try:
        for name, fn in [
            ("duplicate filenames from two folders", lambda: case_duplicate_filenames(root)),
            ("silent music + missing music beat specs", lambda: case_silent_music_and_missing_music(root)),
            ("transition length/handles", lambda: case_transition_validation(root)),
            ("VFR + HDR footage", lambda: case_vfr_and_hdr(root)),
            ("invalid timelines", lambda: case_invalid_timelines(root)),
            ("music/blur automation typos", lambda: case_music_automation(root)),
            ("lut, clip audio, loudness, reverse", lambda: case_lut_audio_and_reverse(root)),
            ("review hashes + high issues + stale preview", lambda: case_review_hash_and_high_issues(root)),
            ("approve non-current version", lambda: case_approve_non_current(root)),
        ]:
            before = set(PROJECTS.glob("_failure_*"))
            run_case(name, fn)
            created += list(set(PROJECTS.glob("_failure_*")) - before)
    finally:
        for p in set(created) | set(PROJECTS.glob(f"_failure_{os.getpid()}_*")):
            force_rmtree(p)
        if old_active is not None:
            STATE.write_text(old_active, encoding="utf-8")
        else:
            STATE.unlink(missing_ok=True)
        force_rmtree(root)
    print("FAILURE CASES OK")


if __name__ == "__main__":
    main()
