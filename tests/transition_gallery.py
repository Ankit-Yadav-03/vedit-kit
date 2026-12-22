"""Render every transition once and write a labelled gallery sheet for visual checking.
Run: python tests/transition_gallery.py  -> projects/gallery/renders/gallery.jpg
"""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
KIT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KIT / "tools"))
import _capabilities
from _timeline import TRANSITIONS, default_anchor
from contact_sheet import make_sheet

PY = sys.executable


def force_rmtree(path):
    import stat
    def onexc(func, p, exc):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError:
            pass
    shutil.rmtree(path, onexc=onexc)


def tool(*a):
    r = subprocess.run([PY, str(KIT / "tools" / a[0]), *map(str, a[1:])], capture_output=True, text=True, cwd=KIT)
    out = json.loads(r.stdout)
    if not out.get("ok"):
        raise SystemExit(f"{a[0]} failed: {json.dumps(out)[:1500]}")
    return out


d = Path(tempfile.mkdtemp(prefix="vedit_gallery_"))
for n, src in (("clipA", "testsrc2=size=1280x720:rate=30"), ("clipB", "mandelbrot=size=1280x720:rate=30")):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", src, "-t", "8", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(d / f"{n}.mp4")], check=True)
if (KIT / "projects" / "gallery").exists():
    force_rmtree(KIT / "projects" / "gallery")
tool("state.py", "init", "gallery")
tool("footage_index.py", d / "clipA.mp4", d / "clipB.mp4")
types = sorted(TRANSITIONS - {"cut"})
# Registry effects are compositions of the same primitives, so they belong on the same sheet:
# if an expanded effect cannot draw, it must fail here rather than in a real edit.
reg = _capabilities.load()
caps = _capabilities.effect_ids(reg)
entries = [{"type": t} for t in types] + [{"type": eid, "direction": "right"} for eid in caps]
labels = list(types) + caps
anchors = [default_anchor(t) for t in types] + [
    ((reg["effects"][eid]["layers"].get("timing") or {}).get("anchor")
     or default_anchor(_capabilities.base_type(reg["effects"][eid], "right"))) for eid in caps]
tl = {"schema": 1, "output": {"width": 1080, "height": 1920, "fps": 30}, "motion_blur": {"samples": 1},
      "clips": [{"id": f"g{i:02d}", "src": "clipA" if i % 2 == 0 else "clipB", "src_in": 0.5 + (i % 3) * 0.5, "dur": {"t": 1.0}} for i in range(len(entries) + 1)],
      "transitions": [dict(after=f"g{i:02d}", dur={"t": 0.5}, **e) for i, e in enumerate(entries)]}
(d / "draft.json").write_text(json.dumps(tl))
tool("state.py", "new-version", "--from-file", d / "draft.json")
r = tool("timeline_render.py", "--scale", 0.25)
P = KIT / "projects" / "gallery"
# The cut between clip i and i+1 sits at t=i+1 and each transition lasts 0.5 s. An end-anchored
# transition lives entirely *before* that cut, so sampling at the cut would show the new shot
# and prove nothing; sample the middle of the effect instead.
samples = []
for i, anchor in enumerate(anchors):
    cut = i + 1.0
    samples.append(cut - 0.25 if anchor == "end" else cut)
out = make_sheet(P / r["out"], samples, P / "renders" / "gallery.jpg", 7, 160, labels)
print(f"{len(types)} built-in + {len(caps)} registry effects rendered in {r['seconds']}s -> {out}")