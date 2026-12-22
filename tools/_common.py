"""Shared helpers for the vedit toolchain. Pure stdlib + numpy/opencv at call time."""
import hashlib, json, math, os, re, subprocess, sys, tempfile, time
from contextlib import contextmanager
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
KIT = TOOLS.parent
PROJECTS = KIT / "projects"
FFMPEG = os.environ.get("VEDIT_FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("VEDIT_FFPROBE", "ffprobe")


# ---------- output / errors ----------
def ffmpeg_encoders():
    """Encoder names ffmpeg lists, as one string (cached per process)."""
    global _ENCODERS
    try:
        return _ENCODERS
    except NameError:
        pass
    try:
        _ENCODERS = subprocess.run([FFMPEG, "-hide_banner", "-encoders"],
                                   capture_output=True, text=True).stdout
    except OSError:
        _ENCODERS = ""
    return _ENCODERS


def nvenc_works():
    """True only when h264_nvenc is listed *and* a 0.2 s test encode succeeds.

    Listed is not enough: ffmpeg ships the encoder in builds without a usable GPU/driver, and the
    failure then surfaces minutes into a render. A real encode is the only honest check.
    """
    global _NVENC
    try:
        return _NVENC
    except NameError:
        pass
    _NVENC = False
    if "h264_nvenc" in ffmpeg_encoders():
        try:
            t = subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i",
                                "color=c=black:s=256x256:d=0.2",
                                "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True)
            _NVENC = t.returncode == 0
        except OSError:
            _NVENC = False
    return _NVENC


def emit(obj, code=0):
    print(json.dumps(obj, indent=1, ensure_ascii=False))
    sys.exit(code)


def die(msg, **kw):
    emit({"ok": False, "error": msg, **kw}, 1)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ---------- json ----------
def load_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        die(f"invalid JSON in {p}: {e}")


def save_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1, ensure_ascii=False)
        # Windows can transiently deny replacing a file held open by a reader
        # (indexer, antivirus, cloud sync); retry briefly instead of tracebacking.
        for attempt in range(8):
            try:
                os.replace(tmp, p)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except OSError as e:
        die(f"cannot write {p} (file is locked or inaccessible): {e}")
    finally:
        try:
            Path(tmp).unlink(missing_ok=True)
        except OSError:
            pass


def sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        n = 0
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
            n += len(b)
            if limit and n >= limit:
                break
    return h.hexdigest()


# ---------- project ----------
class Project:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.state_file = self.root / "vedit.json"

    def p(self, *a):
        return self.root.joinpath(*a)

    def rel(self, path):
        return Path(path).resolve().relative_to(self.root).as_posix()

    def timeline_path(self, v):
        return self.p("timeline", f"v{int(v):03d}.json")

    def render_path(self, v, kind="preview"):
        return self.p("renders", f"v{int(v):03d}.{kind}.mp4")

    def state(self):
        st = load_json(self.state_file)
        if st is None:
            die("not a vedit project (vedit.json missing); run state.py init")
        return st

    def save_state(self, st):
        save_json(self.state_file, st)

    @contextmanager
    def locked(self, stale_after=600):
        """Exclusive, crash-tolerant project lock for vedit.json read-modify-write operations.

        The lock is deliberately short-lived: callers must not hold it while rendering.
        A lock left by a crashed process can be reclaimed after ten minutes.
        """
        path = self.p(".lock")
        self.root.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump({"pid": os.getpid(), "time": time.time()}, f)
                break
            except FileExistsError:
                try:
                    age = time.time() - path.stat().st_mtime
                except FileNotFoundError:
                    continue
                if age > stale_after:
                    try:
                        path.unlink()
                    except FileNotFoundError:
                        pass
                    continue
                owner = "unknown"
                try:
                    owner = json.loads(path.read_text(encoding="utf-8")).get("pid", owner)
                except (OSError, ValueError):
                    pass
                die(f"project is locked by pid {owner}: {path} (stale locks are reclaimed after {stale_after}s)")
        try:
            yield self
        finally:
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    def event(self, st, kind, **kw):
        st.setdefault("history", []).append({"t": int(time.time()), "event": kind, **kw})


def get_project(arg=None):
    p = arg or os.environ.get("VEDIT_PROJECT")
    if not p:
        f = PROJECTS / ".active"
        if f.exists():
            p = f.read_text().strip()
    if not p:
        die("no active project: run `python tools/state.py init <name>` or pass --project")
    path = Path(p)
    if not path.exists():
        path = PROJECTS / p
    if not (path / "vedit.json").exists():
        die(f"not a vedit project: {path}")
    return Project(path)


def add_project_arg(ap):
    ap.add_argument("--project", help="project name or path (default: active project)")


# ---------- ffmpeg ----------
def run(cmd, check=True):
    r = subprocess.run([str(c) for c in cmd], capture_output=True)
    if check and r.returncode != 0:
        tail = r.stderr.decode("utf-8", "replace")[-1500:]
        die(f"command failed: {Path(str(cmd[0])).name}", detail=tail)
    return r


def _frac(s):
    try:
        a, b = s.split("/")
        return float(a) / float(b) if float(b) else 0.0
    except Exception:
        return float(s or 0)


def probe(path):
    r = run([FFPROBE, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path])
    d = json.loads(r.stdout)
    v = next((s for s in d["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in d["streams"] if s["codec_type"] == "audio"), None)
    out = {"duration": float(d["format"].get("duration", 0)), "has_audio": a is not None}
    if v:
        rot = 0
        for sd in v.get("side_data_list", []) or []:
            if "rotation" in sd:
                rot = int(sd["rotation"])
        rot = rot or int(v.get("tags", {}).get("rotate", 0) or 0)
        w, h = int(v["width"]), int(v["height"])
        if abs(rot) in (90, 270):
            w, h = h, w
        avg, r_ = _frac(v.get("avg_frame_rate", "0/1")), _frac(v.get("r_frame_rate", "0/1"))
        out.update(width=w, height=h, fps=round(avg or r_, 4), codec=v.get("codec_name"),
                   pix_fmt=v.get("pix_fmt"), vfr=bool(avg and r_ and abs(avg - r_) / r_ > 0.01),
                   transfer=v.get("color_transfer"), nb_frames=int(v.get("nb_frames") or 0),
                   vduration=float(v.get("duration") or out["duration"]))
    if a:
        out["audio_codec"] = a.get("codec_name")
        out["audio_rate"] = int(a.get("sample_rate", 0))
    return out


def decode_audio(path, start=0.0, dur=None, sr=48000, ch=2, af=None):
    import numpy as np
    cmd = [FFMPEG, "-v", "error", "-ss", f"{max(start, 0):.4f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.4f}"]
    cmd += ["-i", path, "-vn"]
    if af:
        cmd += ["-af", af]
    cmd += ["-f", "f32le", "-ac", str(ch), "-ar", str(sr), "-"]
    r = run(cmd)
    a = np.frombuffer(r.stdout, dtype=np.float32)
    return a.reshape(-1, ch) if ch > 1 else a


def measure_loudness(path):
    """Integrated LUFS / LRA / true peak of a media file, from ffmpeg's ebur128 summary.

    This is a measurement of a real file, so it is honest about gain-staging; it is not an
    estimate from the plan. Returns Nones when the file has no usable audio.
    """
    out = {"lufs": None, "lra": None, "true_peak_db": None}
    if not Path(path).exists() or Path(path).stat().st_size == 0:
        return out
    r = run([FFMPEG, "-nostats", "-i", str(path), "-filter_complex", "ebur128=peak=true",
             "-f", "null", "-"], check=False)
    txt = r.stderr.decode("utf-8", "replace")
    tail = txt[txt.rfind("Summary:"):] if "Summary:" in txt else ""
    def g(pat):
        m = re.search(pat, tail)
        return float(m.group(1)) if m else None
    out.update(lufs=g(r"I:\s+(-?[\d.]+) LUFS"), lra=g(r"LRA:\s+(-?[\d.]+) LU"),
               true_peak_db=g(r"Peak:\s+(-?[\d.]+) dBFS"))
    return out


# ---------- video scanning ----------
def scan_frames(path, width=192, step=1, max_frames=None):
    """Yield (index, time_s, small_bgr). Sequential decode."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    while True:
        if i % step:
            if not cap.grab():
                break
            i += 1
            continue
        ok, fr = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        h = max(2, int(round(fr.shape[0] * width / fr.shape[1])))
        yield i, i / fps, cv2.resize(fr, (width, h), interpolation=cv2.INTER_AREA)
        i += 1
    cap.release()


def hist_feature(small):
    import cv2
    h = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
    return cv2.normalize(h, h, 1.0, 0.0, cv2.NORM_L1).flatten().astype("float32")


def hist_dists(hists):
    import cv2
    import numpy as np
    d = np.zeros(len(hists))
    for i in range(1, len(hists)):
        d[i] = cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_BHATTACHARYYA)
    return d


def detect_cuts(d, min_gap=5, floor=0.30, diff=None):
    """Hard-cut frame indices from a histogram-distance series (index = first frame of new shot).
    `diff` (mean abs gray difference per frame) catches cuts between shots with similar colour histograms."""
    import numpy as np
    d = np.asarray(d, dtype=float)
    if diff is not None:
        d = np.maximum(d, np.asarray(diff, dtype=float) / 100.0)
    if len(d) < 3:
        return []
    med = float(np.median(d))
    mad = float(np.median(np.abs(d - med))) * 1.4826 + 1e-6
    thr = max(floor, med + 8 * mad)
    cuts = []
    for i in range(1, len(d)):
        if d[i] >= thr and d[i] == d[max(0, i - min_gap):i + min_gap + 1].max():
            if not cuts or i - cuts[-1] >= min_gap:
                cuts.append(i)
    return cuts


def fmt_tc(t):
    m, s = divmod(max(t, 0), 60)
    return f"{int(m):02d}:{s:05.2f}"
