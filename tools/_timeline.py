"""Timeline schema, beat resolver and plan builder shared by validate / render / review.

All timing is quantised to integer output frames; beats are the source of truth for cut timing.
"""
import bisect, math
from _common import load_json
import _capabilities

EASE = {
    "linear": lambda x: x,
    "in_quad": lambda x: x * x,
    "out_quad": lambda x: 1 - (1 - x) ** 2,
    "in_out_quad": lambda x: 2 * x * x if x < .5 else 1 - (-2 * x + 2) ** 2 / 2,
    "in_cubic": lambda x: x ** 3,
    "out_cubic": lambda x: 1 - (1 - x) ** 3,
    "in_out_cubic": lambda x: 4 * x ** 3 if x < .5 else 1 - (-2 * x + 2) ** 3 / 2,
    "in_expo": lambda x: 0.0 if x <= 0 else 2 ** (10 * x - 10),
    "out_expo": lambda x: 1.0 if x >= 1 else 1 - 2 ** (-10 * x),
    "in_out_sine": lambda x: -(math.cos(math.pi * x) - 1) / 2,
    "out_back": lambda x: 1 + 2.70158 * (x - 1) ** 3 + 1.70158 * (x - 1) ** 2,
}
DIRS = ("left", "right", "up", "down")
TRANSITIONS = {"cut", "dissolve", "blur_dissolve", "dip_black", "flash", "zoom_in", "zoom_out", "glitch", "spin",
               "shake_cut", "pixelate", "radial_wipe", "iris"} | {f"{k}_{d}" for k in ("whip", "push", "slide", "wipe") for d in DIRS}
FX_TYPES = {"zoom_pulse", "flash", "shake", "chroma"}
SFX_TYPES = {"whoosh", "impact", "riser", "tick"}
TEXT_ANIMS = {"fade", "pop", "slide_up", "typewriter"}
INTERP = {"nearest", "blend", "flow"}

# Which point of a transition sits on the cut/beat.
#   cut   - centred on the boundary (dissolve, dip, flash: the midpoint *is* the change)
#   end   - finishes on the boundary, so the new shot is fully up on the beat (whip/push/slide)
#   start - begins on the boundary, so the motion starts on the beat and resolves after it
ANCHORS = ("cut", "start", "end")
END_ANCHORED_PREFIXES = ("whip_", "push_", "slide_")


def default_anchor(typ):
    """Anchor used when the timeline does not say. Matches measured reference behaviour."""
    return "end" if typ.startswith(END_ANCHORED_PREFIXES) else "cut"


def ease(name, x):
    return EASE[name](min(1.0, max(0.0, x)))


def _keys(spec):
    """The keyed form of a camera spec, or [] when it is a constant (number or [x, y] pair)."""
    return [k for k in spec if isinstance(k, dict)] if isinstance(spec, (list, tuple)) else []


def keyframes(keys, u, field, default):
    """Interpolate [{p, <field>, ease?}] at progress u (held outside the key range).
    A constant spec is returned as-is: a number for zoom/rot, [x, y] for pan."""
    if not keys:
        return default
    if not isinstance(keys, (list, tuple)):
        return float(keys)
    if not isinstance(keys[0], dict):
        if field == "y":
            return float(keys[1]) if len(keys) > 1 else default
        return float(keys[0])
    if u <= keys[0]["p"]:
        return keys[0].get(field, default)
    for a, b in zip(keys, keys[1:]):
        if u <= b["p"]:
            span = (b["p"] - a["p"]) or 1e-9
            e = ease(b.get("ease", "linear"), (u - a["p"]) / span)
            va, vb = a.get(field, default), b.get(field, default)
            return va + (vb - va) * e
    return keys[-1].get(field, default)


class Resolver:
    """Resolves time specs to timeline seconds. Beats live in music time; timeline t = music t - offset."""

    def __init__(self, music, offset=0.0):
        self.offset = offset
        self.music = music or {}
        self.beats = list(self.music.get("beats", []))
        self.downbeats = list(self.music.get("downbeat_idx", []))
        self.marks = dict(self.music.get("marks", {}))
        self.has_beats = len(self.beats) >= 4
        if self.has_beats:
            iv = sorted(b - a for a, b in zip(self.beats, self.beats[1:]))
            self.period = iv[len(iv) // 2]

    def beat_music_t(self, n):
        b = self.beats
        if n <= 0:
            return b[0] + n * self.period
        if n >= len(b) - 1:
            return b[-1] + (n - (len(b) - 1)) * self.period
        i = int(math.floor(n))
        return b[i] + (n - i) * (b[i + 1] - b[i])

    def beat_index(self, music_t):
        b = self.beats
        if music_t <= b[0]:
            return (music_t - b[0]) / self.period
        if music_t >= b[-1]:
            return len(b) - 1 + (music_t - b[-1]) / self.period
        i = bisect.bisect_right(b, music_t) - 1
        return i + (music_t - b[i]) / (b[i + 1] - b[i])

    def t(self, spec):
        """Absolute spec -> timeline seconds."""
        if isinstance(spec, (int, float)):
            return float(spec)
        if "t" in spec:
            v = float(spec["t"])
        else:
            if not self.has_beats:
                raise ValueError("beat/bar/mark spec used but no beat grid (run music_analyze.py)")
            if "beat" in spec:
                v = self.beat_music_t(float(spec["beat"])) - self.offset
            elif "bar" in spec:
                n = float(spec["bar"])
                i = int(math.floor(n))
                if i < 0 or i >= len(self.downbeats):
                    raise ValueError(f"bar {spec['bar']} out of range (0..{len(self.downbeats) - 1})")
                v = self.beat_music_t(self.downbeats[i] + (n - i) * 4) - self.offset
            elif "mark" in spec:
                if spec["mark"] not in self.marks:
                    raise ValueError(f"unknown mark '{spec['mark']}' (have {sorted(self.marks)})")
                v = float(self.marks[spec["mark"]]) - self.offset
            else:
                raise ValueError(f"bad time spec {spec}")
        return v + float(spec.get("plus", 0.0))

    def span(self, start_t, dur_spec):
        """Duration spec -> exact end time (seconds) given the exact start time."""
        if isinstance(dur_spec, (int, float)):
            return start_t + float(dur_spec)
        if "t" in dur_spec:
            return start_t + float(dur_spec["t"])
        if "beats" in dur_spec:
            if not self.has_beats:
                raise ValueError("beats duration used but no beat grid")
            bi = self.beat_index(start_t + self.offset)
            return self.beat_music_t(bi + float(dur_spec["beats"])) - self.offset
        if "bars" in dur_spec:
            bi = self.beat_index(start_t + self.offset)
            return self.beat_music_t(bi + 4 * float(dur_spec["bars"])) - self.offset
        raise ValueError(f"bad duration spec {dur_spec}")

    def beat_times_between(self, t0, t1, every=1.0, downbeats=False):
        """Timeline times of beats (or downbeats) in [t0,t1)."""
        out = []
        if not self.has_beats:
            return out
        idxs = self.downbeats if downbeats else range(len(self.beats))
        step = 1 if downbeats else max(1, int(round(every)))
        sel = list(idxs)[::step] if not downbeats else list(idxs)[::max(1, int(round(every)))]
        for i in sel:
            t = self.beats[i] - self.offset
            if t0 - 1e-6 <= t < t1:
                out.append(t)
        return out


def speed_table(spec, n=2048):
    """Return (p, v, cum) arrays; cum = integral of speed over p in [0,1]."""
    import numpy as np
    p = np.linspace(0, 1, n)
    if spec is None:
        v = np.ones(n)
    elif isinstance(spec, (int, float)):
        v = np.full(n, float(spec))
    else:
        keys = sorted(spec, key=lambda k: k["p"])
        v = np.array([keyframes(keys, float(x), "v", 1.0) for x in p])
    cum = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(p))])
    return p, v, cum


class ClipPlan:
    def __init__(self, c, tl_dur, src_in, t0):
        self.c, self.id, self.src = c, c["id"], c["src"]
        self.t0, self.dur, self.src_in = t0, tl_dur, src_in
        self.interp = c.get("interp", "blend")
        self.zoom, self.pan, self.rot = c.get("zoom"), c.get("pan"), c.get("rot")
        self.focus = c.get("focus", [0.5, 0.5])
        self.grade = c.get("grade")
        self.audio = c.get("audio")
        self.p, self.v, self.cum = speed_table(c.get("speed"))
        self.k = 1.0
        if c.get("speed_fit") and c.get("src_out") is not None and self.cum[-1] > 0:
            self.k = (c["src_out"] - src_in) / (tl_dur * self.cum[-1])
        self.src_consumed = tl_dur * self.cum[-1] * self.k
        self.src_out = src_in + self.src_consumed
        self.anim = any(len(_keys(x)) > 1 for x in (self.zoom, self.pan, self.rot)) or \
            isinstance(c.get("focus", [0.5, 0.5])[0], dict)

    def u(self, t):
        return (t - self.t0) / self.dur

    def speed_at(self, u):
        import numpy as np
        return float(np.interp(min(1, max(0, u)), self.p, self.v)) * self.k

    def src_time(self, u):
        import numpy as np
        if u < 0:
            return self.src_in + self.dur * u * self.speed_at(0)
        if u > 1:
            return self.src_out + self.dur * (u - 1) * self.speed_at(1)
        return self.src_in + self.dur * float(np.interp(u, self.p, self.cum)) * self.k

    def focus_at(self, u):
        f = self.focus
        if f and isinstance(f[0], dict):
            return keyframes(f, u, "x", .5), keyframes(f, u, "y", .5)
        return f[0], f[1]


def camera_checks(c, cid, warn):
    """Check zoom/pan/rotation combinations at every authored key point."""
    points = {0.0, 1.0}
    for field in ("zoom", "pan", "rot"):
        points.update(float(k["p"]) for k in _keys(c.get(field)))
    pan_bad = rot_bad = None
    for p in sorted(points):
        z = float(keyframes(c.get("zoom"), p, "s", 1.0))
        px = float(keyframes(c.get("pan"), p, "x", 0.0))
        py = float(keyframes(c.get("pan"), p, "y", 0.0))
        deg = float(keyframes(c.get("rot"), p, "deg", 0.0))
        margin = (z - 1.0) / 2.0
        if pan_bad is None and (abs(px) > margin or abs(py) > margin):
            pan_bad = (p, z, px, py, margin)
        if rot_bad is None and abs(deg) > 0 and z < 1.0 + 0.02 * abs(deg):
            rot_bad = (p, z, deg)
    if pan_bad:
        p, z, px, py, margin = pan_bad
        warn.append(f"clip {cid}: pan at p={p:g} exceeds (zoom-1)/2 margin "
                    f"(x={px:.3f}, y={py:.3f}, zoom={z:.3f}, margin={margin:.3f})")
    if rot_bad:
        p, z, deg = rot_bad
        warn.append(f"clip {cid}: rotation {deg:.3f}deg at p={p:g} needs zoom >= "
                    f"{1 + 0.02 * abs(deg):.3f}, but zoom is {z:.3f}")


def text_pixel_width(item, W, H):
    """Measure text using the same PIL font/stroke rules as the renderer."""
    from PIL import Image, ImageDraw, ImageFont
    from timeline_render import find_font  # lazy import avoids a module cycle
    px = max(8, int(item.get("size", 0.07) * H))
    font = ImageFont.truetype(find_font(item.get("font", "bold")), px)
    s = item["text"].upper() if item.get("upper") else item["text"]
    sw = int(item.get("stroke", max(2, px // 14)))
    probe = Image.new("RGBA", (4, 4))
    draw = ImageDraw.Draw(probe)
    bb = draw.textbbox((0, 0), s or " ", font=font, stroke_width=sw)
    return bb[2] - bb[0] + 2 * sw + 4


MUSIC_KEYS = ("offset", "gain_db", "fade_in", "fade_out", "lowpass", "duck", "loudness_lufs")
CLIP_AUDIO_KEYS = ("gain_db",)
BLUR_KEYS = ("samples", "shutter")
# Keep in sync with GRADE_DEFAULT in timeline_render (tests/failure_cases.py asserts the sets match):
# the renderer deep-merges the timeline's grade over its defaults, so an unknown key here would
# simply never be applied.
GRADE_KEYS = ("exposure", "contrast", "saturation", "temperature", "tint", "lift", "gamma", "gain",
              "shadows_tint", "highlights_tint", "fade", "vignette", "grain", "bloom",
              "bloom_threshold", "gradient_map", "lut")


def _check_grade(grade, err, warn, project=None):
    if not isinstance(grade, dict):
        err.append("grade must be an object")
        return
    for k in grade:
        if k not in GRADE_KEYS:
            warn.append(f"grade: unknown key '{k}' is never applied (expected {list(GRADE_KEYS)})")
    gm = grade.get("gradient_map")
    if isinstance(gm, dict):
        for k in gm:
            if k not in ("stops", "mix"):
                warn.append(f"grade.gradient_map: unknown key '{k}' is never applied")
    elif gm is not None:
        err.append("grade.gradient_map must be an object {stops, mix}")
    lut = grade.get("lut")
    if lut is not None:
        if not isinstance(lut, dict):
            err.append("grade.lut must be an object {path, mix}")
        else:
            for k in lut:
                if k not in ("path", "mix"):
                    warn.append(f"grade.lut: unknown key '{k}' is never applied (expected path, mix)")
            p = lut.get("path")
            if p is not None:
                if not isinstance(p, str) or not p.strip():
                    err.append(f"grade.lut.path must be a non-empty path to a .cube file (got {p!r})")
                elif not str(p).lower().endswith(".cube"):
                    err.append(f"grade.lut.path must point at a .cube file (got {p!r})")
                elif project is not None and not project.p(p).exists():
                    err.append(f"grade.lut.path not found in the project: {p}")
            mix = lut.get("mix", 1.0)
            if isinstance(mix, bool) or not isinstance(mix, (int, float)) or not 0 <= mix <= 1:
                err.append(f"grade.lut.mix must be a number in 0..1 (got {mix!r})")


def _check_audio_automation(mus, res, err, warn):
    """The mixer reads `music.lowpass`/`music.duck` straight off the timeline, so an authoring
    typo (`"ducks"`, `"start"` instead of `"at"`) would render as nothing at all and nobody would
    notice. These are cheap checks, not an audio model."""
    for k in mus:
        if k not in MUSIC_KEYS:
            warn.append(f"music: unknown key '{k}' is ignored by the mixer (expected {list(MUSIC_KEYS)})")
    g = mus.get("gain_db", 0)
    if isinstance(g, bool) or not isinstance(g, (int, float)) or not -40 <= g <= 12:
        err.append(f"music.gain_db must be a number in -40..12 dB (got {g!r})")
    for k in ("fade_in", "fade_out"):
        v = mus.get(k, 0.0)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
            err.append(f"music.{k} must be a number of seconds >= 0 (got {v!r})")
    lu = mus.get("loudness_lufs")
    if lu is not None and (isinstance(lu, bool) or not isinstance(lu, (int, float))
                           or not -40 <= lu <= -5):
        err.append(f"music.loudness_lufs must be a number in -40..-5 LUFS (got {lu!r}); "
                   "the mixer normalises the whole mix to it and caps true peak at -1 dBTP")
    for name in ("lowpass", "duck"):
        rows = mus.get(name, []) or []
        if not isinstance(rows, list):
            err.append(f"music.{name} must be a list of objects")
            continue
        for n, ev in enumerate(rows):
            where = f"music.{name}[{n}]"
            if not isinstance(ev, dict):
                err.append(f"{where}: must be an object")
                continue
            if "at" not in ev:
                err.append(f"{where}: missing 'at'")
                continue
            try:
                t0 = res.t(ev["at"])
                t1 = res.span(t0, ev.get("dur", {"t": 0.2}))
            except Exception as e:  # noqa
                err.append(f"{where}: cannot resolve its times ({e})")
                continue
            if t1 <= t0:
                err.append(f"{where}: duration must be positive")
            if name == "lowpass":
                c = ev.get("cutoff", 600)
                if isinstance(c, bool) or not isinstance(c, (int, float)) or not 20 <= c <= 20000:
                    err.append(f"{where}: cutoff must be 20..20000 Hz (got {c!r})")
            else:
                d = ev.get("gain_db", -8)
                if isinstance(d, bool) or not isinstance(d, (int, float)) or not -60 <= d <= 0:
                    err.append(f"{where}: gain_db must be -60..0 dB (got {d!r})")
            r = ev.get("ramp", 0.05)
            if isinstance(r, bool) or not isinstance(r, (int, float)) or not 0 <= r <= 2:
                err.append(f"{where}: ramp must be 0..2 s (got {r!r})")


def _check_clip_audio(c, cp, err, warn):
    """`clips[].audio` turns the clip's own sync sound on. Constant speed only: with a speed ramp
    the sound would need stretching per frame, which the mixer cannot do honestly."""
    au = c.get("audio")
    if au is None:
        return
    if not isinstance(au, dict):
        err.append("audio must be an object {gain_db}")
        return
    for k in au:
        if k not in CLIP_AUDIO_KEYS:
            warn.append(f"audio: unknown key '{k}' is never applied (expected {list(CLIP_AUDIO_KEYS)})")
    g = au.get("gain_db", 0)
    if isinstance(g, bool) or not isinstance(g, (int, float)) or not -60 <= g <= 12:
        err.append(f"audio.gain_db must be a number in -60..12 dB (got {g!r})")
    if isinstance(c.get("speed"), list) and len(c["speed"]) > 1:
        err.append("audio cannot follow speed keyframes; use one constant speed or leave the clip silent")
    lo, hi = float(min(cp.v)), float(max(cp.v))
    if lo < 0 < hi:
        err.append("audio has no direction when speed crosses zero")


def _check_motion_blur(blur, err, warn):
    if not isinstance(blur, dict):
        err.append("motion_blur must be an object {samples, shutter}")
        return
    for k in blur:
        if k not in BLUR_KEYS:
            warn.append(f"motion_blur: unknown key '{k}' is ignored (expected {list(BLUR_KEYS)})")
    s = blur.get("samples", 4)
    if isinstance(s, bool) or not isinstance(s, int) or not 1 <= s <= 32:
        err.append(f"motion_blur.samples must be an integer in 1..32 (got {s!r})")
    sh = blur.get("shutter", 0.5)
    if isinstance(sh, bool) or not isinstance(sh, (int, float)) or not 0.05 <= sh <= 2:
        err.append(f"motion_blur.shutter must be a number in 0.05..2 (got {sh!r})")


def build_plan(tl, footage, music, project=None):
    """Resolve a timeline into frame-quantised plan. Returns (plan, errors, warnings)."""
    err, warn = [], []
    out = tl.get("output", {})
    W, H, fps = int(out.get("width", 1080)), int(out.get("height", 1920)), float(out.get("fps", 30))
    mus = tl.get("music", {}) or {}
    if not isinstance(mus, dict):
        err.append("music must be an object {offset, gain_db, fade_in, fade_out, lowpass[], duck[], loudness_lufs}")
        mus = {}
    off = mus.get("offset", 0.0)
    if isinstance(off, dict):
        try:
            off = Resolver(music, 0.0).t(off)
        except Exception as e:  # noqa
            err.append(f"music.offset: {e}")
            off = 0.0
    res = Resolver(music, float(off))
    _check_audio_automation(mus, res, err, warn)
    _check_motion_blur(tl.get("motion_blur", {}) or {}, err, warn)
    _check_grade(tl.get("grade", {}) or {}, err, warn, project)
    plan = dict(W=W, H=H, fps=fps, res=res, clips=[], transitions=[], fx=[], text=[], sfx=[],
                music=mus, grade=tl.get("grade") or {}, grade_keys=[], blur=tl.get("motion_blur", {}))
    if W % 2 or H % 2:
        err.append("output width/height must be even")
    # A registry entry is a composition of primitives that already render. It is validated
    # against the live vocabulary on every plan build: a broken registry is a config bug, and
    # silently ignoring it would turn an authoring typo into a wrong edit.
    reg = _capabilities.load(getattr(project, "root", None))
    err.extend(f"capabilities: {e}" for e in
               _capabilities.validate(reg, TRANSITIONS, FX_TYPES, SFX_TYPES, ANCHORS))
    clips = tl.get("clips") or []
    if not clips:
        err.append("timeline has no clips")
    srcs = (footage or {}).get("sources", {})
    seen, cursor, prev_f1 = set(), 0.0, 0
    for i, c in enumerate(clips):
        cid = c.get("id") or f"?{i}"
        try:
            if cid in seen:
                raise ValueError(f"duplicate clip id {cid}")
            seen.add(cid)
            if c.get("src") not in srcs:
                raise ValueError(f"unknown src '{c.get('src')}' (indexed: {sorted(srcs)})")
            if "at" in c:
                cursor = res.t(c["at"])
            if "end" in c:
                t_end = res.t(c["end"])
            elif "dur" in c:
                t_end = res.span(cursor, c["dur"])
            else:
                raise ValueError("needs dur or end")
            f0 = prev_f1 if i else int(round(cursor * fps))
            f1 = int(round(t_end * fps))
            if "at" in c and i and abs(int(round(res.t(c["at"]) * fps)) - prev_f1) > 0:
                raise ValueError(f"'at' leaves a gap/overlap vs previous clip (frame {int(round(res.t(c['at']) * fps))} vs {prev_f1}); clips must tile")
            if f1 - f0 < 2:
                raise ValueError(f"clip shorter than 2 frames ({f1 - f0})")
            cp = ClipPlan(c, (f1 - f0) / fps, float(c.get("src_in", 0)), f0 / fps)
            cp.f0, cp.f1, cp.exact_end = f0, f1, t_end
            for k in ("speed", "zoom", "pan", "rot"):
                for key in _keys(c.get(k)):
                    if "ease" in key and key["ease"] not in EASE:
                        raise ValueError(f"unknown ease '{key['ease']}'")
                    if k == "zoom" and float(key.get("s", 1.0)) < 1.0 and not c.get("allow_underscan", False):
                        raise ValueError(f"zoom key s={key.get('s')} is below 1.0; set allow_underscan:true to permit it")
            z0 = c.get("zoom")
            if isinstance(z0, (int, float)) and not isinstance(z0, bool) and z0 < 1.0 \
                    and not c.get("allow_underscan", False):
                raise ValueError(f"zoom {z0} is below 1.0; set allow_underscan:true to permit it")
            camera_checks(c, cid, warn)
            if cp.interp not in INTERP:
                raise ValueError(f"interp must be one of {sorted(INTERP)}")
            v_lo, v_hi = float(min(cp.v)), float(max(cp.v))
            if v_lo < 0 < v_hi:
                raise ValueError("speed crosses zero (forward then reverse); split it into two clips")
            if v_lo < 0:
                if cp.interp == "flow":
                    raise ValueError("reverse playback cannot use interp 'flow' (optical flow is not "
                                     "defined backwards); use nearest or blend")
                if isinstance(c.get("speed"), list) and len(c["speed"]) > 1:
                    raise ValueError("reverse playback needs one constant speed, not speed keyframes")
                if c.get("speed_fit"):
                    raise ValueError("speed_fit is not defined for reverse playback; give dur explicitly")
                if cp.src_out < -1e-6:
                    raise ValueError(f"reverse play runs before source time 0 (src_out {cp.src_out:.3f}s); "
                                     f"move src_in later or shorten the clip")
            _check_clip_audio(c, cp, err, warn)
            if c.get("grade") is not None:
                sub_err, sub_warn = [], []
                _check_grade(c["grade"], sub_err, sub_warn, project)
                err.extend(f"clip {cid}: {e}" for e in sub_err)
                warn.extend(f"clip {cid}: {w}" for w in sub_warn)
            si = srcs[c["src"]]
            if c.get("speed_fit") and c.get("src_out") is None:
                raise ValueError("speed_fit:true requires src_out (it is not silently ignored)")
            if c.get("src_out") is not None:
                requested_out = float(c["src_out"])
                if requested_out > si["duration"] + 1e-6:
                    raise ValueError(f"src_out {requested_out:.2f}s exceeds source duration {si['duration']:.2f}s")
            if cp.src_in < 0 or cp.src_in >= si["duration"]:
                raise ValueError(f"src_in {cp.src_in} outside source 0..{si['duration']:.2f}")
            if cp.src_out > si["duration"] + 1e-6:
                raise ValueError(f"source range runs past end: needs {cp.src_out:.2f}s, source is {si['duration']:.2f}s")
            plan["clips"].append(cp)
            cursor, prev_f1 = t_end, f1
        except Exception as e:  # noqa
            err.append(f"clip {cid}: {e}")
            break
    if err:
        return plan, err, warn
    if plan["clips"][0].f0 != 0:
        err.append("first clip must start at t=0 (omit 'at' on the first clip)")
        return plan, err, warn
    plan["total_frames"] = plan["clips"][-1].f1
    ids = {c.id: n for n, c in enumerate(plan["clips"])}
    for tr in tl.get("transitions", []) or []:
        try:
            typ = tr.get("type", "cut")
            entry = None
            if typ not in TRANSITIONS:
                entry = (reg.get("effects") or {}).get(typ)
                if entry is None:
                    raise ValueError(f"unknown transition '{typ}' (built-in or registry; have "
                                     f"{sorted(TRANSITIONS)} + {_capabilities.effect_ids(reg)})")
            if tr.get("after") not in ids:
                raise ValueError(f"unknown clip id in 'after': {tr.get('after')}")
            ai = ids[tr["after"]]
            if ai + 1 >= len(plan["clips"]):
                raise ValueError("last clip has nothing to transition into")
            if typ == "cut":
                continue
            A, B = plan["clips"][ai], plan["clips"][ai + 1]
            capability = None
            if entry is not None:
                # A registry id is shorthand for: base transition + anchor/duration defaults +
                # extra fx/sfx timed to the anchor. Anything the timeline says explicitly wins.
                capability = typ
                if tr.get("direction") is not None and tr["direction"] not in DIRS:
                    raise ValueError(f"effect '{capability}': direction must be one of {list(DIRS)}, "
                                     f"got '{tr['direction']}'")
                try:
                    typ = _capabilities.base_type(entry, tr.get("direction"))
                except ValueError as e:
                    raise ValueError(f"effect '{capability}': {e}") from e
                if typ not in TRANSITIONS:
                    raise ValueError(f"effect '{capability}': base type '{typ}' is not a transition")
                lay = entry["layers"]
                tim = lay.get("timing") or {}
                strength = float(tr.get("strength", lay["transition"].get("strength", 1.0)))
                anchor = tr.get("anchor") or tim.get("anchor") or default_anchor(typ)
                dur_spec = tr.get("dur")
                if dur_spec is None and tim.get("dur_ms"):
                    dur_spec = {"t": float(tim["dur_ms"]) / 1000.0}
                dur_spec = dur_spec or {"t": 0.25}
            else:
                strength = float(tr.get("strength", 1.0))
                dur_spec = tr.get("dur", {"t": 0.25})
                anchor = tr.get("anchor") or default_anchor(typ)
            if typ == "cut":
                # Registry effect whose base is `cut`: it names a hard cut plus fx/sfx on the
                # boundary itself. No transition window, no handles, no transition row - the
                # layers are timed from the cut frame.
                extra = _capabilities.expand(capability, entry, dict(
                    start=B.f0, cut=B.f0, end=B.f0, anchor="cut", fps=fps,
                    direction=tr.get("direction"), total=plan["total_frames"]))
                plan["fx"].extend(extra["fx"])
                plan["sfx"].extend(extra["sfx"])
                continue
            end = res.span(B.t0, dur_spec)
            d = max(2, int(round((end - B.t0) * fps)))
            if d > min(A.f1 - A.f0, B.f1 - B.f0):
                raise ValueError(f"transition {d}f longer than an adjacent clip ({A.f1 - A.f0}f/{B.f1 - B.f0}f)")
            if anchor not in ANCHORS:
                raise ValueError(f"unknown anchor '{anchor}' (have {list(ANCHORS)})")
            # Where the effect sits relative to the cut. 'cut' is centred on the boundary,
            # 'end' finishes on it (the new shot is fully up on the beat), 'start' begins on it.
            if anchor == "cut":
                tr_start = B.f0 - d // 2
            elif anchor == "end":
                tr_start = B.f0 - d
            else:
                tr_start = B.f0
            # Both clips are sampled at the same timeline time while their windows overlap, and
            # frame_at() clamps out-of-range source times, so a missing handle silently freezes a
            # frame instead of failing. Measure the real overhang per side and say so.
            a_extra = max(0, (tr_start + d) - A.f1)      # frames of A past its timeline end
            b_extra = max(0, B.f0 - tr_start)            # frames of B before its timeline start
            out_speed, in_speed = A.speed_at(1.0), B.speed_at(0.0)
            outgoing_need = (a_extra / fps) * abs(out_speed)
            incoming_need = (b_extra / fps) * abs(in_speed)
            src_dur = srcs[A.src]["duration"]
            # Reverse clips consume source backwards, so "past the end" becomes "before the start".
            out_avail = (src_dur - A.src_out) if out_speed >= 0 else A.src_out
            if outgoing_need > max(0.0, out_avail) + 1e-6:
                side = "past src_out" if out_speed >= 0 else "before src_out"
                warn.append(f"transition after {tr['after']} ({typ}, anchor={anchor}): outgoing clip {A.id} needs "
                            f"{outgoing_need:.3f}s {side} {A.src_out:.3f}s for {a_extra:g} handle frames, "
                            f"but only {max(0.0, out_avail):.3f}s of source is left that way - those frames will "
                            f"be frozen. Trim src_out or shorten the transition.")
            src_dur_b = srcs[B.src]["duration"]
            in_avail = B.src_in if in_speed >= 0 else (src_dur_b - B.src_in)
            if incoming_need > max(0.0, in_avail) + 1e-6:
                side = "before src_in" if in_speed >= 0 else "after src_in"
                warn.append(f"transition after {tr['after']} ({typ}, anchor={anchor}): incoming clip {B.id} needs "
                            f"{incoming_need:.3f}s {side} {B.src_in:.3f}s for {b_extra:g} pre-roll frames, "
                            f"but only {max(0.0, in_avail):.3f}s of source is available that way - those frames "
                            f"will be frozen. Move src_in or shorten the transition.")
            plan["transitions"].append(dict(i=ai, type=typ, d=d, start=tr_start, cut=B.f0,
                                            anchor=anchor, lead_frames=B.f0 - tr_start,
                                            tail_frames=(tr_start + d) - B.f0,
                                            strength=strength, sfx=tr.get("sfx"), after=tr["after"],
                                            capability=capability))
            if entry is not None:
                extra = _capabilities.expand(capability, entry, dict(
                    start=tr_start, cut=B.f0, end=tr_start + d, anchor=anchor, fps=fps,
                    direction=tr.get("direction"), total=plan["total_frames"]))
                plan["fx"].extend(extra["fx"])
                plan["sfx"].extend(extra["sfx"])
        except Exception as e:  # noqa
            err.append(f"transition after {tr.get('after')}: {e}")
    plan["transitions"].sort(key=lambda x: x["start"])
    for a, b in zip(plan["transitions"], plan["transitions"][1:]):
        if a["start"] + a["d"] > b["start"]:
            err.append(f"transitions after {a['after']} and {b['after']} overlap in time (clip too short for both)")
    for n, fx in enumerate(tl.get("fx", []) or []):
        try:
            if fx.get("type") not in FX_TYPES:
                raise ValueError(f"unknown fx '{fx.get('type')}' (have {sorted(FX_TYPES)})")
            trig = []
            for s in fx.get("at", []) or []:
                trig.append(res.t(s))
            on = fx.get("on")
            if on:
                t0 = res.t(on["from"]) if "from" in on else 0.0
                t1 = res.t(on["to"]) if "to" in on else plan["total_frames"] / fps
                trig += res.beat_times_between(t0, t1, on.get("every", 1), bool(on.get("downbeats")))
            if not trig:
                warn.append(f"fx[{n}] {fx['type']} has no triggers")
            plan["fx"].append(dict(fx, trig=sorted(trig)))
        except Exception as e:  # noqa
            err.append(f"fx[{n}]: {e}")
    for n, t in enumerate(tl.get("text", []) or []):
        try:
            t0 = res.t(t["at"])
            t1 = res.span(t0, t.get("dur", {"t": 1.5}))
            if t.get("anim", "fade") not in TEXT_ANIMS:
                raise ValueError(f"unknown anim (have {sorted(TEXT_ANIMS)})")
            pos = t.get("pos", [0.5, 0.5])
            x, y = float(pos[0]), float(pos[1])
            if not (0.05 <= x <= 0.95 and 0.12 <= y <= 0.85):
                warn.append(f"text[{n}]: centre ({x:.3f}, {y:.3f}) is outside the safe area "
                            "x 0.05-0.95, y 0.12-0.85")
            try:
                measured = text_pixel_width(t, W, H)
                if measured > 0.9 * W:
                    warn.append(f"text[{n}]: rendered width {measured}px exceeds 0.9 * output width "
                                f"({0.9 * W:.1f}px)")
            except Exception as e:  # noqa
                warn.append(f"text[{n}]: could not measure rendered width ({e})")
            plan["text"].append(dict(t, t0=t0, t1=t1))
        except Exception as e:  # noqa
            err.append(f"text[{n}]: {e}")
    for n, s in enumerate(tl.get("sfx", []) or []):
        try:
            if s.get("type") not in SFX_TYPES:
                raise ValueError(f"unknown sfx (have {sorted(SFX_TYPES)})")
            t0 = res.t(s["at"])
            plan["sfx"].append(dict(s, t=t0, d=res.span(t0, s["dur"]) - t0 if "dur" in s else None))
        except Exception as e:  # noqa
            err.append(f"sfx[{n}]: {e}")
    for tr in plan["transitions"]:
        if tr["sfx"]:
            if tr["sfx"] not in SFX_TYPES:
                err.append(f"transition sfx '{tr['sfx']}' unknown")
            else:
                plan["sfx"].append(dict(type=tr["sfx"], t=tr["cut"] / fps, d=max(0.35, tr["d"] / fps * 1.6), gain_db=-6))
    for n, gk in enumerate(tl.get("grade_keys", []) or []):
        try:
            if gk.get("ease", "linear") not in EASE:
                raise ValueError("unknown ease")
            for k in gk.get("set", {}) or {}:
                if k not in GRADE_KEYS:
                    warn.append(f"grade_keys[{n}]: unknown key '{k}' is never applied "
                                f"(expected {list(GRADE_KEYS)})")
            if isinstance(gk.get("set"), dict) and isinstance(gk["set"].get("lut"), dict) \
                    and gk["set"]["lut"].get("path"):
                warn.append(f"grade_keys[{n}]: grade.lut is not blended over time; between two "
                            f"different LUTs it snaps halfway through the segment")
            plan["grade_keys"].append(dict(t=res.t(gk["at"]), set=gk.get("set", {}), ease=gk.get("ease", "linear")))
        except Exception as e:  # noqa
            err.append(f"grade_keys[{n}]: {e}")
    plan["grade_keys"].sort(key=lambda g: g["t"])
    dur_s = plan["total_frames"] / fps
    mfile = (music or {}).get("duration")
    if mfile and dur_s + plan["res"].offset > mfile + 0.05:
        warn.append(f"timeline ({dur_s:.2f}s + offset) is longer than the music ({mfile:.2f}s); the tail will be silent")
    return plan, err, warn