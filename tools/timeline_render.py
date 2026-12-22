"""Deterministic renderer: timeline JSON -> frames (numpy/OpenCV) -> ffmpeg. Also the audio mixer.
usage: timeline_render.py [--version N] [--scale 0.5] [--range START END] [--out file]
Preview renders only; the final export goes through export_final.py (approval gate).
"""
import argparse, bisect, functools, math, os, subprocess, sys, time, wave
from collections import OrderedDict
import cv2, numpy as np
from _common import *
from _timeline import *

SR = 48000
FONT_CANDIDATES = {
    "bold": ["C:/Windows/Fonts/impact.ttf", "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
             "/System/Library/Fonts/Supplemental/Impact.ttf", "/Library/Fonts/Arial Bold.ttf"],
    "regular": ["C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial.ttf"],
}


def find_font(name):
    if name and os.path.exists(str(name)):
        return str(name)
    for p in FONT_CANDIDATES.get(name or "bold", FONT_CANDIDATES["bold"]) + FONT_CANDIDATES["regular"]:
        if os.path.exists(p):
            return p
    for root in ("/usr/share/fonts", "C:/Windows/Fonts"):
        for dp, _, fs in os.walk(root):
            for f in fs:
                if f.lower().endswith(".ttf") and "bold" in f.lower():
                    return os.path.join(dp, f)
    raise RuntimeError("no font found; set font to a .ttf path in the timeline text item")


# ======================= source reading =======================
class Source:
    def __init__(self, path, W, H):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            die(f"cannot open {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.W, self.H, self.pos, self.cache, self.last = W, H, 0, OrderedDict(), None
        self.flows = OrderedDict()
        self.pre = None

    def read(self, i):
        i = max(0, min(self.n - 1, i))
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        if i != self.pos:
            if 0 < i - self.pos <= 12:
                while self.pos < i:
                    self.cap.grab()
                    self.pos += 1
            else:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                self.pos = i
        ok, fr = self.cap.read()
        self.pos += 1
        if not ok:
            fr = self.last if self.last is not None else np.zeros((self.H, self.W, 3), np.uint8)
        else:
            if self.pre is None:
                s0 = max(self.W / fr.shape[1], self.H / fr.shape[0])
                self.pre = min(1.0, s0 * 1.5)
            if self.pre < 0.999:
                fr = cv2.resize(fr, None, fx=self.pre, fy=self.pre, interpolation=cv2.INTER_AREA)
            self.last = fr
        self.cache[i] = fr
        while len(self.cache) > 8:
            self.cache.popitem(last=False)
        return fr

    def _flow(self, i0):
        if i0 in self.flows:
            return self.flows[i0]
        f0, f1 = self.read(i0), self.read(i0 + 1)
        k = 320.0 / f0.shape[1]
        g = lambda f: cv2.cvtColor(cv2.resize(f, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        fl = cv2.calcOpticalFlowFarneback(g(f0), g(f1), None, 0.5, 3, 15, 3, 5, 1.2, 0)
        fl = (cv2.resize(fl, (f0.shape[1], f0.shape[0])) / k).astype(np.float32)
        self.flows[i0] = fl
        while len(self.flows) > 3:
            self.flows.popitem(last=False)
        return fl

    def frame_at(self, st, mode):
        x = min(max(st * self.fps, 0.0), self.n - 1.0)
        i0 = int(math.floor(x))
        a = x - i0
        if mode == "nearest" or a < 0.04 or i0 >= self.n - 1:
            return self.read(int(round(x)))
        f0, f1 = self.read(i0), self.read(i0 + 1)
        if mode == "blend" or a > 0.96:
            return cv2.addWeighted(f0, 1 - a, f1, a, 0)
        fl = self._flow(i0)
        h, w = f0.shape[:2]
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        a32 = np.float32(a)
        w0 = cv2.remap(f0, gx - a32 * fl[..., 0], gy - a32 * fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        w1 = cv2.remap(f1, gx + (1 - a32) * fl[..., 0], gy + (1 - a32) * fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.addWeighted(w0, 1 - a, w1, a, 0)


# ======================= grading =======================
GRADE_DEFAULT = {"exposure": 0.0, "contrast": 1.0, "saturation": 1.0, "temperature": 0.0, "tint": 0.0,
                 "lift": [0, 0, 0], "gamma": [1, 1, 1], "gain": [1, 1, 1], "shadows_tint": [0, 0, 0],
                 "highlights_tint": [0, 0, 0], "fade": 0.0, "vignette": 0.0, "grain": 0.0, "bloom": 0.0,
                 "bloom_threshold": 0.75, "gradient_map": {"stops": None, "mix": 0.0},
                 "lut": {"path": None, "mix": 1.0}}


def deep_merge(a, b):
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def lerp_struct(a, b, t):
    if isinstance(a, dict):
        return {k: lerp_struct(a.get(k), b.get(k), t) if k in b and k in a else (a.get(k) if k in a else b.get(k))
                for k in set(a) | set(b)}
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a + (b - a) * t
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and a and isinstance(a[0], (int, float)):
        return [x + (y - x) * t for x, y in zip(a, b)]
    if a is None:
        return b
    if b is None:
        return a
    return a if t < 0.5 else b


def hex_bgr(h):
    h = h.lstrip("#")
    return [int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)]


def load_cube(path):
    """Parse a 3D .cube LUT. Returns (grid[blue,green,red,3] in 0..1 RGB, domain_min, domain_max).

    Only 3D LUTs are supported: a 1D LUT is a curve per channel and the whole point of importing
    one here is the creative 3D transform. The grid follows the .cube convention (red index varies
    fastest), so it is reshaped to [b, g, r] for direct numpy indexing from a BGR frame.
    """
    size, mins, maxs, rows, kind = None, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [], "3D"
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        u = s.upper()
        if u.startswith("TITLE"):
            continue
        if u.startswith("LUT_3D_SIZE"):
            try:
                size = int(s.split()[1])
            except (IndexError, ValueError):
                die(f"{path}: malformed LUT_3D_SIZE line ({s!r})")
        elif u.startswith("LUT_1D_SIZE"):
            kind = "1D"
            try:
                size = int(s.split()[1])
            except (IndexError, ValueError):
                pass
        elif u.startswith("DOMAIN_MIN"):
            mins = [float(x) for x in s.split()[1:4]]
        elif u.startswith("DOMAIN_MAX"):
            maxs = [float(x) for x in s.split()[1:4]]
        elif u.startswith(("LUT_1D_INPUT_RANGE", "LUT_3D_INPUT_RANGE")):
            continue
        else:
            parts = s.split()
            if len(parts) < 3:
                die(f"{path}: expected three floats per LUT row, got {s!r}")
            rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
    if kind == "1D":
        die(f"{path}: 1D .cube LUTs are not supported, only LUT_3D_SIZE")
    if not size or size < 2:
        die(f"{path}: missing or invalid LUT_3D_SIZE")
    want = size ** 3
    if len(rows) != want:
        die(f"{path}: LUT_3D_SIZE {size} needs {want} rows, file has {len(rows)}")
    if len(mins) != 3 or len(maxs) != 3 or any(hi <= lo for lo, hi in zip(mins, maxs)):
        die(f"{path}: bad DOMAIN_MIN/DOMAIN_MAX")
    grid = np.asarray(rows, np.float32)
    if grid.min() < -0.01 or grid.max() > 1.01:
        # some LUTs are written in 0..255; normalise those so the mix maths is uniform
        grid = grid / 255.0
    return grid.reshape(size, size, size, 3), mins, maxs


class Grader:
    def __init__(self, plan):
        self.base = deep_merge(GRADE_DEFAULT, plan["grade"])
        keys, cur = [], self.base
        for k in plan["grade_keys"]:
            cur = deep_merge(cur, k["set"])
            keys.append((k["t"], cur, k["ease"]))
        self.keys = keys
        self.vig = {}
        self.cubes = {}

    def at(self, t, clip_override=None):
        g = self.base
        ks = self.keys
        if ks:
            if t < ks[0][0]:
                g = self.base
            elif t >= ks[-1][0]:
                g = ks[-1][1]
            else:
                j = bisect.bisect_right([k[0] for k in ks], t) - 1
                prev = ks[j][1]
                nxt = ks[j + 1]
                u = ease(nxt[2], (t - ks[j][0]) / (nxt[0] - ks[j][0]))
                g = lerp_struct(prev, nxt[1], u)
        return deep_merge(g, clip_override) if clip_override else g

    def apply_lut(self, img, spec):
        """Interactive .cube LUT: trilinear lookup of the RGB grid, blended by `mix`."""
        path = spec.get("path")
        if not path:
            return img
        if path not in self.cubes:
            self.cubes[path] = load_cube(path)
        grid, mins, maxs = self.cubes[path]
        n = grid.shape[0]
        mix = float(spec.get("mix", 1.0))
        out = np.empty_like(img)
        step = 256                      # strips keep peak memory bounded on big frames
        for y0 in range(0, img.shape[0], step):
            y1 = min(img.shape[0], y0 + step)
            blk = img[y0:y1]
            src = blk.astype(np.float32) / 255.0
            b, g, r = src[..., 0], src[..., 1], src[..., 2]

            def axis(ch, lo, hi):
                x = np.clip((ch - lo) / max(hi - lo, 1e-6), 0.0, 1.0) * (n - 1)
                i0 = np.floor(x).astype(np.int32)
                return i0, np.minimum(i0 + 1, n - 1), (x - i0)[..., None]
            r0, r1, rf = axis(r, mins[0], maxs[0])
            g0, g1, gf = axis(g, mins[1], maxs[1])
            b0, b1, bf = axis(b, mins[2], maxs[2])
            c00 = grid[b0, g0, r0] + (grid[b0, g0, r1] - grid[b0, g0, r0]) * rf
            c01 = grid[b0, g1, r0] + (grid[b0, g1, r1] - grid[b0, g1, r0]) * rf
            c10 = grid[b1, g0, r0] + (grid[b1, g0, r1] - grid[b1, g0, r0]) * rf
            c11 = grid[b1, g1, r0] + (grid[b1, g1, r1] - grid[b1, g1, r0]) * rf
            low_b = c00 + (c01 - c00) * gf
            high_b = c10 + (c11 - c10) * gf
            mapped = low_b + (high_b - low_b) * bf          # RGB
            out[y0:y1] = np.clip((src * (1 - mix) + mapped[..., ::-1] * mix) * 255.0, 0, 255).astype(np.uint8)
        return out

    def apply(self, img, g, f):
        H, W = img.shape[:2]
        x = np.linspace(0, 1, 256)
        lut = np.zeros((256, 1, 3), np.uint8)
        tmp = g["temperature"]
        for c_rgb, c_bgr in ((0, 2), (1, 1), (2, 0)):
            v = x * 2 ** g["exposure"] * g["gain"][c_rgb]
            v = v * (1 + (0.25 * tmp if c_rgb == 0 else (-0.25 * tmp if c_rgb == 2 else -0.10 * g["tint"])))
            v = (np.clip(v, 0, 1) - 0.5) * g["contrast"] + 0.5
            v = np.clip(v, 0, 1)
            v = v + g["lift"][c_rgb] * (1 - v)
            v = np.clip(v, 0, 1) ** (1.0 / max(g["gamma"][c_rgb], 1e-3))
            v = v + g["shadows_tint"][c_rgb] * (1 - v) ** 2 + g["highlights_tint"][c_rgb] * v ** 2
            v = g["fade"] + np.clip(v, 0, 1) * (1 - g["fade"])
            lut[:, 0, c_bgr] = np.clip(v * 255 + .5, 0, 255).astype(np.uint8)
        img = cv2.LUT(img, lut)
        s = g["saturation"]
        if abs(s - 1) > 1e-3:
            L = np.array([0.114, 0.587, 0.299], np.float32)
            M = s * np.eye(3, dtype=np.float32) + (1 - s) * np.tile(L, (3, 1))
            img = cv2.transform(img, M)
        lt = g.get("lut") or {}
        if lt.get("path") and float(lt.get("mix", 1.0)) > 1e-3:
            img = self.apply_lut(img, lt)
        gm = g["gradient_map"]
        if gm and gm.get("stops") and gm.get("mix", 0) > 1e-3:
            pos = [p for p, _ in gm["stops"]]
            cols = np.array([hex_bgr(c) for _, c in gm["stops"]], np.float32)
            xs = np.linspace(0, 1, 256)
            glut = np.stack([np.interp(xs, pos, cols[:, k]) for k in range(3)], 1).reshape(256, 1, 3).astype(np.uint8)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            mapped = cv2.LUT(cv2.merge([gray, gray, gray]), glut)
            img = cv2.addWeighted(img, 1 - gm["mix"], mapped, gm["mix"], 0)
        if g["bloom"] > 1e-3:
            small = cv2.resize(img, (max(2, W // 4), max(2, H // 4)), interpolation=cv2.INTER_AREA)
            thr = int(g["bloom_threshold"] * 255)
            br = cv2.multiply(cv2.subtract(small, thr), 255.0 / max(1, 255 - thr))
            br = cv2.GaussianBlur(br, (0, 0), max(2, W / 120))
            img = cv2.addWeighted(img, 1.0, cv2.resize(br, (W, H)), g["bloom"], 0)
        if g["vignette"] > 1e-3:
            key = (W, H, round(g["vignette"], 2))
            if key not in self.vig:
                yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
                r = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2)) / 1.414
                m = np.clip(1 - g["vignette"] * r ** 2.2 * 1.6, 0, 1)
                self.vig[key] = cv2.merge([(m * 255).astype(np.uint8)] * 3)
            img = cv2.multiply(img, self.vig[key], scale=1 / 255.0)
        if g["grain"] > 1e-3:
            rng = np.random.default_rng(f)
            n = rng.standard_normal((max(2, H // 2), max(2, W // 2))).astype(np.float32) * g["grain"] * 255
            n = cv2.resize(n, (W, H), interpolation=cv2.INTER_LINEAR)
            plus = cv2.merge([np.clip(n, 0, 255).astype(np.uint8)] * 3)
            minus = cv2.merge([np.clip(-n, 0, 255).astype(np.uint8)] * 3)
            img = cv2.subtract(cv2.add(img, plus), minus)
        return img


# ======================= transitions =======================
def _scale(img, s, blur_to=None, n=5):
    H, W = img.shape[:2]
    scales = [s] if blur_to is None else [s + (blur_to - s) * (k + .5) / n for k in range(n)]
    acc = np.zeros(img.shape, np.float32)
    for sc in scales:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), 0, sc)
        cv2.accumulate(cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101), acc)
    return cv2.convertScaleAbs(acc, alpha=1.0 / len(scales))


def tr_dissolve(A, B, p, tr, f):
    e = ease("in_out_sine", p)
    return cv2.addWeighted(A, 1 - e, B, e, 0)


def tr_flash(A, B, p, tr, f):
    base = A if p < .5 else B
    w = (1 - abs(2 * p - 1)) ** 1.6 * min(1.0, tr["strength"])
    white = np.full_like(base, 255)
    return cv2.addWeighted(base, 1 - w, white, w, 0)


def tr_whip(A, B, p, tr, f):
    H, W = A.shape[:2]
    e = ease("in_out_cubic", p)
    d = tr["type"].split("_")[1]
    horiz = d in ("left", "right")
    L = W if horiz else H
    off = int(round(e * L))
    if d in ("right", "down"):
        # content moves in the positive direction: B enters from the start side
        out = np.concatenate([B[:, L - off:] if horiz else B[L - off:], A[:, :L - off] if horiz else A[:L - off]], axis=1 if horiz else 0)
    else:
        out = np.concatenate([A[:, off:] if horiz else A[off:], B[:, :off] if horiz else B[:off]], axis=1 if horiz else 0)
    k = int(L * 0.09 * tr["strength"] * math.sin(math.pi * p)) | 1
    if k > 2:
        out = cv2.blur(out, (k, 1) if horiz else (1, k))
    return out


def tr_zoom(A, B, p, tr, f):
    zm = 1.0 + 1.1 * tr["strength"]
    if p < .5:
        u = ease("in_cubic", p * 2)
        return _scale(A, 1 + (zm - 1) * u, 1 + (zm - 1) * min(1, u + .25))
    u = ease("out_cubic", (p - .5) * 2)
    return _scale(B, zm - (zm - 1) * u, zm - (zm - 1) * min(1, u + .25))


def tr_spin(A, B, p, tr, f):
    H, W = A.shape[:2]
    img, ang = (A, 70 * ease("in_cubic", p * 2)) if p < .5 else (B, -70 * (1 - ease("out_cubic", (p - .5) * 2)))
    acc = np.zeros(img.shape, np.float32)
    for k in range(5):
        a = ang * (1 - 0.18 * (k - 2) / 2)
        M = cv2.getRotationMatrix2D((W / 2, H / 2), a, 1.0 + abs(a) / 90 * 0.9)
        cv2.accumulate(cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT101), acc)
    return cv2.convertScaleAbs(acc, alpha=1 / 5)


def tr_glitch(A, B, p, tr, f):
    H, W = A.shape[:2]
    rng = np.random.default_rng(f * 7919)
    base = (A if p < .5 else B).copy()
    other = B if p < .5 else A
    amp = math.sin(math.pi * p) * tr["strength"]
    for _ in range(int(6 + 8 * amp)):
        y0 = int(rng.integers(0, H - 2))
        h = int(rng.integers(2, max(3, H // 14)))
        dx = int(rng.integers(-W // 6, W // 6) * amp)
        src = other if rng.random() < .35 else base
        base[y0:y0 + h] = np.roll(src[y0:y0 + h], dx, axis=1)
    sh = int(W * 0.02 * amp)
    if sh:
        base[..., 2] = np.roll(base[..., 2], sh, axis=1)
        base[..., 0] = np.roll(base[..., 0], -sh, axis=1)
    return base


def tr_push(A, B, p, tr, f):
    return tr_whip(A, B, p, dict(tr, strength=0.0), f)


def tr_slide(A, B, p, tr, f):
    """B slides in over a stationary A."""
    H, W = A.shape[:2]
    e = ease("in_out_cubic", p)
    d = tr["type"].split("_")[1]
    out = A.copy()
    if d in ("left", "right"):
        off = int(round(e * W))
        if off:
            if d == "left":
                out[:, W - off:] = B[:, :off]
            else:
                out[:, :off] = B[:, W - off:]
    else:
        off = int(round(e * H))
        if off:
            if d == "up":
                out[H - off:] = B[:off]
            else:
                out[:off] = B[H - off:]
    return out


@functools.lru_cache(maxsize=4)
def _theta(H, W):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return ((np.arctan2(xx - W / 2, -(yy - H / 2)) / (2 * np.pi)) % 1.0).astype(np.float32)


@functools.lru_cache(maxsize=4)
def _radius(H, W):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot(xx - W / 2, yy - H / 2)
    return (r / r.max()).astype(np.float32)


def _soft(c, e, fw):
    """Weight of B for a coordinate field c in [0,1]; the front sweeps c=0 -> 1 as e goes 0 -> 1, feathered by fw."""
    return np.clip((e * (1 + fw) - c) / fw, 0.0, 1.0)


def _blend(A, B, m):
    if m.ndim == 2:
        m = m[..., None]
    return (A.astype(np.float32) * (1 - m) + B.astype(np.float32) * m).astype(np.uint8)


def tr_wipe(A, B, p, tr, f):
    H, W = A.shape[:2]
    e = ease("in_out_sine", p)
    d = tr["type"].split("_")[1]
    fw = 0.12 * max(0.2, tr["strength"])
    if d in ("left", "right"):
        x = np.arange(W, dtype=np.float32) / (W - 1)
        m = _soft(1 - x if d == "left" else x, e, fw)[None, :, None]
    else:
        y = np.arange(H, dtype=np.float32) / (H - 1)
        m = _soft(1 - y if d == "up" else y, e, fw)[:, None, None]
    return _blend(A, B, m)


def tr_radial(A, B, p, tr, f):
    H, W = A.shape[:2]
    return _blend(A, B, _soft(_theta(H, W), ease("in_out_sine", p), 0.05))


def tr_iris(A, B, p, tr, f):
    H, W = A.shape[:2]
    return _blend(A, B, _soft(_radius(H, W), ease("in_out_cubic", p), 0.15))


def tr_zoom_out(A, B, p, tr, f):
    a = 1.0 / (1.0 + 0.8 * tr["strength"])
    if p < .5:
        u = ease("in_cubic", p * 2)
        return _scale(A, 1 + (a - 1) * u, 1 + (a - 1) * min(1, u + .25))
    u = ease("out_cubic", (p - .5) * 2)
    return _scale(B, a + (1 - a) * u, a + (1 - a) * min(1, u + .25))


def tr_blur(A, B, p, tr, f):
    sg = A.shape[1] * 0.03 * tr["strength"] * math.sin(math.pi * p)
    if sg > 0.6:
        A, B = cv2.GaussianBlur(A, (0, 0), sg), cv2.GaussianBlur(B, (0, 0), sg)
    e = ease("in_out_sine", p)
    return cv2.addWeighted(A, 1 - e, B, e, 0)


def tr_shake(A, B, p, tr, f):
    H, W = A.shape[:2]
    base = A if p < .5 else B
    amp = math.sin(math.pi * p) ** 0.7 * tr["strength"]
    rng = np.random.default_rng(f * 104729 + 3)
    dx, dy = rng.uniform(-1, 1, 2) * 0.06 * W * amp
    M = cv2.getRotationMatrix2D((W / 2, H / 2), float(rng.uniform(-1, 1) * 4 * amp), 1 + 0.10 * amp)
    M[0, 2] += dx
    M[1, 2] += dy
    out = cv2.warpAffine(base, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    k = int(W * 0.04 * amp) | 1
    return cv2.blur(out, (k, 1)) if k > 2 else out


def tr_pixelate(A, B, p, tr, f):
    H, W = A.shape[:2]
    t = math.sin(math.pi * p) * min(1.0, tr["strength"])
    base = A if p < .5 else B
    w = int(max(6, W * (1 - 0.96 * t) ** 2))
    if w >= W:
        return base
    small = cv2.resize(base, (w, max(2, int(H * w / W))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST)


def tr_dip(A, B, p, tr, f):
    w = ease("in_out_sine", 1 - abs(2 * p - 1)) * min(1.0, tr["strength"])
    return cv2.convertScaleAbs(A if p < .5 else B, alpha=1 - w)


TR_FUNCS = {"dissolve": tr_dissolve, "blur_dissolve": tr_blur, "dip_black": tr_dip, "flash": tr_flash,
            "zoom_in": tr_zoom, "zoom_out": tr_zoom_out, "glitch": tr_glitch, "spin": tr_spin,
            "shake_cut": tr_shake, "pixelate": tr_pixelate, "radial_wipe": tr_radial, "iris": tr_iris}
for _d in DIRS:
    TR_FUNCS.update({f"whip_{_d}": tr_whip, f"push_{_d}": tr_push, f"slide_{_d}": tr_slide, f"wipe_{_d}": tr_wipe})


# ======================= text =======================
def overlay(frame, rgba, cx, cy, scale=1.0, alpha=1.0):
    if alpha <= 0.003 or scale <= 0.01:
        return frame
    if abs(scale - 1) > 1e-3:
        rgba = cv2.resize(rgba, (max(1, int(rgba.shape[1] * scale)), max(1, int(rgba.shape[0] * scale))), interpolation=cv2.INTER_LINEAR)
    h, w = rgba.shape[:2]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    H, W = frame.shape[:2]
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xa >= xb or ya >= yb:
        return frame
    r = rgba[ya - y0:yb - y0, xa - x0:xb - x0]
    a = (r[..., 3:4].astype(np.float32) / 255.0) * alpha
    roi = frame[ya:yb, xa:xb].astype(np.float32)
    frame[ya:yb, xa:xb] = (roi * (1 - a) + r[..., :3].astype(np.float32) * a).astype(np.uint8)
    return frame


class TextLayer:
    def __init__(self, item, W, H):
        from PIL import Image, ImageDraw, ImageFont
        self.Image, self.Draw = Image, ImageDraw
        self.it, self.W, self.H = item, W, H
        self.px = max(8, int(item.get("size", 0.07) * H))
        self.font = ImageFont.truetype(find_font(item.get("font", "bold")), self.px)
        self.cache = {}
        self.pos = item.get("pos", [0.5, 0.5])

    def render(self, s):
        if s in self.cache:
            return self.cache[s]
        it = self.it
        sw = int(it.get("stroke", max(2, self.px // 14)))
        col = tuple(int(c) for c in hex_bgr(it.get("color", "#ffffff"))[::-1]) + (255,)
        scol = tuple(int(c) for c in hex_bgr(it.get("stroke_color", "#000000"))[::-1]) + (255,)
        probe_img = self.Image.new("RGBA", (4, 4))
        d = self.Draw.Draw(probe_img)
        bb = d.textbbox((0, 0), s or " ", font=self.font, stroke_width=sw)
        w, h = bb[2] - bb[0] + 2 * sw + 4, bb[3] - bb[1] + 2 * sw + 4
        img = self.Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw = self.Draw.Draw(img)
        ImageDraw.text((sw + 2 - bb[0], sw + 2 - bb[1]), s, font=self.font, fill=col, stroke_width=sw, stroke_fill=scol)
        arr = np.array(img)
        arr = arr[..., [2, 1, 0, 3]]  # RGBA -> BGRA
        self.cache[s] = arr
        return arr

    def draw(self, frame, t):
        it = self.it
        tt, dur = t - it["t0"], it["t1"] - it["t0"]
        if tt < 0 or tt > dur:
            return frame
        anim = it.get("anim", "fade")
        s = it["text"].upper() if it.get("upper") else it["text"]
        W, H = self.W, self.H
        cx, cy = self.pos[0] * W, self.pos[1] * H
        out = min(1.0, max(0.0, (dur - tt) / 0.15))
        sc, al = 1.0, 1.0
        if anim == "fade":
            al = min(1.0, tt / 0.2) * min(1.0, (dur - tt) / 0.2)
        elif anim == "pop":
            sc = 0.55 + 0.45 * ease("out_back", min(1.0, tt / 0.28))
            al = out
        elif anim == "slide_up":
            cy += (1 - ease("out_cubic", min(1.0, tt / 0.35))) * 0.06 * H
            al = min(1.0, tt / 0.2) * out
        elif anim == "typewriter":
            cps = len(s) / max(0.2, min(0.6 * dur, 1.6))
            s = s[:max(1, int(tt * cps))]
            al = out
        rgba = self.render(s)
        mw = self.W * 0.94
        if rgba.shape[1] * sc > mw:
            sc = mw / rgba.shape[1]
        return overlay(frame, rgba, cx, cy, sc, al)


# ======================= engine =======================
class Engine:
    def __init__(self, plan, sources, W, H):
        self.pl, self.src, self.W, self.H = plan, sources, W, H
        self.fps = plan["fps"]
        self.clips = plan["clips"]
        self.starts = [c.f0 for c in self.clips]
        self.trs = plan["transitions"]
        self.grader = Grader(plan)
        self.texts = [TextLayer(t, W, H) for t in plan["text"]]
        mb = plan["blur"] or {}
        self.mb_n, self.mb_shutter = int(mb.get("samples", 4)), float(mb.get("shutter", 0.5))
        self.last_clip = 0

    def clip_index(self, f):
        return max(0, bisect.bisect_right(self.starts, f) - 1)

    def transition_at(self, f):
        for tr in self.trs:
            if tr["start"] <= f < tr["start"] + tr["d"]:
                return tr, (f - tr["start"] + 0.5) / tr["d"]
        return None, 0.0

    def warp(self, img, s0z, focus, pan, rot):
        H, W, (sh, sw) = self.H, self.W, img.shape[:2]
        s = max(W / sw, H / sh) * s0z
        hw, hh = W / 2 / s, H / 2 / s
        cx = min(max(focus[0] * sw, hw), sw - hw) if hw < sw / 2 else sw / 2
        cy = min(max(focus[1] * sh, hh), sh - hh) if hh < sh / 2 else sh / 2
        M = cv2.getRotationMatrix2D((cx, cy), rot, s)
        M[0, 2] += W / 2 + pan[0] * W - cx
        M[1, 2] += H / 2 + pan[1] * H - cy
        return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)

    def clip_frame(self, ci, t):
        c = self.clips[ci]
        u = c.u(t)
        img = self.src[c.src].frame_at(c.src_time(u), c.interp)
        z = keyframes(c.zoom, u, "s", 1.0)
        pan = (keyframes(c.pan, u, "x", 0.0), keyframes(c.pan, u, "y", 0.0))
        rot = keyframes(c.rot, u, "deg", 0.0)
        return self.warp(img, z, c.focus_at(u), pan, rot)

    def compose(self, t, f):
        tr, p = self.transition_at(f)
        if tr:
            return TR_FUNCS[tr["type"]](self.clip_frame(tr["i"], t), self.clip_frame(tr["i"] + 1, t), p, tr, f)
        return self.clip_frame(self.clip_index(f), t)

    def env(self, fx, t):
        tr = fx["trig"]
        j = bisect.bisect_right(tr, t) - 1
        if j < 0:
            return 0.0, -1
        return math.exp(-fx.get("decay", 8.0) * (t - tr[j])), j

    def camera_and_fx(self, img, t, f):
        H, W = img.shape[:2]
        scale, dx, dy, rot, flash, chroma = 1.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for fx in self.pl["fx"]:
            e, j = self.env(fx, t)
            if e < 0.01:
                continue
            a = fx.get("amount", 0.05)
            if fx["type"] == "zoom_pulse":
                scale *= 1 + a * e
            elif fx["type"] == "shake":
                r = np.random.default_rng(f * 31 + 5)
                dx += r.uniform(-1, 1) * a * W * e
                dy += r.uniform(-1, 1) * a * W * e
                rot += r.uniform(-1, 1) * a * 40 * e
            elif fx["type"] == "flash":
                flash = max(flash, min(1.0, a * e))
            elif fx["type"] == "chroma":
                chroma = max(chroma, a * W * e)
        if abs(scale - 1) > 1e-4 or dx or dy or rot:
            s = scale * (1 + 2 * (abs(dx) + abs(dy)) / W + abs(rot) * 0.02)
            M = cv2.getRotationMatrix2D((W / 2, H / 2), rot, s)
            M[0, 2] += dx
            M[1, 2] += dy
            img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
        if chroma >= 1:
            k = int(round(chroma))
            img = img.copy()
            img[..., 2] = np.roll(img[..., 2], k, axis=1)
            img[..., 0] = np.roll(img[..., 0], -k, axis=1)
        return img, flash

    def frame(self, f):
        t = f / self.fps
        ci = self.clip_index(f)
        c = self.clips[ci]
        tr, _ = self.transition_at(f)
        u = c.u(t)
        n = 1
        if not tr and self.mb_n > 1 and (c.anim or c.speed_at(u) > 1.4):
            n = self.mb_n
        if n == 1:
            img = self.compose(t, f)
        else:
            acc = np.zeros((self.H, self.W, 3), np.float32)
            dt = self.mb_shutter / self.fps
            for k in range(n):
                cv2.accumulate(self.compose(t + ((k + .5) / n - .5) * dt, f), acc)
            img = cv2.convertScaleAbs(acc, alpha=1.0 / n)
        img, flash = self.camera_and_fx(img, t, f)
        img = self.grader.apply(img, self.grader.at(t, c.grade), f)
        if flash > 0.01:
            img = cv2.addWeighted(img, 1 - flash, np.full_like(img, 255), flash, 0)
        for tl in self.texts:
            img = tl.draw(img, t)
        return img


# ======================= audio =======================
def _bandnoise(dur, fa, fb, rng, env_pow=1.0, shape="bell"):
    n = int(dur * SR)
    noise = rng.standard_normal(n).astype(np.float32)
    blk, hop = 2048, 1024
    out = np.zeros(n + blk, np.float32)
    win = np.hanning(blk).astype(np.float32)
    freqs = np.fft.rfftfreq(blk, 1 / SR)[1:]
    for pos in range(0, n, hop):
        seg = np.zeros(blk, np.float32)
        chunk = noise[pos:pos + blk]
        seg[:len(chunk)] = chunk
        u = pos / max(1, n)
        fc = fa * (fb / fa) ** u
        resp = np.concatenate([[0], np.exp(-0.5 * (np.log2(freqs / fc) / 0.9) ** 2)])
        out[pos:pos + blk] += np.fft.irfft(np.fft.rfft(seg * win) * resp, blk).astype(np.float32) * win
    out = out[:n]
    u = np.linspace(0, 1, n)
    envl = np.sin(np.pi * u) ** 1.5 if shape == "bell" else u ** env_pow
    out *= envl
    return out / (np.abs(out).max() + 1e-9)


def synth(kind, dur, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "whoosh":
        return _bandnoise(dur, 250, 3500, rng) * 0.7
    if kind == "riser":
        r = _bandnoise(dur, 200, 7000, rng, 2.0, "ramp")
        t = np.arange(len(r)) / SR
        tone = np.sin(2 * np.pi * np.cumsum(180 * 2 ** (3 * t / dur)) / SR) * (t / dur) ** 2 * 0.25
        return r * 0.65 + tone
    if kind == "impact":
        n = int(max(dur or 1.2, .6) * SR)
        t = np.arange(n) / SR
        boom = np.sin(2 * np.pi * (42 * t + 110 / 16 * (1 - np.exp(-16 * t)))) * np.exp(-3.2 * t)
        crack = rng.standard_normal(n).astype(np.float32) * np.exp(-40 * t) * 0.5
        return (boom * 0.9 + crack).astype(np.float32)
    if kind == "tick":
        n = int(0.03 * SR)
        t = np.arange(n) / SR
        return (np.sin(2 * np.pi * 1800 * t) * np.exp(-t * 180)).astype(np.float32)
    raise ValueError(kind)


def _env(n, a, b, ramp):
    e = np.zeros(n, np.float32)
    e[a:b] = 1
    k = max(1, int(ramp * SR))
    return np.convolve(e, np.hanning(2 * k + 1) / np.hanning(2 * k + 1).sum(), mode="same")


def _atempo_chain(r):
    """ffmpeg atempo accepts 0.5..2 per instance; split anything outside that range."""
    parts = []
    while r > 2.0:
        parts.append("atempo=2.0")
        r /= 2.0
    while r < 0.5:
        parts.append("atempo=0.5")
        r /= 0.5
    parts.append(f"atempo={r:.6f}")
    return ",".join(parts)


def mix_audio(plan, music, project, t0, t1, wav, src_files=None):
    n = int(round((t1 - t0) * SR))
    buf = np.zeros((n, 2), np.float32)
    info = {"target_lufs": None, "source_lufs": None, "achieved_lufs": None,
            "true_peak_db": None, "gain_db": 0.0, "capped": False, "note": None,
            "clip_audio": [], "clip_audio_skipped": []}
    m = plan["music"]
    if music and music.get("source"):
        mstart = t0 + plan["res"].offset
        a = decode_audio(str(project.p(music["source"])), max(0, mstart), t1 - t0 + 0.05, SR, 2)
        pad = int(round(max(0, -mstart) * SR))
        seg = a[: max(0, n - pad)]
        buf[pad:pad + len(seg)] += seg
        buf *= 10 ** (m.get("gain_db", 0) / 20)  # offset already resolved into plan['res'].offset
        for lp in m.get("lowpass", []) or []:
            a_, b_ = int((plan["res"].t(lp["at"]) - t0) * SR), None
            b_ = int((plan["res"].span(plan["res"].t(lp["at"]), lp["dur"]) - t0) * SR)
            ramp = lp.get("ramp", 0.12)
            lo, hi = max(0, a_ - int(ramp * SR * 2)), min(n, b_ + int(ramp * SR * 2))
            if hi - lo < 64:
                continue
            reg = buf[lo:hi]
            spec = np.fft.rfft(reg, axis=0)
            f = np.fft.rfftfreq(hi - lo, 1 / SR)[:, None]
            wet = np.fft.irfft(spec / (1 + (f / lp.get("cutoff", 600)) ** 4), hi - lo, axis=0)
            e = _env(n, a_, b_, ramp)[lo:hi, None]
            buf[lo:hi] = reg * (1 - e) + wet * e
        for dk in m.get("duck", []) or []:
            a_ = int((plan["res"].t(dk["at"]) - t0) * SR)
            b_ = int((plan["res"].span(plan["res"].t(dk["at"]), dk["dur"]) - t0) * SR)
            e = _env(n, max(0, a_), min(n, b_), dk.get("ramp", 0.05))
            buf *= (1 - e * (1 - 10 ** (dk.get("gain_db", -8) / 20)))[:, None]
        fi, fo = m.get("fade_in", 0.0), m.get("fade_out", 0.0)
        if fi:
            k = min(n, int(fi * SR)); buf[:k] *= np.linspace(0, 1, k)[:, None]
        if fo:
            k = min(n, int(fo * SR)); buf[n - k:] *= np.linspace(1, 0, k)[:, None]
    # Sync sound from the clips themselves. It is added after the music's own gain/duck/fades
    # (those are music automation) but before loudness normalisation, which is a property of the mix.
    audio_ok = {}
    for cp in plan["clips"]:
        au = getattr(cp, "audio", None)
        if not au:
            continue
        path = (src_files or {}).get(cp.src)
        if not path:
            info["clip_audio_skipped"].append(f"{cp.id}: no source path (render without footage.json?)")
            continue
        if cp.src not in audio_ok:
            try:
                audio_ok[cp.src] = bool(probe(path).get("has_audio"))
            except SystemExit:
                audio_ok[cp.src] = False
        if not audio_ok[cp.src]:
            info["clip_audio_skipped"].append(f"{cp.id}: source {cp.src} has no audio stream")
            continue
        r = cp.speed_at(0.0)
        seg_len = abs(cp.src_out - cp.src_in)
        if seg_len < 1e-4 or abs(r) < 1e-6:
            continue
        af = _atempo_chain(abs(r)) + (",areverse" if r < 0 else "")
        try:
            seg = decode_audio(str(path), min(cp.src_in, cp.src_out), seg_len, SR, 2, af=af)
        except SystemExit:
            info["clip_audio_skipped"].append(f"{cp.id}: ffmpeg could not decode the clip audio")
            continue
        k = int(round((cp.t0 - t0) * SR))
        lo, hi = max(0, k), min(n, k + len(seg))
        if hi > lo:
            gain = 10 ** (float(au.get("gain_db", 0)) / 20)
            buf[lo:hi] += seg[lo - k:hi - k] * gain
            info["clip_audio"].append({"clip": cp.id, "gain_db": float(au.get("gain_db", 0)),
                                       "speed": round(r, 4), "reverse": r < 0,
                                       "seconds": round(len(seg) / SR, 3)})
    for i, s in enumerate(plan["sfx"]):
        d = s.get("d") or {"whoosh": 0.5, "riser": 2.0, "impact": 1.2, "tick": 0.03}[s["type"]]
        w = synth(s["type"], d, seed=i)
        start = s["t"] - t0
        if s["type"] in ("whoosh",):
            start -= d / 2
        elif s["type"] == "riser":
            start -= d  # riser ENDS at 'at'
        k = int(round(start * SR))
        lo, hi = max(0, k), min(n, k + len(w))
        if hi > lo:
            buf[lo:hi] += (w[lo - k:hi - k] * 10 ** (s.get("gain_db", -6) / 20))[:, None]
    pk = float(np.abs(buf).max())
    if pk > 0.89:
        buf *= 0.89 / pk
    # A loudness target only means anything for the whole mix: a fragment's integrated loudness is
    # not the programme's, so a --range render keeps the source level and says so.
    full = t0 <= 1e-6 and abs(t1 - plan["total_frames"] / plan["fps"]) < 1e-6
    target = m.get("loudness_lufs") if isinstance(m, dict) else None
    _write_wav(wav, buf)
    if target is not None:
        info["target_lufs"] = float(target)
        if not full:
            info["note"] = "partial render: loudness target not applied (measure the full mix instead)"
        elif target:
            ld = measure_loudness(wav)
            info["source_lufs"] = ld["lufs"]
            if ld["lufs"] is None or ld["lufs"] < -70:
                info["note"] = "mix is silent; loudness target skipped"
            else:
                gain = float(target) - ld["lufs"]
                info["gain_db"] = round(gain, 2)
                buf = buf * 10 ** (gain / 20)
                pk2 = float(np.abs(buf).max())
                if pk2 > 0.891:            # -1 dBFS sample peak as a headroom guard
                    buf *= 0.891 / pk2
                    info["capped"] = True
                _write_wav(wav, buf)
                ld = measure_loudness(wav)
                info["achieved_lufs"], info["true_peak_db"] = ld["lufs"], ld["true_peak_db"]
                if info["capped"]:
                    info["note"] = (f"target {target:g} LUFS needed {gain:+.1f} dB, but the peak "
                                    f"capped it: achieved {ld['lufs']} LUFS at {ld['true_peak_db']} dBTP")
                # true peak can still overshoot the sample peak after AAC encode; one corrective pass
                if ld["true_peak_db"] is not None and ld["true_peak_db"] > -0.9:
                    fix = -1.0 - ld["true_peak_db"]
                    buf = buf * 10 ** (fix / 20)
                    _write_wav(wav, buf)
                    ld = measure_loudness(wav)
                    info["achieved_lufs"], info["true_peak_db"] = ld["lufs"], ld["true_peak_db"]
                    info["capped"] = True
                    info["note"] = (f"true peak was over -1 dBTP; attenuated a further {fix:+.1f} dB "
                                    f"-> {ld['lufs']} LUFS at {ld['true_peak_db']} dBTP")
    return info


def _write_wav(wav, buf):
    pcm = (np.clip(buf, -1, 1) * 32767).astype("<i2")
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(pcm.tobytes())


# ======================= render driver =======================
def render(P, version, scale=1.0, frange=None, out=None, final=False, encoder="libx264", use_proxy=None):
    tl = load_json(P.timeline_path(version)) or die(f"timeline v{version:03d} not found")
    footage = load_json(P.p("analysis", "footage.json"), {"sources": {}})
    music = load_json(P.p("analysis", "music.json"))
    plan, err, warn = build_plan(tl, footage, music, P)
    if err:
        die("timeline invalid; run timeline_validate.py", errors=err)

    def fix_lut(g):
        """grade.lut.path is authored project-relative and must not depend on the cwd."""
        if isinstance(g, dict) and isinstance(g.get("lut"), dict) and g["lut"].get("path"):
            g["lut"]["path"] = str(P.p(g["lut"]["path"]))
    fix_lut(plan["grade"])
    for c in plan["clips"]:
        fix_lut(c.grade)
    W = int(round(plan["W"] * scale / 2) * 2)
    H = int(round(plan["H"] * scale / 2) * 2)
    fps = plan["fps"]
    f0, f1 = 0, plan["total_frames"]
    if frange:
        f0, f1 = max(0, int(round(frange[0] * fps))), min(f1, int(round(frange[1] * fps)))
    if f1 - f0 < 2:
        die("empty render range")
    use_proxy = (scale <= 0.75) if use_proxy is None else use_proxy
    used = {c.src for c in plan["clips"]}
    sources = {sid: Source(P.p(footage["sources"][sid]["proxy" if use_proxy else "render_source"]), W, H) for sid in used}
    src_files = {sid: P.p(footage["sources"][sid]["render_source"]) for sid in used}
    if encoder == "nvenc" and not nvenc_works():
        die("h264_nvenc is listed by this ffmpeg but a test encode failed, so a render would die "
            "minutes in; use libx264 (doctor.py reports nvenc_listed / nvenc_works)")
    eng = Engine(plan, sources, W, H)
    tmp_wav = P.p("renders", f".v{version:03d}.audio.wav")
    P.p("renders").mkdir(exist_ok=True)
    audio = mix_audio(plan, music, P, f0 / fps, f1 / fps, tmp_wav, src_files)
    if audio.get("capped"):
        warn.append(f"music.loudness_lufs: {audio['note']}")
    for s in audio.get("clip_audio_skipped") or []:
        warn.append(f"clip audio: {s}")
    full = frange is None
    if out is None:
        kind = "final" if final else "preview"
        out = P.render_path(version, kind) if full else P.p("renders", f"v{version:03d}.{kind}.r{f0 / fps:.1f}-{f1 / fps:.1f}.mp4")
    vcodec = ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "17" if final else "26", "-b:v", "0"] if encoder == "nvenc" else \
             ["-c:v", "libx264", "-preset", "slow" if final else "veryfast", "-crf", "15" if final else "24"]
    cmd = [FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{fps:g}", "-i", "-",
           "-i", str(tmp_wav), "-map", "0:v", "-map", "1:a", *vcodec, "-pix_fmt", "yuv420p", "-c:a", "aac",
           "-b:a", "320k" if final else "192k", "-movflags", "+faststart", "-shortest", str(out)]
    errlog = open(P.p("renders", f".v{version:03d}.ffmpeg.log"), "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errlog)
    t_start = time.time()
    try:
        for f in range(f0, f1):
            proc.stdin.write(np.ascontiguousarray(eng.frame(f)).tobytes())
            if (f - f0) % 30 == 0:
                log(f"frame {f - f0}/{f1 - f0}  {time.time() - t_start:.0f}s")
        proc.stdin.close()
    except BrokenPipeError:
        pass
    rc = proc.wait()
    errlog.close()
    tmp_wav.unlink(missing_ok=True)
    if rc != 0:
        die("ffmpeg encode failed", log=P.rel(P.p("renders", f".v{version:03d}.ffmpeg.log")))
    return dict(out=str(out), frames=f1 - f0, size=f"{W}x{H}", fps=fps, seconds=round(time.time() - t_start, 1),
                warnings=warn, full=full, audio=audio, timeline_sha=sha256(P.timeline_path(version)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int)
    ap.add_argument("--scale", type=float, default=0.5, help="0.5 = half-res preview (default)")
    ap.add_argument("--range", type=float, nargs=2, metavar=("START", "END"), help="render only this timeline interval (seconds)")
    ap.add_argument("--encoder", choices=["libx264", "nvenc"], default="libx264")
    add_project_arg(ap)
    a = ap.parse_args()
    P = get_project(a.project)
    with P.locked():
        st = P.state()
        v = a.version or st["current_version"]
        rec = st["versions"].get(str(v))
        if not rec:
            die("no such version; use state.py new-version")
        if rec["status"] == "presented" and not a.range:
            die(f"v{v:03d} was already presented to the user and is frozen; a change needs state.py new-version (authorized revision)")
        sha = sha256(P.timeline_path(v))
        if not a.range and rec["status"] == "rendered" and rec["timeline_sha"] != sha:
            if rec["self_fixes"] >= st["max_self_fixes"]:
                die(f"self-fix budget ({st['max_self_fixes']}) used up for v{v:03d}: run render_review.py, state.py present, and let the user decide")
            rec["self_fixes"] += 1
            P.save_state(st)
    r = render(P, v, a.scale, a.range, encoder=a.encoder)
    if not a.range:
        with P.locked():
            st = P.state()
            rec = st["versions"].get(str(v))
            rec["status"], rec["timeline_sha"] = "rendered", r["timeline_sha"]
            st["stage"] = "preview"
            P.event(st, "preview_rendered", version=v, scale=a.scale)
            P.save_state(st)
        r["self_fixes_used"] = rec["self_fixes"]
    r["out"] = P.rel(r["out"])
    emit({"ok": True, **r, "next": "python tools/render_review.py" if not a.range else "inspect the partial render / sheet"})


if __name__ == "__main__":
    main()