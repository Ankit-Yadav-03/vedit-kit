"""Reference-edit segmentation: transition windows, cut refinement, transition classification.

This replaces the old "one frame per cut" heuristic. The three failures it fixes:
  * a gradual transition (dissolve / whip / dip / wipe) was reported as one arbitrary frame;
  * duration and direction were never measured, so "which transition" had to be guessed;
  * a dip or flash split into several false shots because the middle of the effect is stable.

Everything here is deterministic and numpy/OpenCV only. Every label carries a confidence
and a feature snapshot; anything that does not fit the built-in vocabulary is returned with
`type=None` (an `unmapped` measurement, not a guess).
"""
import math

import cv2
import numpy as np

from _common import hist_feature, scan_frames
from _timeline import default_anchor

DIRS = ("left", "right", "up", "down")
MAX_DUR_S = 1.8          # longer sustained change is camera motion, not a transition
CHANGE_FLOOR = 0.075     # below this a frame-to-frame change is texture/motion noise
TIE_MS = 15.0            # two anchors closer than this are indistinguishable


# ---------------------------------------------------------------- scan
def scan(video, max_s, width=256):
    """Per-frame features. `h` is a list of colour histograms; the rest are numpy arrays.
    `samples` holds every 6th small frame for palette/grade measurement."""
    feats = {k: [] for k in ("h", "luma", "sharp", "diff", "mag", "logs", "tx", "ty", "rot", "coh")}
    samples = []
    prev = None
    for i, t, sm in scan_frames(video, width):
        if t > max_s:
            break
        g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
        feats["h"].append(hist_feature(sm))
        feats["luma"].append(float(g.mean()))
        feats["sharp"].append(float(cv2.Laplacian(g, cv2.CV_32F).var()))
        if i % 6 == 0:
            samples.append(sm)
        mag = logs = tx = ty = rot = coh = 0.0
        if prev is None:
            feats["diff"].append(0.0)
        else:
            feats["diff"].append(float(cv2.absdiff(g, prev).mean()))
            p0 = cv2.goodFeaturesToTrack(prev, 120, 0.01, 8)
            if p0 is not None and len(p0) >= 8:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, winSize=(21, 21), maxLevel=3)
                ok = st.ravel() == 1
                if ok.sum() >= 8:
                    a, b = p0[ok].reshape(-1, 2), p1[ok].reshape(-1, 2)
                    delta = b - a
                    mag = float(np.median(np.hypot(delta[:, 0], delta[:, 1])))
                    tx, ty = float(np.median(delta[:, 0])), float(np.median(delta[:, 1]))
                    tol = max(2.0, 0.30 * mag)
                    coh = float(np.mean(np.hypot(delta[:, 0] - tx, delta[:, 1] - ty) <= tol))
                    M, _ = cv2.estimateAffinePartial2D(a, b)
                    if M is not None:
                        s = float(np.hypot(M[0, 0], M[1, 0]))
                        logs, rot = math.log(max(s, 1e-3)), math.degrees(math.atan2(M[1, 0], M[0, 0]))
                        tx, ty = float(M[0, 2]), float(M[1, 2])
        feats["mag"].append(mag); feats["logs"].append(logs)
        feats["tx"].append(tx); feats["ty"].append(ty)
        feats["rot"].append(rot); feats["coh"].append(coh)
        prev = g
    out = {k: (v if k in ("h", "samples") else np.asarray(v, dtype=float)) for k, v in feats.items()}
    out["samples"] = samples
    return out


def change_series(feats):
    """Frame-to-frame change in [0,1]. `d[i]` is the change from frame i-1 to frame i."""
    h, diff = feats["h"], feats["diff"]
    n = len(h)
    d = np.zeros(n)
    for i in range(1, n):
        a = np.asarray(h[i - 1], np.float32)
        b = np.asarray(h[i], np.float32)
        d[i] = cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)
    d = np.maximum(d, np.minimum(1.0, diff / 100.0))
    return d


def _robust(x):
    x = np.asarray(x, float)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med))) * 1.4826 + 1e-9
    return med, mad


def _runs(mask, max_gap=0, min_len=1):
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    spans = [[int(idx[0]), int(idx[0]) + 1]]
    for i in idx[1:]:
        if int(i) - spans[-1][1] <= max_gap:
            spans[-1][1] = int(i) + 1
        else:
            spans.append([int(i), int(i) + 1])
    return [(a, b) for a, b in spans if b - a >= min_len]


def detect_windows(d, fps, feats=None, max_dur_s=MAX_DUR_S):
    """Transition windows [a,b) from the change series.

    A soft transition is a *run* of elevated frame-to-frame change; a hard cut is a single
    frame spike. Short stable gaps are merged so a dip-to-black or a flash stays one window
    instead of splitting into two lobes.
    """
    n = len(d)
    if n < 5:
        return []
    med, mad = _robust(d[1:])
    hi = max(0.28, med + 7.0 * mad)
    lo = max(CHANGE_FLOOR, med + 3.0 * mad)
    mask = d >= lo
    raw = _runs(mask, max_gap=3, min_len=1)
    max_len = max(2, int(round(max_dur_s * fps)))
    windows = []
    for a, b in raw:
        # A single weak spike is usually noise; keep it only if it is a genuine cut.
        if b - a == 1 and d[a] < hi:
            continue
        if b - a > max_len:
            # long sustained change = camera motion / a very long dissolve; split off the
            # strongest sub-window instead of swallowing the shot.
            win = int(min(max_len, max(4, b - a)))
            j = a + int(np.argmax(d[a:b]))
            a, b = max(a, j - win // 2), min(b, j + win // 2 + win % 2)
        windows.append({"a": a, "b": b, "peak": float(d[a:b].max()), "hi": hi, "lo": lo})
    if feats is not None:
        keep = []
        for w in windows:
            a, b = w["a"], w["b"]
            sep = _sep_hist(feats, a, b, n)
            L = feats["luma"]
            l0 = float(np.median(L[max(0, a - 6):max(1, a)])) if a > 0 else float(L[a])
            l1 = float(np.median(L[b:min(n, b + 6)])) if b < n else float(L[b - 1])
            extreme = (L[a:b].max() > max(l0, l1) + 30 and L[a:b].max() > 190) or \
                      (L[a:b].min() < max(10.0, 0.30 * min(l0, l1)) and L[a:b].min() < 55)
            flow = float(np.median(feats["mag"][a:b]))
            if sep >= 0.15 or extreme or flow >= 2.5:
                keep.append(w)
        windows = keep
    return windows


def _sep_hist(feats, a, b, n):
    h = feats["h"]
    pre = np.mean(np.asarray(h[max(0, a - 4):max(1, a)], np.float32), axis=0)
    post = np.mean(np.asarray(h[b:min(n, b + 4)], np.float32), axis=0)
    return float(cv2.compareHist(pre.astype(np.float32), post.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))


def refine_cut(d, a, b):
    """Perceptual cut frame: the 50 % point of the change path through the window."""
    if b <= a:
        return a
    if b - a <= 1:
        return a
    w = np.clip(d[a:b], 0, None)
    total = float(w.sum())
    if total <= 1e-9:
        return a + (b - a) // 2
    k = a + int(np.searchsorted(np.cumsum(w), 0.5 * total))
    return int(min(max(k, a), b - 1))


# ---------------------------------------------------------------- spatial pass
def read_window(video, f0, f1, width=320):
    """Read frames [f0,f1) from the proxy at `width`. Returns {frame_index: bgr}."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return {}
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = max(0, int(f0))
    f1 = min(n, int(f1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    out = {}
    for f in range(f0, f1):
        ok, fr = cap.read()
        if not ok:
            break
        h = max(2, int(round(fr.shape[0] * width / fr.shape[1])))
        out[f] = cv2.resize(fr, (width, h), interpolation=cv2.INTER_AREA)
    cap.release()
    return out


def _first_change(conf, axis):
    """For each column/row, the first window frame where it is more than half changed."""
    if axis == 0:      # columns
        c = conf.mean(axis=1)          # (frames, W)
    else:              # rows
        c = conf.mean(axis=2)          # (frames, H)
    first = np.full(c.shape[1], -1, dtype=float)
    for i in range(c.shape[0]):
        newly = (c[i] > 0.5) & (first < 0)
        first[newly] = i
    return first


def _fit_front(first, n_frames):
    valid = first >= 0
    if valid.sum() < max(8, 0.3 * len(first)):
        return None
    x = np.arange(len(first), dtype=float)[valid]
    y = first[valid]
    if y.max() - y.min() < 1.0:
        return None
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum()) + 1e-9
    return {"slope": float(coef[0]), "r2": 1.0 - ss_res / ss_tot,
            "span": float((y.max() - y.min()) / max(1, n_frames))}


def spatial_features(video, a, b, k, fps, width=320):
    """Spatial evidence for one transition window: wipe/slide front, blockiness, RGB split."""
    frames = read_window(video, a - 3, b + 3, width)
    if len(frames) < 3:
        return {}
    order = [f for f in range(a, b) if f in frames]
    pre_keys = [f for f in range(a - 3, a) if f in frames] or [order[0]]
    post_keys = [f for f in range(b, b + 3) if f in frames] or [order[-1]]
    gray = {f: cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) for f, fr in frames.items()}
    pre = np.median(np.stack([gray[f] for f in pre_keys]), axis=0).astype(np.float32)
    conf = np.stack([np.clip((np.abs(gray[f].astype(np.float32) - pre) - 6.0) / 40.0, 0, 1) for f in order])
    heights, widths = conf.shape[1:]
    out = {"n": len(order)}
    col = _fit_front(_first_change(conf, 0), len(order))
    row = _fit_front(_first_change(conf, 1), len(order))
    best = None
    for axis, fit in (("x", col), ("y", row)):
        if fit and (best is None or fit["span"] * fit["r2"] > best[1]["span"] * best[1]["r2"]):
            best = (axis, fit)
    if best:
        axis, fit = best
        out["front"] = {"axis": axis, **fit}
        # slide_left / wipe_left: rightmost columns change first -> slope negative
        if fit["r2"] > 0.7 and fit["span"] > 0.45:
            if axis == "x":
                out["front_dir"] = "left" if fit["slope"] < 0 else "right"
            else:
                out["front_dir"] = "up" if fit["slope"] < 0 else "down"
    # radial / iris: first-change time vs radius and vs angle
    yy, xx = np.mgrid[0:heights, 0:widths].astype(np.float32)
    rad = np.hypot((xx - widths / 2) / max(widths / 2, 1), (yy - heights / 2) / max(heights / 2, 1))
    ang = (np.arctan2(xx - widths / 2, -(yy - heights / 2)) / (2 * np.pi)) % 1.0
    first_map = np.full((heights, widths), np.nan, np.float32)
    for i in range(len(order)):
        newly = (conf[i] > 0.5) & np.isnan(first_map)
        first_map[newly] = i
    for name, coord, bins in (("radial", rad, 6), ("angular", ang, 8)):
        idx = np.clip((coord * bins).astype(int), 0, bins - 1)
        vals = [np.nanmedian(first_map[idx == j]) for j in range(bins)]
        if not all(np.isfinite(vals)):
            continue
        vals = np.asarray(vals, float)
        if vals.max() - vals.min() <= 1.0:
            continue
        coef = np.polyfit(np.arange(bins), vals, 1)
        pred = np.polyval(coef, np.arange(bins))
        r2 = 1 - ((vals - pred) ** 2).sum() / (((vals - vals.mean()) ** 2).sum() + 1e-9)
        if r2 > 0.8 and abs(coef[0]) > 0.30:
            if name == "radial":
                if coef[0] < 0:          # centre changes first = iris opens from the centre
                    out["radial"] = {"slope": float(coef[0]), "r2": float(r2), "kind": "iris"}
            else:
                out["angular"] = {"slope": float(coef[0]), "r2": float(r2)}
    # blockiness (pixelate) and channel split (glitch)
    out["blockiness"] = float(np.median([_blockiness(gray[f]) for f in order])) if order else 1.0
    out["rgb_shift"] = _rgb_shift([frames[f] for f in order])
    return out


def _blockiness(g):
    """Peak ratio of gradient energy on block boundaries vs elsewhere."""
    d = np.abs(np.diff(g.astype(np.float32), axis=1))
    prof = d.mean(0)
    best = 1.0
    for bs in (6, 8, 10, 12, 16, 20, 24, 32):
        if bs >= len(prof) - 1:
            continue
        idx = np.arange(bs, len(prof), bs)
        on = float(prof[idx].mean())
        off = float(np.delete(prof, idx).mean()) + 1e-6
        best = max(best, on / off)
    return best


def _rgb_shift(frames):
    shifts = []
    for fr in frames:
        r = fr[..., 2].astype(np.float32)
        b = fr[..., 0].astype(np.float32)
        try:
            (dx, dy), resp = cv2.phaseCorrelate(r, b)
            if resp > 0.05:
                shifts.append(float(math.hypot(dx, dy)))
        except cv2.error:
            pass
    return float(np.median(shifts)) if shifts else 0.0


# ---------------------------------------------------------------- classification
def _map_type(kind, direction):
    if kind == "hard_cut":
        return "cut"
    if kind in ("dissolve", "blur_dissolve", "dip_black", "flash", "zoom_in", "zoom_out",
                "spin", "glitch", "pixelate", "radial_wipe", "iris", "shake_cut"):
        return kind
    if kind in ("whip", "push", "slide", "wipe") and direction:
        return f"{kind}_{direction}"
    return None


def classify(feats, a, b, k, fps, spatial=None):
    """Classify one transition window. Returns a dict (never raises for bad input)."""
    spatial = spatial or {}
    L, S, M = feats["luma"], feats["sharp"], feats["mag"]
    TX, TY, LG, RT, CO = feats["tx"], feats["ty"], feats["logs"], feats["rot"], feats["coh"]
    n = len(L)
    dur = max(1, b - a)
    l0 = float(np.median(L[max(0, a - 6):max(1, a)])) if a > 0 else float(L[a])
    l1 = float(np.median(L[b:min(n, b + 6)])) if b < n else float(L[b - 1])
    s0 = float(np.median(S[max(0, a - 6):max(1, a)])) if a > 0 else float(S[a])
    s1 = float(np.median(S[b:min(n, b + 6)])) if b < n else float(S[b - 1])
    sbase = max(1.0, (s0 + s1) / 2)
    Lw, Sw = L[a:b], S[a:b]
    valid = (Lw > 18) & (Sw > 1.5)
    if valid.sum() < max(2, dur // 3):
        valid = np.ones(dur, bool)
    flow = float(np.median(M[a:b][valid]))
    coh = float(np.median(CO[a:b][valid]))
    tx = float(np.median(TX[a:b][valid]))
    ty = float(np.median(TY[a:b][valid]))
    pan_speed = flow * fps / 256.0                      # frame widths / s
    lg = LG[a:b][valid]
    zoom_total = float(np.sum(lg))
    zoom_rate = zoom_total * fps / dur
    # A blurry pan can produce a couple of wild scale estimates. Trust a zoom only when the
    # frames agree on its direction and the total is big enough to be a real effect.
    nz = lg[np.abs(lg) > 1e-4]
    zoom_agree = float(np.mean(np.sign(nz) == np.sign(zoom_total))) if len(nz) else 0.0
    rot_total = float(np.sum(RT[a:b][valid]))
    sharp_ratio = float(np.min(Sw[valid]) / sbase) if len(Sw[valid]) else 1.0
    lmax, lmin = float(np.max(Lw)), float(np.min(Lw))
    sep = _sep_hist(feats, a, b, n)
    block = float(spatial.get("blockiness", 1.0))
    rgb_shift = float(spatial.get("rgb_shift", 0.0))
    front = spatial.get("front")
    front_dir = spatial.get("front_dir")

    kind, conf = "hard_cut", 0.55
    direction = None
    params = {}

    if lmax > max(l0, l1) + 30 and lmax > 190:
        kind = "flash"
        k = a + int(np.argmax(Lw))
        conf = min(0.95, 0.55 + (lmax - max(l0, l1)) / 180.0)
        params = {"peak": round((lmax - max(l0, l1)) / 255.0, 3)}
    elif lmin < max(10.0, 0.30 * min(l0, l1)) and lmin < 55:
        kind = "dip_black"
        k = a + int(np.argmin(Lw))
        conf = min(0.95, 0.55 + (min(l0, l1) - lmin) / max(min(l0, l1), 1.0))
        params = {"depth": round(max(0.0, (min(l0, l1) - lmin) / 255.0), 3)}
    elif rgb_shift > 2.0 and dur >= 2:
        kind = "glitch"
        conf = min(0.82, 0.40 + rgb_shift / 8.0)
        params = {"rgb_shift_px": round(rgb_shift, 1)}
    elif abs(rot_total) > 25 and abs(rot_total) / (dur / fps) > 160:
        kind = "spin"
        conf = min(0.85, 0.40 + abs(rot_total) / 160.0)
        params = {"rotation_deg": round(rot_total, 1)}
    elif abs(zoom_rate) > 1.0 and abs(zoom_rate) > pan_speed * 1.5 and zoom_agree >= 0.6 \
            and abs(zoom_total) > 0.06:
        kind = "zoom_in" if zoom_total > 0 else "zoom_out"
        conf = min(0.85, 0.42 + abs(zoom_rate) / 3.0)
        params = {"zoom_factor": round(float(math.exp(abs(zoom_total))), 3), "rate_per_s": round(abs(zoom_rate), 2)}
    elif spatial.get("radial") and spatial["radial"]["r2"] > 0.85 and pan_speed < 0.35:
        kind = "iris"
        conf = min(0.75, 0.35 + spatial["radial"]["r2"] * 0.3)
    elif spatial.get("angular") and spatial["angular"]["r2"] > 0.85 and pan_speed < 0.35:
        kind = "radial_wipe"
        conf = min(0.75, 0.35 + spatial["angular"]["r2"] * 0.3)
    elif front and front.get("r2", 0) > 0.72 and front.get("span", 0) > 0.45 and pan_speed < 0.30:
        kind = "wipe"
        direction = front_dir
        conf = min(0.80, 0.38 + front["r2"] * 0.35)
        params = {"front_r2": round(front["r2"], 2), "span": round(front["span"], 2)}
    elif dur >= 3 and pan_speed > 0.30 and (coh > 0.45 or pan_speed > 1.2):
        # A fast whip destroys its own feature tracking (motion blur), so low coherence is
        # evidence *for* a whip, not against one. Only demand coherence at moderate speeds,
        # and never call a 1-2 frame event a whip: that is a cut with a blended frame.
        direction = front_dir or (("left" if tx < 0 else "right") if abs(tx) >= abs(ty)
                                  else ("up" if ty < 0 else "down"))
        if sharp_ratio < 0.45:
            kind = "whip"
            params = {"motion_px": round(flow, 1), "blur_sharp_ratio": round(sharp_ratio, 2)}
            conf = min(0.88, 0.45 + (0.45 - sharp_ratio) + pan_speed / 8.0)
        elif front and front.get("r2", 0) > 0.72 and front.get("span", 0) > 0.45:
            kind = "slide"
            params = {"motion_px": round(flow, 1), "front_r2": round(front["r2"], 2)}
            conf = min(0.82, 0.42 + front["r2"] * 0.3)
        else:
            kind = "push"
            params = {"motion_px": round(flow, 1)}
            conf = min(0.78, 0.40 + pan_speed / 3.0)
        params["pan_widths_per_s"] = round(pan_speed, 2)
    elif block > 1.5 and sharp_ratio < 0.60 and pan_speed < 0.35 and dur >= 2:
        kind = "pixelate"
        conf = min(0.85, 0.40 + (block - 1.5))
        params = {"block_ratio": round(block, 2)}
    elif pan_speed > 0.45 and coh < 0.35 and dur <= 6:
        kind = "shake_cut"
        conf = 0.45
        params = {"motion_px": round(flow, 1), "coherence": round(coh, 2)}
    elif sharp_ratio < 0.45 and dur >= 3:
        kind = "blur_dissolve"
        conf = min(0.7, 0.35 + (0.45 - sharp_ratio))
        params = {"blur_sharp_ratio": round(sharp_ratio, 2)}
    elif dur >= 3:
        kind = "dissolve"
        conf = min(0.7, 0.35 + dur / 40.0)
        params = {"hist_separation": round(sep, 2)}
    else:
        kind = "hard_cut"
        conf = 0.7 if sep >= 0.25 else 0.45

    direction = direction if direction in DIRS else None
    mapped = _map_type(kind, direction)
    shot_change = bool(sep >= 0.20 or mapped in ("whip_left", "whip_right", "whip_up", "whip_down",
                                                 "push_left", "push_right", "push_up", "push_down",
                                                 "slide_left", "slide_right", "slide_up", "slide_down",
                                                 "zoom_in", "zoom_out", "spin", "cut")
                       or (dur >= 3 and kind in ("dissolve", "blur_dissolve", "pixelate")))
    return {
        "kind": kind, "type": mapped, "direction": direction, "mapped": mapped is not None,
        "dur_frames": dur, "start_frame": a, "end_frame": b, "cut_frame": int(k),
        "confidence": round(float(conf), 2), "shot_change": shot_change,
        "params": params,
        "features": {"flow_px": round(flow, 2), "coherence": round(coh, 2),
                     "pan_widths_per_s": round(pan_speed, 2), "zoom_log_total": round(zoom_total, 3),
                     "rotation_deg": round(rot_total, 1), "sharp_ratio": round(sharp_ratio, 2),
                     "hist_separation": round(sep, 2), "blockiness": round(block, 2),
                     "rgb_shift_px": round(rgb_shift, 1), "luma_min": round(lmin, 1),
                     "luma_max": round(lmax, 1)},
    }


def recommend_anchor(a, b, k, fps, beats, typ=None):
    """Which part of the window sits on a beat: start, cut or end.

    An effect that is exactly one beat long has *both* edges on beats, so the offsets alone
    cannot tell start-anchoring from end-anchoring. When the winner and the type's default
    anchor are within `TIE_MS` we keep the default and say the measurement was ambiguous,
    instead of turning a 1 ms difference into evidence.
    """
    if beats is None or len(beats) == 0:
        return None
    beats = np.asarray(beats, float)

    def off(t):
        i = int(np.argmin(np.abs(beats - t)))
        return float((t - beats[i]) * 1000.0)

    # frame b is the first frame of the fully-visible incoming shot, so an end-anchored effect
    # completes *at* b, not at b-1
    cand = {"cut": off(k / fps), "end": off(b / fps), "start": off(a / fps)}
    best = min(cand, key=lambda name: abs(cand[name]))
    dflt = default_anchor(typ) if typ else "cut"
    better = abs(cand[dflt]) - abs(cand[best])
    chosen = dflt if better <= TIE_MS else best
    anchor_t = k / fps if chosen == "cut" else (b / fps if chosen == "end" else a / fps)
    j = int(np.argmin(np.abs(beats - anchor_t)))
    return {"anchor": chosen, "offsets_ms": {name: round(v, 1) for name, v in cand.items()},
            "ambiguous": bool(chosen != best), "default_anchor": dflt,
            "beat_time": round(float(beats[j]), 3), "anchor_time": round(float(anchor_t), 3)}
