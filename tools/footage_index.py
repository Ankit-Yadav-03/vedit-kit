"""Index raw clips: copy to sources/, hash, proxy, scene cuts, quality metrics, motion peaks, contact sheets.
usage: footage_index.py <clip> [<clip> ...]
"""
import argparse, shutil
import cv2, numpy as np
from _common import *
from contact_sheet import make_sheet

PROXY_SHORT = 720


def make_proxy(src, dst, info):
    w, h = info["width"], info["height"]
    k = min(1.0, PROXY_SHORT / min(w, h))
    pw, ph = int(round(w * k / 2) * 2), int(round(h * k / 2) * 2)
    run([FFMPEG, "-y", "-v", "error", "-i", src, "-vf", f"scale={pw}:{ph},fps={info['fps']}", "-an", "-c:v", "libx264",
         "-g", "1", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p", dst])


def cv_can_read(path):
    cap = cv2.VideoCapture(str(path))
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    return ok


def make_cfr_full(src, dst, info):
    run([FFMPEG, "-y", "-v", "error", "-i", src, "-vf", f"fps={info['fps']}", "-an", "-c:v", "libx264",
         "-crf", "14", "-preset", "fast", "-pix_fmt", "yuv420p", dst])


def analyze_proxy(proxy):
    hists, luma, sharp, diff, shift = [], [], [], [], []
    prev = None
    for i, t, sm in scan_frames(proxy, 192):
        g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
        hists.append(hist_feature(sm))
        luma.append(float(g.mean()))
        sharp.append(float(cv2.Laplacian(g, cv2.CV_32F).var()))
        if prev is None:
            diff.append(0.0); shift.append((0.0, 0.0))
        else:
            diff.append(float(cv2.absdiff(g, prev).mean()))
            (dx, dy), _ = cv2.phaseCorrelate(prev.astype(np.float32), g.astype(np.float32))
            shift.append((dx, dy))
        prev = g
    return hists, np.array(luma), np.array(sharp), np.array(diff), np.array(shift)


def scenes_from(cuts, n, fps, min_len=0.4):
    b = [0] + cuts + [n]
    sc = []
    for a, z in zip(b, b[1:]):
        if sc and (z - a) / fps < min_len:
            sc[-1][1] = z
        else:
            sc.append([a, z])
    return sc


def index_source(P, path, existing=None):
    path = Path(path)
    if not path.exists():
        die(f"clip not found: {path}")
    existing = existing if existing is not None else {}
    base = path.stem.replace(" ", "_")
    src_sha = sha256(path)
    sid = base
    short_id = f"{base}_{src_sha[:6]}"
    full_id = f"{base}_{src_sha}"
    # Select an id without ever overwriting a different source file. Reusing an
    # id with the same content hash makes repeated indexing idempotent.
    while True:
        rec = existing.get(sid)
        if rec and rec.get("sha256") == src_sha:
            dst = P.p(rec.get("path", f"sources/{sid}{path.suffix.lower()}"))
            if dst.exists() and sha256(dst) != src_sha:
                die(f"recorded source {dst} does not match its recorded sha256; refusing to overwrite it")
            break
        if rec and rec.get("sha256") != src_sha:
            sid = short_id if sid == base else full_id
            if sid == full_id and full_id in existing and existing[full_id].get("sha256") != src_sha:
                die(f"source id collision for {path.name}; refusing to overwrite a different file")
            continue
        dst = P.p("sources", sid + path.suffix.lower())
        if dst.exists() and sha256(dst) != src_sha:
            if sid == full_id:
                die(f"source path collision for {path.name}; refusing to overwrite a different file")
            sid = short_id if sid == base else full_id
            continue
        break
    if not dst.exists() and path.resolve() != dst.resolve():
        shutil.copy2(path, dst)
    info = probe(str(dst))
    if "width" not in info:
        die(f"no video stream in {path.name}")
    warns = []
    proxy = P.p("proxies", f"{sid}.proxy.mp4")
    make_proxy(str(dst), str(proxy), info)
    render_src = dst
    if info["vfr"]:
        render_src = P.p("proxies", f"{sid}.cfr.mp4")
        make_cfr_full(str(dst), str(render_src), info)
        warns.append("variable frame rate: made a constant-frame-rate render copy")
    if render_src == dst and not cv_can_read(dst):
        render_src = P.p("proxies", f"{sid}.cfr.mp4")
        make_cfr_full(str(dst), str(render_src), info)
        warns.append(f"OpenCV cannot decode {info.get('codec')}: made an H.264 render copy")
    if info.get("transfer") in ("arib-std-b67", "smpte2084"):
        warns.append("HDR source (HLG/PQ): colours will look flat/washed unless tonemapped to SDR first")
    hists, luma, sharp, diff, shift = analyze_proxy(str(proxy))
    fps = probe(str(proxy))["fps"]
    n = len(hists)
    cuts = detect_cuts(hist_dists(hists), diff=diff)
    scenes = []
    hp = shift - np.array([np.convolve(shift[:, k], np.ones(5) / 5, mode="same") for k in (0, 1)]).T
    jitter = np.hypot(hp[:, 0], hp[:, 1])
    for k, (a, z) in enumerate(scenes_from(cuts, n, fps)):
        sl = slice(a, z)
        motion = diff[sl][1:] if z - a > 2 else diff[sl]
        mp = []
        if len(motion) > 8:
            sm = np.convolve(motion, np.ones(5) / 5, mode="same")
            for j in np.argsort(-sm)[:30]:
                t = (a + j + 1) / fps
                if all(abs(t - x) > 0.5 for x in mp):
                    mp.append(round(float(t), 2))
                if len(mp) >= 3:
                    break
        scenes.append({"i": k, "start": round(a / fps, 3), "end": round(z / fps, 3), "dur": round((z - a) / fps, 3),
                       "sharp": round(float(np.median(sharp[sl])), 1), "motion": round(float(motion.mean()), 2),
                       "luma": round(float(luma[sl].mean()), 1), "jitter": round(float(jitter[sl].mean()), 3),
                       "motion_peaks": mp})
    sheet = P.p("analysis", "contact_sheets", f"{sid}.jpg")
    cnt = min(30, max(12, int(info["duration"] / 1.5)))
    make_sheet(proxy, list(np.linspace(0, max(0, info["duration"] - .1), cnt)), sheet, cols=6, tile_w=200)
    return sid, {"path": P.rel(dst), "proxy": P.rel(proxy), "render_source": P.rel(render_src), "sha256": sha256(dst),
                 "duration": round(info["duration"], 3), "fps": info["fps"], "width": info["width"], "height": info["height"],
                 "vfr": info["vfr"], "has_audio": info["has_audio"], "scenes": scenes,
                 "contact_sheet": P.rel(sheet), "warnings": warns}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    add_project_arg(ap)
    a = ap.parse_args()
    P = get_project(a.project)
    fp = P.p("analysis", "footage.json")
    foot = load_json(fp) or {"sources": {}}
    for c in a.clips:
        log(f"indexing {c} ...")
        sid, rec = index_source(P, c, foot["sources"])
        foot["sources"][sid] = rec
    all_sh = [s["sharp"] for r in foot["sources"].values() for s in r["scenes"]]
    all_ji = [s["jitter"] for r in foot["sources"].values() for s in r["scenes"]]
    lo_sharp, hi_jit = np.percentile(all_sh, 25), np.percentile(all_ji, 75)
    for r in foot["sources"].values():
        for s in r["scenes"]:
            why = []
            if s["dur"] < 0.6: why.append("too_short")
            if s["sharp"] < lo_sharp and len(all_sh) > 3: why.append("soft")
            if s["jitter"] > hi_jit and s["jitter"] > 0.6 and len(all_ji) > 3: why.append("shaky")
            if s["luma"] < 30: why.append("dark")
            if s["luma"] > 225: why.append("blown_out")
            s["usable"], s["issues"] = not why, why
    save_json(fp, foot)
    with P.locked():
        st = P.state()
        st["stage"] = "analysis" if st["stage"] == "init" else st["stage"]
        P.event(st, "footage_indexed", n=len(a.clips))
        P.save_state(st)
    brief = {sid: {"dur": r["duration"], "res": f"{r['width']}x{r['height']}@{r['fps']}", "scenes": len(r["scenes"]),
                   "usable_s": round(sum(s["dur"] for s in r["scenes"] if s["usable"]), 1), "sheet": r["contact_sheet"],
                   "warnings": r["warnings"]} for sid, r in foot["sources"].items()}
    emit({"ok": True, "file": P.rel(fp), "sources": brief,
          "note": "VIEW each contact sheet to know what is actually in the footage; the numbers cannot tell you the subject. "
                  "Scene metrics (sharp/motion/jitter/luma/motion_peaks) are in footage.json."})


if __name__ == "__main__":
    main()
