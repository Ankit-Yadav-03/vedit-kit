"""Contact sheet with burned-in timecodes. Library + CLI.
usage: contact_sheet.py <video> --out sheet.jpg [--start S --end E --n 24 | --times 1.0 2.5 ...] [--cols 6 --tile 240]
"""
import argparse
import cv2, numpy as np
from _common import *


def make_sheet(video, times, out, cols=6, tile_w=240, labels=None):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tiles = []
    for k, t in enumerate(times):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(n - 1, int(round(t * fps)))))
        ok, fr = cap.read()
        if not ok:
            continue
        h = int(fr.shape[0] * tile_w / fr.shape[1])
        fr = cv2.resize(fr, (tile_w, h), interpolation=cv2.INTER_AREA)
        label = labels[k] if labels else fmt_tc(t)
        cv2.rectangle(fr, (0, 0), (8 + 9 * len(label), 18), (0, 0, 0), -1)
        cv2.putText(fr, label, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(fr)
    cap.release()
    if not tiles:
        return None
    th = max(t.shape[0] for t in tiles)
    rows = []
    for i in range(0, len(tiles), cols):
        row = tiles[i:i + cols]
        row = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in row]
        row += [np.zeros_like(row[0])] * (cols - len(row))
        rows.append(np.hstack(row))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return str(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--end", type=float)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--times", type=float, nargs="*")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--tile", type=int, default=240)
    a = ap.parse_args()
    if a.times:
        ts = a.times
    else:
        end = a.end or probe(a.video)["duration"]
        ts = list(np.linspace(a.start, max(a.start, end - 0.05), a.n))
    r = make_sheet(a.video, ts, a.out, a.cols, a.tile)
    emit({"ok": bool(r), "sheet": r, "tiles": len(ts)})
