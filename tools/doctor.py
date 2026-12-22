"""Environment check. usage: doctor.py"""
import shutil, subprocess, sys, tempfile
from _common import *


def main():
    res, bad = {}, []
    res["python"] = sys.version.split()[0]
    for mod in ("numpy", "cv2", "PIL"):
        try:
            m = __import__(mod)
            res[mod] = getattr(m, "__version__", "ok")
        except Exception as e:  # noqa
            res[mod] = f"MISSING ({e.__class__.__name__})"
            bad.append(f"pip install numpy opencv-python pillow  (missing {mod})")
    for exe in (FFMPEG, FFPROBE):
        w = shutil.which(exe)
        res[exe] = w or "MISSING"
        if not w:
            bad.append(f"{exe} not on PATH (winget install Gyan.FFmpeg, or set VEDIT_FFMPEG/VEDIT_FFPROBE)")
    if shutil.which(FFMPEG):
        enc = subprocess.run([FFMPEG, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        res["libx264"] = "libx264" in enc
        res["nvenc_listed"] = "h264_nvenc" in enc
        if res["nvenc_listed"]:
            t = subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.2",
                                "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True)
            res["nvenc_works"] = t.returncode == 0
        if not res["libx264"]:
            bad.append("ffmpeg lacks libx264")
    try:
        from PIL import ImageFont
        from timeline_render import find_font
        res["font"] = find_font("bold")
    except Exception as e:  # noqa
        res["font"] = f"none ({e})"
    res["git"] = shutil.which("git") or "missing (revision history will be skipped)"
    free = shutil.disk_usage(KIT).free / 1e9
    res["disk_free_gb"] = round(free, 1)
    if free < 10:
        bad.append("less than 10 GB free: proxies and renders will not fit comfortably")
    emit({"ok": not bad, "env": res, "problems": bad}, 0 if not bad else 1)


if __name__ == "__main__":
    main()
