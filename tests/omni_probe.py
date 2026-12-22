"""Capability probe for the local LFM3-omni model (Ollama). MANUAL — not part of the suite.

This exists to answer one question with measurements instead of hope: can a local omni model
be trusted for the things the pipeline would need from it — naming a transition, timing it,
and hearing a whoosh or a tempo change?

It is deliberately *not* wired into `reference_analyze`. Run it after changing models:

    python tests/omni_probe.py            # full, ~2 min (needs projects/gallery/renders/v001.preview.mp4)
    python tests/omni_probe.py --quick    # no gallery, ~30 s
    python tests/omni_probe.py --json out.json

The bar for each check is what the pipeline needs, not what the model can do:
  * transition naming >= 80% on rendered transitions, 5-way forced choice (chance 20%)
  * specificity: no invented transition on a clean window
  * timing within 1 frame on a labelled strip
  * audio onset within 2 frames, no false positive on a clean window, BPM within 5%

Everything here is measured against known ground truth: the synthetic reference from
tests/reference_ground_truth.py, the rendered gallery from tests/transition_gallery.py, and
its own audio. Ollama absent -> prints "skipped" and exits 0.
"""
import argparse
import base64
import binascii
import io
import json
import math
import random
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

KIT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KIT / "tests"))
sys.path.insert(0, str(KIT / "tools"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import reference_ground_truth as gt  # noqa: E402

HOST = "http://localhost:11434"
MODEL = "lfm3-omni"
NATIVE = "/api/chat"
OPENAI = "/v1/chat/completions"
TRANSCRIBE = "/v1/audio/transcriptions"
SPEECH = "/v1/audio/speech"

GLOSS = {
    "hard_cut": "instant change, no blend",
    "dissolve": "gradual cross-fade between the two shots",
    "blur_dissolve": "cross-fade that is also blurred",
    "dip_black": "picture fades to black, then the new shot appears",
    "flash": "picture fades to white, then the new shot appears",
    "glitch": "digital glitch, colour channels separate or jump",
    "iris": "circular iris opening or closing",
    "pixelate": "picture breaks into blocks",
    "radial_wipe": "wipe sweeping around the centre like a clock hand",
    "shake_cut": "violent camera shake at the change",
    "spin": "picture rotates",
    "zoom_in": "picture scales up",
    "zoom_out": "picture scales down",
}
for _b, _d, _k in [("whip", "fast blurred pan", "pan"), ("push", "new shot pushes the old one off", "push"),
                   ("slide", "new shot slides in over the old", "slide"), ("wipe", "hard edge sweeps across", "wipe")]:
    for _dir in ("left", "right", "up", "down"):
        GLOSS[f"{_b}_{_dir}"] = f"{_d}, moving {_dir}"

RESULTS = []


# ---------------------------------------------------------------- transport
def _req(url, body=None, ctype="application/json", timeout=900):
    data = None
    if body is not None:
        data = json.dumps(body).encode() if ctype == "application/json" else body
    r = urllib.request.Request(url, data=data, headers={"Content-Type": ctype})
    t0 = time.time()
    with urllib.request.urlopen(r, timeout=timeout) as f:
        raw = f.read()
        head = dict(f.headers)
    return raw, head, time.time() - t0


def chat(messages, schema=None, model=MODEL, **opts):
    body = {"model": model, "stream": False, "messages": messages, "options": {"temperature": 0, **opts}}
    if schema:
        body["format"] = schema
    raw, _, dt = _req(HOST + NATIVE, body)
    return json.loads(raw)["message"]["content"], dt


def audio_chat(text, wav_data, **opts):
    """Audio in, text out. Only the OpenAI-compatible endpoint accepts `input_audio`;
    the native /api/chat silently ignores any audio field (see README known limits)."""
    body = {"model": MODEL, "temperature": 0, "max_tokens": 200, "messages": [
        {"role": "user", "content": [
            {"type": "text", "text": text},
            {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav_data).decode(),
                                                    "format": "wav"}}]}]}
    raw, _, dt = _req(HOST + OPENAI, body)
    return json.loads(raw)["choices"][0]["message"]["content"], dt


def b64_image(img, width=None):
    if width and img.shape[1] != width:
        h = max(2, int(round(img.shape[0] * width / img.shape[1])))
        img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf.tobytes()).decode()


def wav_bytes(y, sr):
    pcm = (np.clip(y, -1, 1) * 32767).astype(np.int16)
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return b.getvalue()


def _multipart(fields, files):
    boundary = "----veditprobe" + binascii.hexlify(type(0).__name__.encode()).decode()
    out = io.BytesIO()
    for k, v in fields.items():
        out.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    for k, (fname, data, mime) in files.items():
        out.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fname}\"\r\n"
                  f"Content-Type: {mime}\r\n\r\n".encode())
        out.write(data)
        out.write(b"\r\n")
    out.write(f"--{boundary}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={boundary}"


def transcribe(data, model=MODEL):
    body, ctype = _multipart({"model": model, "response_format": "json"}, {"file": ("a.wav", data, "audio/wav")})
    raw, _, _ = _req(HOST + TRANSCRIBE, body, ctype)
    return json.loads(raw)


def speech(text, model=MODEL):
    raw, head, dt = _req(HOST + SPEECH, {"model": model, "input": text, "response_format": "wav"})
    return raw, head.get("Content-Type", ""), dt


# ---------------------------------------------------------------- checks
def check(name, ok, detail, need):
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail, "needs": need})
    print(f"  {'PASS' if ok else 'FAIL'}  {name:44s} {detail}   (needs {need})")


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    fs = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fs.append(f)
    cap.release()
    return fs


def strip(frames, idxs, width=200, label=True):
    tiles = []
    for n, i in enumerate(idxs, 1):
        t = frames[min(max(i, 0), len(frames) - 1)]
        t = cv2.resize(t, (width, max(2, int(t.shape[0] * width / t.shape[1]))), interpolation=cv2.INTER_AREA)
        s = np.full((22, width, 3), 12, np.uint8)
        txt = f"#{n} f{i}" if label else f"#{n}"
        cv2.putText(s, txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([t, s]))
    return np.hstack(tiles)


def pick_letter(answer, options):
    letter = next((c for c in answer.strip().upper() if c in "ABCDE"), None)
    return options["ABCDE".index(letter)] if letter else None


# ---------------------------------------------------------------- video
def test_gallery(limit=28):
    """28 rendered transitions, 5-way forced choice. Chance is 20%."""
    vid = KIT / "projects/gallery/renders/v001.preview.mp4"
    if not vid.exists():
        print("  skip  gallery not rendered; run tests/transition_gallery.py for the naming test")
        return
    from _timeline import TRANSITIONS, default_anchor
    import _capabilities
    types = sorted(TRANSITIONS - {"cut"})
    reg = _capabilities.load()
    labels = list(types) + _capabilities.effect_ids(reg)
    anchors = [default_anchor(t) for t in types] + [
        ((reg["effects"][e]["layers"].get("timing") or {}).get("anchor")
         or default_anchor(_capabilities.base_type(reg["effects"][e], "right"))) for e in _capabilities.effect_ids(reg)]
    items = [(lab, anc) for lab, anc in zip(labels, anchors) if lab in GLOSS][:limit]
    frames = read_frames(vid)
    fps = 30.0
    rng = random.Random(7)
    pool = sorted(GLOSS)
    hits, rows, secs = 0, [], []
    for lab, anc in items:
        cut = labels.index(lab) + 1.0
        t0 = cut - 0.55 if anc == "end" else cut - 0.35
        idxs = [int(round((t0 + k * 0.15) * fps)) for k in range(5)]
        opts = [lab] + rng.sample([p for p in pool if p != lab], 4)
        rng.shuffle(opts)
        lines = "\n".join(f"{chr(65 + k)}. {o} - {GLOSS[o]}" for k, o in enumerate(opts))
        q = (f"These 5 frames are in time order around ONE shot change in a video edit.\n"
             f"Which describes the change?\n{lines}\nAnswer with the letter only.")
        ans, dt = chat([{"role": "user", "content": q, "images": [b64_image(strip(frames, idxs))]}])
        secs.append(dt)
        got = pick_letter(ans, opts)
        hits += got == lab
        rows.append({"truth": lab, "answer": ans[:40], "pick": got, "ok": got == lab})
    n = len(items)
    acc = hits / n
    p = sum(math.comb(n, i) * 0.2 ** i * 0.8 ** (n - i) for i in range(hits, n + 1))
    print(f"        naming on {n} rendered transitions: {hits}/{n} = {acc:.0%} "
          f"(chance 20%, P(>= {hits} by luck) = {p:.3f})")
    check("names rendered transitions (5-way)", acc >= 0.80, f"{acc:.0%}",
          ">= 80%")
    RESULTS[-1]["rows"] = rows
    RESULTS[-1]["p_chance"] = round(p, 4)
    return secs


def test_freeform(frames):
    """Does it invent a name when nothing is forced? Truth: 4 known transitions."""
    truth = [("dissolve", 56, 64), ("whip_right", 105, 119), ("flash", 174, 185), ("dip_black", 235, 244)]
    vocab = ", ".join(sorted(GLOSS))
    hits = []
    for lab, a, b in truth:
        mid = (a + b) // 2
        idx = [max(0, min(len(frames) - 1, i)) for i in (mid - 6, mid - 2, mid, mid + 2, mid + 6)]
        q = ("These frames are one shot change in a video edit. Name the transition using only these words: "
             f"{vocab}. Answer with one word.")
        ans, _ = chat([{"role": "user", "content": q, "images": [b64_image(x) for x in [frames[i] for i in idx]]}])
        low = ans.lower().replace(" ", "_")
        got = next((w for w in sorted(GLOSS, key=len, reverse=True) if w in low), None)
        hits.append(got == lab)
        print(f"        {lab:16s} -> {got}   {ans[:60]!r}")
    acc = sum(hits) / len(hits)
    check("names synthetic transitions (free form)", acc >= 0.80, f"{acc:.0%}", ">= 80%")


def test_specificity(frames):
    """A clean window inside a shot must not be called a transition."""
    clean = [(70, 80), (130, 140), (150, 160), (260, 270)]
    opts = ["hard_cut", "dissolve", "flash", "no change", "dip_black"]
    wrong = 0
    for a, b in clean:
        idx = [a + k * ((b - a) // 4) for k in range(5)]
        lines = "\n".join(f"{chr(65 + k)}. {o}" for k, o in enumerate(opts))
        q = ("These 5 frames are in time order, all from the SAME shot.\nWhich describes the change?\n"
             f"{lines}\nAnswer with the letter only.")
        ans, _ = chat([{"role": "user", "content": q, "images": [b64_image(strip(frames, idx))]}])
        got = pick_letter(ans, opts)
        wrong += got != "no change"
        print(f"        clean window f{a}-{b} -> {got}")
    rate = wrong / len(clean)
    check("no invented transitions on clean windows", rate <= 0.10, f"{rate:.0%} false positives", "<= 10%")


def test_timing(frames):
    """Peak/cut localisation on two labelled strips: the 'exact times' claim."""
    def ask_strip(idxs, question, key):
        ans, _ = chat([{"role": "user", "content": question + " Answer as JSON {\"%s\": number}." % key,
                        "images": [b64_image(strip(frames, idxs))]}],
                      schema={"type": "object", "properties": {key: {"type": "integer"}}, "required": [key]})
        try:
            return idxs[int(json.loads(ans)[key]) - 1]
        except (ValueError, KeyError, IndexError, TypeError):
            return None

    # the flash peaks on f180 and is #4 of f174..f184; the dissolve is centred on f60 and is #3 of f56..f66
    got_peak = ask_strip(list(range(174, 185, 2)),
                         "Six frames labelled #1..#6 with their frame numbers. Which numbered frame is the BRIGHTEST?", "n")
    got_mid = ask_strip(list(range(56, 67, 2)),
                        "Six frames labelled #1..#6. One is the middle of a gradual cross-fade between two shots. "
                        "Which numbered frame is the middle of the cross-fade?", "n")
    errs = [abs(g - t) if g is not None else 99 for g, t in ((got_peak, 180), (got_mid, 60))]
    check("frame-accurate timing from a labelled strip", max(errs) <= 1,
          f"peak f{got_peak} ({errs[0]} off), cross-fade f{got_mid} ({errs[1]} off)", "<= 1 frame")


def test_audio(wav, sr):
    """Event onset, false positives, tempo, duck — the 'beat manipulation' claim."""
    y = np.frombuffer(wave.open(str(wav)).readframes(10 ** 9), np.int16).astype(np.float32) / 32768
    # whoosh truth: peaks at 4.0 s, so 0.8 s into a 3.0-5.0 window
    win = y[int(3.0 * sr):int(5.0 * sr)]
    ans, _ = audio_chat("This clip is 2 seconds long. At what offset in seconds (0 = clip start) does the "
                        "whoosh sound peak? Answer JSON {\"whoosh_at_s\": number}.", wav_bytes(win, sr))
    try:
        off = float(json.loads(ans)["whoosh_at_s"])
        err = abs(off - 0.8)
    except (ValueError, KeyError, TypeError):
        off, err = None, 99
    check("whoosh onset in a 2 s window", err <= 2 / 30.0, f"{err * 1000:.0f} ms off (said {off}s)", "<= 67 ms")

    clean = y[int(1.0 * sr):int(3.0 * sr)]
    ans, _ = audio_chat("This clip is 2 seconds long. Does it contain a whoosh or a low impact? "
                        "Answer JSON {\"whoosh\": true/false, \"impact\": true/false}.", wav_bytes(clean, sr))
    try:
        j = json.loads(ans)
        fp = bool(j.get("whoosh")) or bool(j.get("impact"))
    except (ValueError, TypeError):
        fp = True
    check("no invented audio events on a clean window", not fp, f"claimed {str(ans)[:60]}", "no false positive")

    ans, _ = audio_chat("What is the tempo of this music in BPM? Answer with one integer only.",
                        wav_bytes(y, sr))
    nums = [int(s) for s in "".join(c if c.isdigit() else " " for c in ans).split()]
    bpm = nums[0] if nums else None
    ok = bpm is not None and abs(bpm - 120) <= 6
    check("tempo (120 BPM reference)", ok, f"said {bpm}", "120 +/- 6")


def test_speech(wav):
    """Audio out is TTS. Prove it by speaking a sentence and transcribing it back."""
    words = "The whoosh is at four seconds and the impact is at six seconds."
    data, ctype, dt = speech(words)
    ok_wav = data[:4] == b"RIFF" and len(data) > 2000
    if not ok_wav:
        check("speech endpoint returns WAV", False, f"{ctype} {len(data)} bytes", "RIFF wav")
        return
    back = transcribe(data).get("text", "")
    check("audio output is speech, not sound effects", words.split()[0].lower() in back.lower(),
          f"round-trip: {back[:60]!r}", "intelligible speech (so no SFX generation)")
    data2, _, _ = speech("A sharp whoosh sound effect, not speech.")
    back2 = transcribe(data2).get("text", "") if data2[:4] == b"RIFF" else ""
    check("asking for an SFX yields spoken words", "whoosh" in back2.lower(),
          f"said {back2[:60]!r}", "documented limit")


# ---------------------------------------------------------------- main
def main():
    global HOST, MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--quick", action="store_true", help="skip the 28-transition gallery test")
    ap.add_argument("--json", help="write the report here")
    a = ap.parse_args()
    HOST, MODEL = a.host.rstrip("/"), a.model

    try:
        raw, _, _ = _req(HOST + "/api/version", timeout=10)
        ver = json.loads(raw).get("version")
        raw, _, _ = _req(HOST + "/api/show", {"model": MODEL}, timeout=30)
        info = json.loads(raw)
    except (urllib.error.URLError, OSError, ValueError) as e:
        print(f"skipped: ollama not reachable at {HOST} ({e})")
        return 0

    det = info.get("details") or {}
    print(f"\nomni probe  model={MODEL}  ollama={ver}")
    print(f"  {det.get('parameter_size', '?')} params, {det.get('quantization_level', '?')}, "
          f"caps={','.join(info.get('capabilities') or [])}\n")

    tmp = Path(tempfile.mkdtemp(prefix="vedit_omni_"))
    silent, wav = tmp / "silent.mp4", tmp / "audio.wav"
    print("building fixtures ...")
    gt.make_video(silent)
    gt.make_audio(wav)
    frames = read_frames(silent)

    print("\nvideo")
    lat = []
    if not a.quick:
        lat = test_gallery() or []
    test_freeform(frames)
    test_specificity(frames)
    test_timing(frames)

    print("\naudio in")
    test_audio(wav, gt.SR)
    print("\naudio out")
    test_speech(wav)

    # cost
    _, dt = chat([{"role": "user", "content": "Reply with exactly: OK"}])
    lat = lat + [dt]
    check("latency per call", max(lat) <= 10, f"median {np.median(lat):.1f}s, max {max(lat):.1f}s", "<= 10 s")

    fails = [r for r in RESULTS if not r["pass"]]
    measure_keys = ("names rendered transitions", "names synthetic transitions", "frame-accurate peak",
                    "whoosh onset", "tempo", "no invented transitions", "no invented audio events")
    blockers = [r for r in fails if r["check"].startswith(measure_keys)]
    verdict = "NOT usable for measurement" if blockers else "usable for measurement (re-verify on real footage)"
    print(f"\n{'=' * 70}\nverdict: {verdict}")
    if blockers:
        for r in blockers:
            print(f"  - {r['check']}: {r['detail']} (needs {r['needs']})")
    print(f"{len(RESULTS) - len(fails)}/{len(RESULTS)} checks passed")

    if a.json:
        p = Path(a.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"model": MODEL, "ollama": ver, "verdict": verdict,
                                 "results": RESULTS}, indent=1), encoding="utf-8")
        print("report ->", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
