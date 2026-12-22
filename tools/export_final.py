"""Gated final export. Requires: state.py approve (user-confirmed) for the exact current timeline + preview.
usage: export_final.py [--encoder libx264|nvenc]
"""
import argparse
from _common import *
from timeline_render import render


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["libx264", "nvenc"], default="libx264")
    add_project_arg(ap)
    a = ap.parse_args()
    P = get_project(a.project)
    st = P.state()
    ap_ = st.get("approved")
    if not ap_:
        die("not approved: the user must approve a presented preview (state.py approve)")
    v = ap_["version"]
    if sha256(P.timeline_path(v)) != ap_["timeline_sha"]:
        die("timeline changed since approval")
    if not P.render_path(v).exists() or sha256(P.render_path(v)) != ap_["preview_sha"]:
        die("approved preview file missing or changed")
    r = render(P, v, scale=1.0, final=True, encoder=a.encoder, use_proxy=False)
    final = P.p("renders", "final")
    final.mkdir(exist_ok=True)
    dst = final / f"{st['name']}_v{v:03d}.mp4"
    Path(r["out"]).replace(dst)
    with P.locked():
        st = P.state()
        st["stage"] = "exported"
        P.event(st, "exported", version=v, file=P.rel(dst))
        P.save_state(st)
    emit({"ok": True, "final": P.rel(dst), "seconds": r["seconds"], "size": r["size"], "warnings": r["warnings"]})


if __name__ == "__main__":
    main()
