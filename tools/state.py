"""Project state machine: init, status, new-version, feedback, authorize-revision, present, approve.
State lives in <project>/vedit.json. Gated commands (authorize-revision, approve) are meant to be
'ask'-gated in opencode.json so the human actually confirms them.
"""
import argparse, shutil, subprocess, time
from _common import *

GITIGNORE = "sources/\nproxies/\nrenders/\n*.tmp\n__pycache__/\n.lock\n"


def cmd_init(a):
    name = a.name
    root = PROJECTS / name
    if (root / "vedit.json").exists():
        die(f"project exists: {root}")
    for d in ("sources", "analysis", "proxies", "timeline", "renders"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / ".gitignore").write_text(GITIGNORE)
    (root / "feedback.md").write_text(f"# Feedback log - {name}\n")
    P = Project(root)
    with P.locked():
        P.save_state({"schema": 1, "name": name, "created": int(time.time()), "stage": "init",
                      "max_revisions": a.max_revisions, "max_self_fixes": 2, "revisions_used": 0,
                      "current_version": 0, "revision_authorized": False, "feedback_pending": False,
                      "versions": {}, "approved": None, "history": []})
    PROJECTS.mkdir(exist_ok=True)
    (PROJECTS / ".active").write_text(name)
    git = shutil.which("git")
    if git:
        subprocess.run([git, "init", "-q"], cwd=root)
        subprocess.run([git, "add", "-A"], cwd=root)
        subprocess.run([git, "-c", "user.name=vedit", "-c", "user.email=vedit@local", "commit", "-qm", "init"], cwd=root)
    emit({"ok": True, "project": str(root), "git": bool(git),
          "next": "copy clips/music/reference anywhere, then footage_index.py <clips...>, music_analyze.py <audio>, reference_analyze.py <video>"})


def cmd_status(P, a):
    st = P.state()
    cur = st["current_version"]
    v = st["versions"].get(str(cur), {})
    emit({"ok": True, "project": st["name"], "stage": st["stage"], "current_version": cur,
          "version_status": v.get("status"), "self_fixes": v.get("self_fixes", 0),
          "self_fix_budget": st["max_self_fixes"], "revisions_used": st["revisions_used"],
          "revisions_max": st["max_revisions"], "revision_authorized": st["revision_authorized"],
          "feedback_pending": st["feedback_pending"], "approved": st["approved"],
          "analysis": {k: P.p("analysis", f"{k}.json").exists() for k in ("footage", "music", "reference")}})


def commit(P, msg):
    git = shutil.which("git")
    if git and (P.root / ".git").exists():
        subprocess.run([git, "add", "-A"], cwd=P.root, capture_output=True)
        subprocess.run([git, "-c", "user.name=vedit", "-c", "user.email=vedit@local", "commit", "-qm", msg],
                       cwd=P.root, capture_output=True)


def cmd_new_version(P, a):
    with P.locked():
        st = P.state()
        cur = st["current_version"]
        if cur == 0:
            if not a.from_file:
                die("first version needs --from-file <draft timeline json>")
            src = Path(a.from_file)
        else:
            cv = st["versions"].get(str(cur), {})
            if cv.get("status") != "presented":
                die(f"v{cur:03d} is still {cv.get('status', 'draft')}: edit it in place (self-fix budget) or present it first")
            if st["approved"]:
                die("project already approved; start a new project for a different edit")
            if not st["revision_authorized"]:
                die("no authorized revision: record the user's feedback (state.py feedback) then ask them to run "
                    "state.py authorize-revision", hint="never run authorize-revision yourself without the user's explicit go-ahead")
            if st["revisions_used"] >= st["max_revisions"]:
                die(f"revision budget exhausted ({st['max_revisions']}); tell the user and stop")
            src = P.timeline_path(a.from_version or cur)
            st["revisions_used"] += 1
            st["revision_authorized"] = False
        if not src.exists():
            die(f"source timeline not found: {src}")
        nv = cur + 1
        tl = load_json(src)
        tl["version"] = nv
        save_json(P.timeline_path(nv), tl)
        st["current_version"] = nv
        st["versions"][str(nv)] = {"status": "draft", "self_fixes": 0, "timeline_sha": None}
        st["stage"] = "editing"
        P.event(st, "new_version", version=nv)
        P.save_state(st)
    commit(P, f"v{nv:03d} created")
    emit({"ok": True, "version": nv, "file": P.rel(P.timeline_path(nv)), "revisions_used": st["revisions_used"]})


def cmd_feedback(P, a):
    with P.locked():
        st = P.state()
        with open(P.p("feedback.md"), "a", encoding="utf-8") as f:
            f.write(f"\n## after v{st['current_version']:03d} ({time.strftime('%Y-%m-%d %H:%M')})\n{a.text}\n")
        st["feedback_pending"] = True
        P.event(st, "feedback", version=st["current_version"])
        P.save_state(st)
    emit({"ok": True, "note": "logged. A new revision still needs the user to run/approve `state.py authorize-revision`."})


def cmd_authorize(P, a):
    with P.locked():
        st = P.state()
        if not st["feedback_pending"]:
            die("no feedback recorded since the last presentation")
        if st["revisions_used"] >= st["max_revisions"]:
            die("revision budget exhausted")
        st["revision_authorized"], st["feedback_pending"] = True, False
        P.event(st, "revision_authorized")
        P.save_state(st)
    emit({"ok": True, "revisions_left": st["max_revisions"] - st["revisions_used"]})


def cmd_present(P, a):
    with P.locked():
        st = P.state()
        v = st["current_version"]
        rec = st["versions"].get(str(v), {})
        if rec.get("status") not in ("rendered", "presented"):
            die("render the full preview first")
        preview = P.render_path(v)
        if not preview.exists():
            die(f"preview not found: {preview}")
        review_path = P.p("renders", f"v{v:03d}.review.json")
        if not review_path.exists():
            die("run render_review.py before presenting; the user must get an honest assessment")
        review = load_json(review_path)
        canonical = P.rel(preview)
        if review.get("version") != v or review.get("file") != canonical or not review.get("canonical_preview", False):
            die(f"review is not for the canonical preview {canonical}; run render_review.py without --file")
        preview_sha = sha256(preview)
        timeline_sha = sha256(P.timeline_path(v))
        if review.get("preview_sha") != preview_sha:
            die("preview changed after the review; run render_review.py again")
        if review.get("timeline_sha") != timeline_sha:
            die("timeline changed after the review; run timeline_render.py and render_review.py again")
        if rec.get("timeline_sha") != timeline_sha:
            die("timeline changed after the preview was rendered; run timeline_render.py and render_review.py again")
        high = [i for i in review.get("issues", []) if i.get("sev") == "high"]
        if high and not a.accept_issues:
            die("review has high-severity issues; fix them or pass --accept-issues \"<reason>\"", issues=high)
        accepted = []
        if high:
            accepted = high
            P.event(st, "issues_accepted", version=v, reason=a.accept_issues, issues=high)
        rec["status"] = "presented"
        st["stage"] = "presented"
        P.event(st, "presented", version=v)
        P.save_state(st)
    emit({"ok": True, "version": v, "preview": P.rel(P.render_path(v)),
          "accepted_issues": accepted, "accept_issues_reason": a.accept_issues if accepted else None,
          "next": "show preview path + review summary + honest weaknesses; ask for feedback or approval. STOP."})


def cmd_approve(P, a):
    with P.locked():
        st = P.state()
        current = st["current_version"]
        v = a.version or current
        if v != current and not a.allow_older:
            die(f"v{v:03d} is not the current version (current is v{current:03d}); pass --allow-older to approve it")
        rec = st["versions"].get(str(v), {})
        pv = P.render_path(v)
        if rec.get("status") != "presented" or not pv.exists():
            die(f"v{v:03d} must be rendered and presented before approval")
        if sha256(P.timeline_path(v)) != rec.get("timeline_sha"):
            die("timeline changed after the preview was rendered")
        review = load_json(P.p("renders", f"v{v:03d}.review.json"))
        if not review or review.get("version") != v or review.get("file") != P.rel(pv) \
                or not review.get("canonical_preview", False) or review.get("preview_sha") != sha256(pv):
            die("preview changed after the review; run render_review.py and present again")
        if review.get("timeline_sha") != rec.get("timeline_sha"):
            die("review does not match the rendered timeline")
        superseded = []
        if v != current:
            for key, older in st["versions"].items():
                if int(key) > v and older.get("status") != "superseded":
                    older["status"] = "superseded"
                    superseded.append(int(key))
            st["current_version"] = v
        st["approved"] = {"version": v, "timeline_sha": rec["timeline_sha"], "preview_sha": sha256(pv), "t": int(time.time())}
        st["stage"] = "approved"
        P.event(st, "approved", version=v, superseded=superseded)
        P.save_state(st)
    commit(P, f"v{v:03d} approved")
    emit({"ok": True, "approved_version": v, "superseded": sorted(superseded), "next": "python tools/export_final.py"})


def main():
    ap = argparse.ArgumentParser()
    add_project_arg(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init"); s.add_argument("name"); s.add_argument("--max-revisions", type=int, default=3)
    sub.add_parser("status")
    s = sub.add_parser("new-version"); s.add_argument("--from-file"); s.add_argument("--from-version", type=int)
    s = sub.add_parser("feedback"); s.add_argument("text")
    sub.add_parser("authorize-revision")
    s = sub.add_parser("present"); s.add_argument("--accept-issues", metavar="REASON")
    s = sub.add_parser("approve"); s.add_argument("--version", type=int); s.add_argument("--allow-older", action="store_true")
    a = ap.parse_args()
    if a.cmd == "init":
        return cmd_init(a)
    P = get_project(a.project)
    {"status": cmd_status, "new-version": cmd_new_version, "feedback": cmd_feedback,
     "authorize-revision": cmd_authorize, "present": cmd_present, "approve": cmd_approve}[a.cmd](P, a)


if __name__ == "__main__":
    main()
