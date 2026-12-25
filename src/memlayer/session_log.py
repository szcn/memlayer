#!/usr/bin/env python3
"""Session log: one line per session open, title change and close.

This script does not look at the memory switch: a project install wires it when the profile
has ``session_log`` on, and then it logs every session of the project, whoever has memory on
(the plugin calls it only while memory is on). Hooks: SessionStart (startup|resume) → ``open``,
Stop → ``title`` (only when the session's title changed), SessionEnd → ``close``. Appends one JSON
line to the project's session log (not in git; a worktree shares the main checkout's, see
``places``):

    {time, event, sid, name, account, surface, cwd, branch, source|reason, title}

``title`` is the transcript's last ``custom-title`` (else ``agent-name``), read from its last
64 KB; the last logged title per session is remembered next to the log.

No model call, no network, no secrets, no prompt text; never prints, never fails (exit 0).
Kept to the standard library and a few imports so that it starts fast; does not import ``common``.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path


def _git_dir(start: Path) -> tuple[Path | None, Path | None]:
    """(git dir holding HEAD, main checkout) for the checkout containing ``start``."""
    for d in (start, *start.parents):
        g = d / ".git"
        if g.is_dir():
            return g, d
        if g.is_file():
            m = re.match(r"gitdir:\s*(.+)", g.read_text(encoding="utf-8").strip())
            if not m:
                return None, d
            gd = Path(m.group(1).strip())
            if not gd.is_absolute():
                gd = (d / gd).resolve()
            # <main>/.git/worktrees/<name> → <main>
            main = gd.parents[2] if gd.parent.name == "worktrees" else d
            return gd, main
    return None, None


def _branch(gd: Path | None) -> str:
    if gd is None:
        return ""
    try:
        head = (gd / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    return head.removeprefix("ref: refs/heads/") if head.startswith("ref:") else head[:12]


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "", s)[:64]


def places(main: Path) -> tuple[Path, Path, Path]:
    """(the log file, the folder of last logged titles, the folder of name mappings): under the
    project's data root (``MEMLAYER_DATA_DIR``, else ``.memlayer/`` of the main checkout)."""
    named = os.environ.get("MEMLAYER_DATA_DIR", "").strip()
    root = Path(named) if named else main / ".memlayer"
    return (
        root / "logs" / "sessions.jsonl",
        root / "runtime" / "session-log",
        root / "sessions" / "names",
    )


def _name(names: Path, sid: str) -> str:
    if sid and _safe(sid) == sid:
        try:
            v = (names / sid).read_text(encoding="utf-8").strip()
            if v:
                return _safe(v) or "unnamed"
        except OSError:
            pass
    env = os.environ.get("MEMLAYER_SESSION", "")
    return _safe(env.strip()) or "unnamed"


def _surface() -> str:
    ep = os.environ.get("CLAUDE_CODE_ENTRYPOINT", "").strip()
    if not ep:
        return "unknown"
    return f"{ep}-bg" if os.environ.get("CLAUDE_JOB_DIR") else ep


TAIL_BYTES = 64 * 1024
TITLE_MAX = 120
_TITLE_KEYS = {"custom-title": "customTitle", "agent-name": "agentName"}


def _clip(s: str) -> str:
    return " ".join(s.split())[:TITLE_MAX]


def _tail_titles(transcript: str) -> dict[str, str]:
    """Last ``custom-title`` / ``agent-name`` in the transcript's tail (no full read)."""
    found: dict[str, str] = {}
    if not transcript:
        return found
    with open(transcript, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        fh.seek(max(0, size - TAIL_BYTES))
        data = fh.read()
    lines = data.split(b"\n")
    if size > TAIL_BYTES:
        lines = lines[1:]  # first line is cut
    for raw in lines:
        if b'"custom-title"' not in raw and b'"agent-name"' not in raw:
            continue
        try:
            o = json.loads(raw)
        except ValueError:
            continue
        kind = o.get("type") if isinstance(o, dict) else None
        if kind in _TITLE_KEYS and isinstance(o.get(_TITLE_KEYS[kind]), str):
            v = _clip(o[_TITLE_KEYS[kind]])
            if v:
                found[kind] = v
    return found


def _title(titles: Path, sid: str, transcript: str) -> tuple[str, bool]:
    """(current title, changed since last logged). custom-title beats agent-name; the last
    logged title is remembered per session so a title scrolled out of the tail is not lost."""
    state_file = titles / f"{sid}.json"
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    old_kind, old = state.get("kind", ""), state.get("title", "")
    try:
        found = _tail_titles(transcript)
    except OSError:
        found = {}
    if "custom-title" in found:
        kind, title = "custom-title", found["custom-title"]
    elif "agent-name" in found and old_kind != "custom-title":
        kind, title = "agent-name", found["agent-name"]
    else:
        kind, title = old_kind, old
    changed = bool(title) and title != old
    if changed:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(json.dumps({"kind": kind, "title": title}, ensure_ascii=False))
    return title, changed


def record(event: str, inp: dict) -> dict | None:
    sid = str(inp.get("session_id") or "")
    cwd = str(inp.get("cwd") or os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd())
    project = Path(os.environ.get("CLAUDE_PROJECT_DIR") or cwd)
    _, main = _git_dir(project)
    if main is None:
        return None
    out, titles, names = places(main)
    title = ""
    if event in ("title", "close") and sid and _safe(sid) == sid:
        title, changed = _title(titles, sid, str(inp.get("transcript_path") or ""))
        if event == "title" and not changed:
            return None
    gd_cwd, _ = _git_dir(Path(cwd))
    rec = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "event": event,
        "sid": sid,
        "name": _name(names, sid),
        "account": os.environ.get("CLAUDE_CONFIG_DIR") or str(Path.home() / ".claude"),
        "surface": _surface(),
        "cwd": cwd,
        "branch": _branch(gd_cwd),
    }
    if event == "open" and inp.get("source"):
        rec["source"] = str(inp["source"])[:32]
    if event == "close" and inp.get("reason"):
        rec["reason"] = str(inp["reason"])[:64]
    if title:
        rec["title"] = title
    out.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(out, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line)  # one short O_APPEND write: lines from parallel sessions do not mix
    finally:
        os.close(fd)
    return rec


def main(argv: list[str]) -> int:
    try:
        event = argv[0] if argv else ""
        if event in ("open", "title", "close"):
            inp = json.loads(sys.stdin.read() or "{}")
            if isinstance(inp, dict):
                record(event, inp)
    except Exception:  # noqa: BLE001, S110 — the log must never disturb a session
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
