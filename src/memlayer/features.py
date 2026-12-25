"""The project features a person sees and steers: settings, the session board, progress notes,
the list of sessions, and the note shown at first use.

Everything here reads and writes only this project's own data root and profile file; nothing is
deleted by turning a feature off, and no model is called. The commands (``memory.py settings |
board | progress | sessions | profile | notice``) print a short text, or JSON with ``--json``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from . import common, profile, retrieval

COMMANDS = ("settings", "board", "progress", "sessions")
# what each feature does, in the words of the settings list
FEATURE_TEXT = {
    "board": "session board: who works on what in this project",
    "session_names": "session names: a session's name keeps its records together",
    "progress_notes": "progress notes: where the work stands, for the next session",
    "session_log": "session log: one line when a session opens and when it closes",
    "observation": "observations: short notes of the conversation (model calls)",
    "reflection": "reflection: periodic rewrite of the observations (model calls)",
    "context_recovery": "context recovery: memory handed back at start and after compaction",
    "shared_memory": "shared memory: recall of this project's other sessions' records",
    "change_notification": "change notification: a changed decision reaches the sessions concerned",
    "output_compression": "output compression: long tool outputs shortened, full text kept",
}
ALWAYS_ON = {
    "secret_masking": "secret masking: passwords, tokens and keys never reach a record",
    "project_isolation": "project isolation: only this project's own data root is read and written",
}
_WORDS = {"on": True, "off": False, "true": True, "false": False}
BOARD_SHOWN = 12  # messages a board view shows
_MESSAGE = re.compile(r"(?m)^## (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}Z?) · (.+?) → (.+?)\s*$")
_TASK = re.compile(r"<current-task>(.*?)</current-task>", re.S)


class Refused(Exception):
    """A request this layer does not carry out; the message says why."""


# ---------------------------------------------------------------- settings
def feature_rows() -> list[dict]:
    """One row per feature: its value, where the value comes from, what the file itself says."""
    said = profile.chosen()
    rows = [
        {
            "name": name,
            "on": profile.feature(name),
            "source": profile.feature_source(name),
            "profile": said.get(name),
            "can_turn_off": True,
            "text": FEATURE_TEXT[name],
        }
        for name in profile.FEATURES
    ]
    rows += [
        {
            "name": n,
            "on": True,
            "source": "fixed",
            "profile": None,
            "can_turn_off": False,
            "text": t,
        }
        for n, t in ALWAYS_ON.items()
    ]
    return rows


def _raw_profile(path: Path) -> dict:
    """The profile file as it is (``{}`` when there is none); a file that cannot be used is not
    written over."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise Refused(f"{path} cannot be read ({type(e).__name__}); nothing was changed.") from e
    if not isinstance(data, dict):
        raise Refused(f"{path} is not a JSON object; nothing was changed.")
    return data


def set_feature(name: str, value: bool | None) -> dict:
    """Write one feature into the project's profile file: ``True`` / ``False`` as said, ``None``
    takes the key out (the default again). Every other key of the file stays; records stay too.
    Returns the feature's row afterwards."""
    if name in ALWAYS_ON:
        raise Refused(f"{name} cannot be turned off: {ALWAYS_ON[name].split(': ', 1)[1]}.")
    if name not in profile.FEATURES:
        raise Refused(f"unknown feature {name!r}; the features are: {', '.join(profile.FEATURES)}.")
    path = profile.config_path()
    data = _raw_profile(path)
    before = dict(data)
    if value is None:
        data.pop(name, None)
    else:
        data[name] = bool(value)
    _write_profile(path, data, before)
    return next(r for r in feature_rows() if r["name"] == name)


def _write_profile(path: Path, data: dict, before: dict) -> None:
    data.setdefault("version", profile.PROFILE_VERSION)
    if data != before:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)


def set_retrieval_profile(name: str | None) -> dict:
    """Write the preferred retrieval profile into the project's profile file (``None``: the key
    goes, the default again). Only the preference changes: no index, vector or record is
    touched, and a failing model never rewrites it. Returns the status afterwards."""
    if name is not None and name not in retrieval.PROFILES:
        raise Refused(
            f"unknown profile {name!r}; the profiles are: {', '.join(retrieval.PROFILES)}."
        )
    path = profile.config_path()
    data = _raw_profile(path)
    before = dict(data)
    if name is None:
        data.pop("retrieval_profile", None)
    else:
        data["retrieval_profile"] = name
    _write_profile(path, data, before)
    return retrieval.status()


def _profile_text(st: dict) -> str:
    """Preferred, active and the reason apart; a missing model is never shown as ready."""
    rows = [
        ("Preferred profile", f"{st['preferred']} [{st['preferred_source']}]"),
        ("Active profile", st["active"]),
        ("Fallback reason", st["fallback_reason"] or "none"),
    ]
    emb = st["embedding"]
    if emb["used"]:
        state = "ready" if emb["ok"] else f"not usable: {emb['reason']}"
        rows.append(("Embedding", f"{emb['model']} — {state}"))
    else:
        rows.append(("Embedding", "not used (Lite: word and part search only)"))
    rows.append(("Automatic recall", "on" if st["automatic_recall"] else "off in this profile"))
    rr = st["reranker"]
    if st["preferred"] == retrieval.ADVANCED:
        rows.append(("Reranker", f"{rr['model']} — {rr['state']}"))
        rows.append(("Reranker runtime", rr["runtime"]))
        rows.append(("Rerank mode", st["rerank_mode"]))
    else:
        rows.append(("Reranker", "not used by this profile"))
    width = max(len(k) for k, _ in rows)
    lines = [f"{k.ljust(width)}  {v}" for k, v in rows]
    lines.append("")
    lines.append("Change it: " + common.cli("profile lite|standard|advanced|default"))
    if st["preferred_source"] == "environment":
        lines.append("MEMLAYER_RETRIEVAL_PROFILE is set: it speaks before the profile file.")
    return "\n".join(lines)


def settings_report() -> dict:
    cfg = profile.config()
    return {
        "enabled": common.enabled(),
        "profile_file": str(profile.config_path()),
        "profile_version": cfg.get("version"),
        "data_root": str(common.data_dir()),
        "features": feature_rows(),
        "extra_sources": [str(p) for p in common.extra_sources()],
        "decisions_dir": str(common.decision_dir() or ""),
        "team_file": str(common.team_file() or ""),
    }


def _settings_text(rep: dict) -> str:
    out = [
        f"Memory layer: {'on' if rep['enabled'] else 'off'} (main switch)",
        f"Data: {rep['data_root']}",
        f"Profile: {rep['profile_file']}",
        "",
        f"Features (turn one off: {common.cli('settings <name> off')}):",
    ]
    for r in rep["features"]:
        state = "on " if r["on"] else "off"
        note = "always on" if not r["can_turn_off"] else r["source"]
        out.append(f"  {state}  {r['name']:<20} {r['text']} [{note}]")
    if not rep["enabled"]:
        out.append(
            f"\nThe main switch is off: no feature runs until it is on ({common.cli('on')})."
        )
    out.append(
        "\nExternal knowledge sources: "
        + (", ".join(rep["extra_sources"]) or "none (only what you add is indexed)")
    )
    out.append(
        "A feature named in the environment (MEMLAYER_FEATURE_<NAME>=on|off) speaks before the "
        "profile file; the main switch speaks before both. Turning a feature off deletes nothing."
    )
    return "\n".join(out)


# ---------------------------------------------------------------- sessions
def _newest(paths: list[Path]) -> float:
    t = 0.0
    for p in paths:
        try:
            t = max(t, p.stat().st_mtime)
        except OSError:
            continue
    return t


def _stamp(t: float) -> str:
    import datetime as dt

    if not t:
        return ""
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")  # noqa: UP017


def _session_names() -> list[str]:
    names = {s for s, _, _ in common.session_records()}
    base = common.data_file("session", "x").parent  # where the sessions' folders are
    try:
        for d in base.iterdir():
            if d.is_dir() and (d / common.data_file("state", "x").name).is_file():
                names.add(d.name)
    except OSError:
        pass
    notes = common.progress_dir()
    if notes is not None and notes.is_dir():
        names |= {f.stem for f in notes.glob("*.md")}  # a session known only by its note
    return sorted(names)


def _task_of(name: str) -> str:
    try:
        text = common.data_file("observations", name).read_text(encoding="utf-8")[-20_000:]
    except OSError:
        return ""
    found = _TASK.findall(text)
    return " ".join(found[-1].split())[:200] if found else ""


def _ids_by_name() -> dict[str, list[str]]:
    d = common.identity_dir()
    out: dict[str, list[str]] = {}
    if d is None or not d.is_dir():
        return out
    try:
        for f in sorted(d.iterdir()):
            if f.is_file():
                name = f.read_text(encoding="utf-8", errors="replace").strip()
                if name:
                    out.setdefault(name, []).append(f.name)
    except OSError:
        pass
    return out


def sessions() -> list[dict]:
    """This project's sessions that left something in the data root, newest activity first."""
    ids = _ids_by_name()
    rows = []
    for name in _session_names():
        st = common.read_state(name) if common.data_file("state", name).is_file() else {}
        files = [common.data_file(k, name) for k in ("state", "observations", "reflections")]
        note = common.progress_note(name)
        rows.append(
            {
                "name": name,
                "named": not name.startswith("s-"),
                "session_ids": ids.get(name, []),
                "last_activity": _stamp(_newest(files)),
                "observations": int(st.get("observations", 0) or 0),
                "reflections": int(st.get("reflections", 0) or 0),
                "task": _task_of(name),
                "progress_note": str(note) if note is not None and note.is_file() else "",
            }
        )
    return sorted(rows, key=lambda r: r["last_activity"], reverse=True)


def _sessions_text(rows: list[dict]) -> str:
    if not rows:
        return "No session has left a record in this project yet."
    out = [f"{len(rows)} session(s) in this project (name: {common.cli('session <name>')}):"]
    for r in rows:
        ids = f" · {len(r['session_ids'])} id(s)" if r["session_ids"] else ""
        out.append(
            f"- {r['name']} · last {r['last_activity'] or '—'} · {r['observations']} observation(s)"
            f"{ids}" + (f"\n    task: {r['task']}" if r["task"] else "")
        )
    return "\n".join(out)


# ---------------------------------------------------------------- the board
def _need(feature: str) -> None:
    if not profile.feature(feature):
        raise Refused(
            f"{feature} is off here ({profile.feature_source(feature)}); "
            f"turn it on with: {common.cli(f'settings {feature} on')}"
        )


def board_messages(limit: int = BOARD_SHOWN) -> list[dict]:
    p = common.board_path()
    if p is None or not p.is_file():
        return []
    try:
        text = p.read_text(encoding="utf-8", errors="replace")[-200_000:]
    except OSError:
        return []
    marks = list(_MESSAGE.finditer(text))
    out = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        out.append(
            {"time": m[1], "from": m[2], "to": m[3], "text": text[m.end() : end].strip()[:1200]}
        )
    return out[-limit:]


def board(limit: int = BOARD_SHOWN) -> dict:
    """What the board shows: the sessions with their current task, and the newest messages."""
    _need("board")
    path = common.board_path()
    return {
        "file": str(path),
        "sessions": [
            {k: r[k] for k in ("name", "last_activity", "task")} for r in sessions() if r["named"]
        ],
        "unnamed_sessions": sum(1 for r in sessions() if not r["named"]),
        "messages": board_messages(limit),
    }


def board_post(text: str, sender: str, to: str = "") -> dict:
    """Append one message to the board (masked; one short locked append)."""
    _need("board")
    body = common.mask(text.strip())
    if not body:
        raise Refused("an empty message is not posted.")
    if len(body) > 4000:
        raise Refused("a board message is at most 4 000 characters; put the rest in a file.")
    path = common.board_path()
    assert path is not None  # the feature is on
    to = to.strip() or common.orchestrator()
    msg = {"time": common.stamp(), "from": sender, "to": to, "text": body}
    if common.data_dir() in path.parents:
        common.private_data_dir()
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = common._flock(path.with_name(path.name + ".lock"))
    with lock, path.open("a", encoding="utf-8") as fh:
        fh.write(f"\n## {msg['time']} · {sender} → {to}\n{body}\n")
    return msg


def _board_text(b: dict) -> str:
    out = [f"Board: {b['file']}"]
    if b["sessions"]:
        out.append("Sessions:")
        for s in b["sessions"]:
            out.append(
                f"- {s['name']} · last {s['last_activity'] or '—'}"
                + (f" · {s['task']}" if s["task"] else "")
            )
    else:
        out.append(f"No named session yet (name this one: {common.cli('session <name>')}).")
    if b["unnamed_sessions"]:
        out.append(f"({b['unnamed_sessions']} unnamed session(s): {common.cli('sessions')})")
    out.append("Messages:" if b["messages"] else "No message on the board.")
    for m in b["messages"]:
        first = m["text"].splitlines()[0] if m["text"] else ""
        out.append(f"- {m['time']} {m['from']} → {m['to']}: {first[:200]}")
    return "\n".join(out)


# ---------------------------------------------------------------- progress notes
def progress(name: str) -> dict:
    _need("progress_notes")
    p = common.progress_note(name)
    assert p is not None
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        text = ""
    return {"session": name, "file": str(p), "exists": p.is_file(), "text": text}


def progress_add(name: str, text: str) -> dict:
    """Add one stamped line to the session's progress note (created on the first line)."""
    _need("progress_notes")
    line = " ".join(common.mask(text).split())
    if not line:
        raise Refused("an empty line is not added.")
    p = common.progress_note(name)
    assert p is not None
    if common.data_dir() in p.parents:
        common.private_data_dir()
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.is_file()
    with p.open("a", encoding="utf-8") as fh:
        if new:
            fh.write(f"# Progress — {name}\n\n")
        fh.write(f"- ({common.stamp()}) {line}\n")
    return progress(name)


def progress_list() -> list[dict]:
    _need("progress_notes")
    d = common.progress_dir()
    out = []
    if d is not None and d.is_dir():
        for f in sorted(d.glob("*.md")):
            out.append({"file": str(f), "session": f.stem, "updated": _stamp(_newest([f]))})
    return out


# ---------------------------------------------------------------- the first-use note
NOTICE_MARK = "notice-shown"


def notice() -> str:
    """What a person is told once, before anything is recorded for them: what is written where,
    which account pays for the model calls, how to turn it off and how to delete it."""
    root = common.data_dir()
    on = [f for f in profile.FEATURES if profile.feature(f)]
    calls = [f for f in ("observation", "reflection") if f in on]
    account = (
        os.environ.get("CLAUDE_CONFIG_DIR", "").strip() or "the Claude Code login of this user"
    )
    lines = [
        "[Memory layer · first use in this project]",
        f"Records are kept on this computer, under {root} (not in git): observations and "
        "reflections of the sessions, their state, the search index"
        + (", the session board" if "board" in on else "")
        + (", progress notes" if "progress_notes" in on else "")
        + (
            ", a session log (open / close lines; no conversation text)"
            if "session_log" in on
            else ""
        )
        + ". Secrets are masked before anything is written.",
    ]
    if calls:
        lines.append(
            "Local storage does not mean everything runs offline: "
            + " and ".join(calls)
            + f" call a Claude model through Claude Code with {account}; those calls count "
            "against that account's usage. Without access they are skipped and said so "
            f"({common.cli('doctor')}); search, recall and the other features keep working."
        )
    else:
        lines.append("Observation and reflection are off: this layer makes no model call.")
    lines.append(
        "Meaning search uses a local embedding model when one is running; without it search "
        "falls back to words only."
    )
    lines.append(
        f"Turn one feature off: {common.cli('settings <name> off')} · "
        f"everything: {common.cli('off')} "
        f"(nothing is deleted) · delete the records: remove {root} yourself."
    )
    return "\n".join(lines)


def notice_once() -> str:
    """``notice()`` the first time in this data root, "" afterwards (and when nothing can be
    written: the note is then shown again rather than lost)."""
    try:
        mark = common.private_data_dir() / NOTICE_MARK
        if mark.exists():
            return ""
        text = notice()
        mark.write_text(common.stamp() + "\n", encoding="utf-8")
        return text
    except OSError:
        return notice()


# ---------------------------------------------------------------- CLI
def _session_arg(x: argparse.Namespace) -> str:
    given = getattr(x, "session", None)
    if given:
        name = common.valid_name(given) or (given if given.startswith("s-") else "")
        if not name:
            raise Refused(f"{given!r} cannot name a session.")
        return name
    return common.session_name({"session_id": os.environ.get("CLAUDE_CODE_SESSION_ID", "")})


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="memory.py", description="Project features of the memory layer."
    )
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("settings", help="show the features, or turn one on / off")
    s.add_argument("feature", nargs="?")
    s.add_argument("value", nargs="?", choices=(*_WORDS, "default"))
    b = sp.add_parser("board", help="show the session board, or post a message")
    b.add_argument("action", nargs="?", choices=("show", "post"), default="show")
    b.add_argument("text", nargs="?")
    b.add_argument("--to", default="")
    b.add_argument("--session", help="post as this session (default: the current one)")
    b.add_argument("-n", type=int, default=BOARD_SHOWN)
    p = sp.add_parser("progress", help="show a session's progress note, add a line, or list notes")
    p.add_argument("action", nargs="?", choices=("show", "add", "list"), default="show")
    p.add_argument("text", nargs="?")
    p.add_argument("--session", help="the session (default: the current one)")
    sp.add_parser("sessions", help="list this project's sessions")
    sp.add_parser("notice", help="what is recorded where, whose account pays, how to stop")
    r = sp.add_parser("profile", help="show the retrieval profile, or choose one")
    r.add_argument("name", nargs="?", choices=(*retrieval.PROFILES, "default"))
    return ap


def _run(x: argparse.Namespace) -> tuple[object, str]:
    """(the data, its text) of one command."""
    if x.cmd == "settings":
        if x.feature and x.value:
            row = set_feature(x.feature, None if x.value == "default" else _WORDS[x.value])
            where = "" if row["source"] == "profile" else f" ({row['source']} speaks here)"
            return row, f"{row['name']}: {'on' if row['on'] else 'off'}{where}"
        if x.feature:
            rows = [r for r in feature_rows() if r["name"] == x.feature]
            if not rows:
                raise Refused(f"unknown feature {x.feature!r}.")
            r = rows[0]
            return r, f"{r['name']}: {'on' if r['on'] else 'off'} [{r['source']}] — {r['text']}"
        rep = settings_report()
        return rep, _settings_text(rep)
    if x.cmd == "board":
        if x.action == "post":
            msg = board_post(x.text or "", _session_arg(x), x.to)
            return msg, f"posted: {msg['from']} → {msg['to']} ({msg['time']})"
        b = board(x.n)
        return b, _board_text(b)
    if x.cmd == "progress":
        if x.action == "list":
            rows = progress_list()
            text = "\n".join(f"- {r['session']} · {r['updated']} · {r['file']}" for r in rows)
            return rows, text or "No progress note yet."
        name = _session_arg(x)
        note = progress_add(name, x.text or "") if x.action == "add" else progress(name)
        body = note["text"].rstrip() or f'(no note yet: {common.cli("progress add")} "<line>")'
        return note, f"{note['file']}\n{body}"
    if x.cmd == "notice":
        text = notice()
        return {"notice": text}, text
    if x.cmd == "profile":
        if x.name:
            st = set_retrieval_profile(None if x.name == "default" else x.name)
        else:
            st = retrieval.status()
        return st, _profile_text(st)
    rows = sessions()
    return rows, _sessions_text(rows)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--json" in args:  # accepted before or after the command
        args = ["--json", *[a for a in args if a != "--json"]]
    x = _parser().parse_args(args)
    if profile.config_error():
        print(f"The profile file cannot be used: {profile.config_error()}", file=sys.stderr)
        return 2
    try:
        data, text = _run(x)
    except Refused as e:
        if x.json:
            print(json.dumps({"error": str(e)}, ensure_ascii=False))
        else:
            print(str(e), file=sys.stderr)
        return 1
    print(json.dumps(data, ensure_ascii=False, indent=1) if x.json else text)
    return 0
