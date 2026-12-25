"""Shared plumbing of the memory layer: paths, the on/off switch, session names, secrets, state.

Standard library only: the hooks start on every message and must not install anything.

Switch: in a project install the layer is OFF unless the profile's switch variable
(``MEMLAYER_ENABLED``) is ``1`` in the environment of the Claude Code session (``memory.py on``
writes it to the personal ``.claude/settings.local.json``; Claude Code passes settings ``env`` to
hook processes) or the switch file exists; the opt-out mark of ``memory.py off`` beats both
(``enabled``). The background observer runs ``claude -p`` with ``MEMLAYER_OBSERVER_PROCESS=1``;
every hook sees that and does nothing, so the observer never observes itself.

Setting names: ``MEMLAYER_*`` (``profile.setting``). The project's own parts (board,
session-name mapping, progress notes, decision folder) follow the profile
``.claude/memlayer.json``; the path function of a part that is off returns None.

Paths: code lives in ``tools/memlayer/``; data in ``.memlayer/`` of the MAIN checkout (a session
working in a worktree under ``.claude/worktrees/`` still shares one memory), override with
``MEMLAYER_DATA_DIR``.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import json
import os
import re
import threading
import time
import unicodedata
from collections.abc import Callable, Iterator
from pathlib import Path

from . import profile

OBSERVER_VARS = ("MEMLAYER_OBSERVER_PROCESS",)


# ---------------------------------------------------------------- switch
def is_observer() -> bool:
    return any(os.environ.get(k, "") == "1" for k in OBSERVER_VARS)


def enabled() -> bool:
    """On with ``MEMLAYER_ENABLED=1`` or, without the variable (e.g. a Desktop session), with the
    switch file ``.memlayer/enabled``; the plugin is on by default inside a project.

    The opt-out mark beats everything, ``0`` beats the switch file, and inside the observer
    process the layer is always off.
    """
    if is_observer():
        return False
    # "off on purpose" first, for the plugin and the project install alike: a person who ran
    # /memlayer:disable or ``memory.py off`` is not recorded, whatever a variable in a settings
    # file or a shell says (``on`` / ``enable`` take the mark away)
    if data_file("opt_out").is_file():
        return False
    # the profile's own switch variable first: it is what the hook's shell guard reads, so
    # "on" here never disagrees with hooks that exit before python
    v = os.environ.get(profile.enable_var(), "").strip() or profile.setting("ENABLED")
    if v:
        return v == "1"
    if switch_file().is_file():
        return True
    # the plugin: on in a project by default (no settings file carries a switch for it), never
    # where the person turned it off, and never by itself outside a project (``AUTO``)
    return (
        os.environ.get("MEMLAYER_PLUGIN") == "1" and os.environ.get("MEMLAYER_PLUGIN_AUTO") == "1"
    )


def plugin_mode() -> bool:
    """Run by the Claude Code plugin's launcher (its code is not in the project)."""
    return os.environ.get("MEMLAYER_PLUGIN") == "1"


_LOCAL = None


def open_local(req: object, timeout: float):  # noqa: ANN201 — an http.client response
    """Open a URL on this machine (the embedding runtime, the reranker helper) without any
    proxy: the default opener follows ``http_proxy`` and the system proxy settings even for
    127.0.0.1, which would hand a query and memory passages to the proxy."""
    global _LOCAL
    if _LOCAL is None:
        import urllib.request

        _LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return _LOCAL.open(req, timeout=timeout)  # type: ignore[arg-type]


def cli(words: str) -> str:
    """How a person types a command here: ``memory.py <words>`` in a project install, the
    plugin's ``/memlayer:<name>`` when the plugin runs (its code is not in the project)."""
    if not plugin_mode():
        return f"memory.py {words}"
    head, _, rest = words.partition(" ")
    if head == "session":  # naming a session is part of the sessions command there
        return "/memlayer:sessions name " + (rest or "<NAME>")
    head = {"on": "enable", "off": "disable"}.get(head, head)
    return f"/memlayer:{head}" + (f" {rest}" if rest else "")


def switch_file() -> Path:
    """The env-independent switch written by ``memory.py on`` (per checkout, not in git)."""
    return data_file("switch")


# ---------------------------------------------------------------- paths
def repo_root() -> Path:
    """The checkout this code is in (tools/memlayer/common.py → repo)."""
    return profile.code_root()


def main_root(start: Path | None = None) -> Path:
    """The main checkout (a worktree's ``.git`` file points into ``<main>/.git/worktrees``)."""
    root = start or repo_root()
    git = root / ".git"
    if git.is_file():
        m = re.match(r"gitdir:\s*(.+)", git.read_text(encoding="utf-8", errors="replace").strip())
        if m:
            gitdir = Path(m.group(1).strip())
            if not gitdir.is_absolute():
                gitdir = (root / gitdir).resolve()
            # <main>/.git/worktrees/<name>
            if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
                return gitdir.parent.parent.parent
    return root


def _env_path(name: str, default: Path) -> Path:
    v = os.environ.get(name, "").strip()
    return Path(v) if v else default


def _project_path(v: str) -> Path:
    """A path from the profile or a setting: absolute as given, else under the main checkout."""
    p = Path(v.strip()).expanduser()
    return p if p.is_absolute() else main_root() / p


# ---------------------------------------------------------------- data layout
# The data root is ``.memlayer/`` of the main checkout (docs/data-layout.md). ``DATA_FILES`` is
# the one table of what lives where.
DATA_ROOT = Path(".memlayer")
LAYOUT_MARK = "layout"  # a file in the data root: its layout number
LAYOUT_NUMBER = "2"

# logical name → path relative to the data root; "{s}" is the session's folder name
DATA_FILES: dict[str, str] = {
    "session": "sessions/{s}",
    "state": "sessions/{s}/state.json",
    "state_lock": "sessions/{s}/state.lock",
    "observer_lock": "sessions/{s}/observer.lock",
    "observer_log": "sessions/{s}/observer.log",
    "observations": "observations/{s}/observations.md",
    "reflections": "reflections/{s}/reflections.md",
    "reflection_archive": "reflections/{s}/archive",
    "handover": "sessions/{s}/handover.md",
    "knowledge": "sessions/{s}/knowledge-suggestions.md",
    "usage": "sessions/{s}/usage.jsonl",
    "outputs": "sessions/{s}/outputs",
    "switch": "enabled",
    "opt_out": "disabled",
    "error_log": "logs/error.log",
    "embed_down": "runtime/embed-down",
    "embed_slow": "runtime/embed-slow",
    "model_missing": "runtime/model-missing",
    "sensor": "runtime/sensor",
    "first_prompt": "runtime/first-prompt",
    "orchestrator": "sessions/orchestrator",
    "board": "sessions/board.md",
    "progress": "progress",
    "names": "sessions/names",
    "session_log": "logs/sessions.jsonl",
    "session_log_state": "runtime/session-log",
}
# the sessions' own Markdown by record kind: (folder, file) under the data root
RECORDS = {
    "observation": ("observations", "observations.md"),
    "reflection": ("reflections", "reflections.md"),
}


def data_dir() -> Path:
    """The data root: the person's own folder when a setting names one (``MEMLAYER_DATA_DIR``),
    else ``.memlayer/`` of the main checkout."""
    v = profile.setting("DATA_DIR")
    return Path(v) if v else main_root() / DATA_ROOT


def data_file(key: str, session: str = "") -> Path:
    """The path of a data file or folder by its logical name (``DATA_FILES``)."""
    return data_dir() / DATA_FILES[key].format(s=_safe(session) if session else "")


# The fixed words of our own Markdown.
TASK_TAGS = ("current-task", "next-step")
REFLECTION_HEADINGS = (
    "Current state",
    "Key decisions",
    "Technical changes",
    "Timeline",
    "Durable knowledge candidates",
)
KNOWLEDGE_LABELS = ("Decision", "Pattern", "Pitfall")
CHANGE_WORD = "CHANGE"
CHANGE_FIELDS = ("topic", "old", "new")
RECORD_MARKS = {  # the comment line above a block: word, "bytes", "conversation"
    "observation": "observation",
    "reflection": "reflection",
    "b": "bytes",
    "c": "conversation",
}


def record_mark(word: str) -> str:
    return RECORD_MARKS[word]


def session_records() -> list[tuple[str, Path, str]]:
    """(session folder name, file, kind) of every session's observation and reflection file."""
    root = data_dir()
    out: list[tuple[str, Path, str]] = []
    try:
        names: set[str] = set()
        for folder, _ in RECORDS.values():
            if (root / folder).is_dir():
                names |= {p.name for p in (root / folder).iterdir() if p.is_dir()}
        for name in sorted(names):
            for kind, (folder, fname) in RECORDS.items():
                if (root / folder / name / fname).is_file():
                    out.append((name, root / folder / name / fname, kind))
    except OSError:
        pass
    return out


# The board's fixed words (a protocol other sessions read).
BOARD_WORDS = {
    "session": "Session",
    "new_session": "NEW-SESSION",
    "status_info": "Status: info",
    "everyone": "everyone",
}
EVERYONE = frozenset({BOARD_WORDS["everyone"]})


def board_word(key: str) -> str:
    """The board's fixed word for ``key``."""
    return BOARD_WORDS[key]


def declaration(name: str) -> str:
    """The first line that names a new session."""
    return f"You are Session {name}."


def orchestrator() -> str:
    """Addressee of a session's NEW-SESSION message: the ``ORCHESTRATOR`` setting, else the first
    line of ``<data>/sessions/orchestrator`` (``claude --bg`` does not pass the command line env),
    else "everyone"."""
    v = profile.setting("ORCHESTRATOR")
    if v:
        return v
    try:
        v = data_file("orchestrator").read_text(encoding="utf-8").strip().splitlines()[0].strip()
    except (OSError, IndexError):
        v = ""
    return v if _SID.fullmatch(v) else board_word("everyone")


def board_path() -> Path | None:
    """The sessions' board (None when the profile has no board)."""
    if not profile.feature("board"):
        return None
    v = profile.setting("BOARD_FILE")
    if v:
        return Path(v)
    return data_file("board")


def is_board_path(path: str) -> bool:
    """A path naming the board file (by name: a worktree session reads the main copy's)."""
    board = board_path()
    return bool(path) and board is not None and Path(path).name == board.name


def _progress_default() -> Path:
    v = profile.setting("PROGRESS_DIR")
    if v:
        return Path(v)
    return data_file("progress")


def progress_dir() -> Path | None:
    """Where the sessions' progress notes live (None when the feature is off)."""
    return _progress_default() if profile.feature("progress_notes") else None


def progress_note(name: str) -> Path | None:
    """A session's progress note: ``<name>.md`` under the data root's ``progress/``."""
    d = progress_dir()
    if d is None:
        return None
    return d / f"{_safe(name)}.md"


def identity_dir() -> Path | None:
    """The ``<session_id>`` → name mappings (None when the feature is off)."""
    if not profile.feature("session_names"):
        return None
    v = profile.setting("NAMES_DIR")
    if v:
        return Path(v)
    return data_file("names")


def decision_dir() -> Path | None:
    """The decision folder: a setting, else the profile's ``decisions_dir``, else none."""
    v = profile.setting("DECISIONS_DIR") or str(profile.config().get("decisions_dir") or "")
    return _project_path(v) if v.strip() else None


def team_file() -> Path | None:
    v = profile.setting("TEAM_FILE") or str(profile.config().get("team_file") or "")
    return _project_path(v) if v.strip() else None


def extra_sources() -> list[Path]:
    """Extra Markdown folders: ``MEMLAYER_EXTRA_SOURCES`` (comma separated) first, then
    the profile's ``extra_sources``; relative paths are under the main checkout."""
    out: list[Path] = []

    def add(p: Path) -> None:
        if not p.is_symlink() and p not in out:  # a folder link is never followed
            out.append(p)

    # the person's own setting: any folder of theirs
    for v in profile.setting("EXTRA_SOURCES").split(","):
        if v.strip():
            add(_project_path(v))
    # the shared profile (in git, read in every teammate's session): only folders inside the
    # project, no "..", "~", absolute or hidden path, no link
    root = main_root()
    for v in profile.config().get("extra_sources") or []:
        rel = Path(v.strip())
        if rel.is_absolute() or v.strip().startswith("~"):
            continue
        if any(part == ".." or part.startswith(".") for part in rel.parts):
            continue
        p = root / rel
        try:
            if not p.resolve().is_relative_to(root.resolve()):
                continue
        except OSError:
            continue
        add(p)
    return out


def instruction_dir() -> Path:
    return Path(__file__).resolve().parent / "instructions"


# ---------------------------------------------------------------- session identity
_SAFE = re.compile(r"[^A-Za-z0-9_-]")
_SID = re.compile(r"[A-Za-z0-9-]{1,128}")


_FOLD = str.maketrans("çğıöşüÇĞİÖŞÜâîûÂÎÛ", "cgiosuCGIOSUaiuAIU")
# names of shared entries in the data directory: a session must never be called like one of them
_RESERVED = {
    "sensor",
    "index",
    "document",
    "error",
    "progress",
    "names",
    "session-log",
    "sessions",
    "observations",
    "reflections",
    "runtime",
    "logs",
    "memory",
    "documents",
    "layout",
    "enabled",
    "disabled",
    "orchestrator",
}


def _safe(name: str) -> str:
    s = _SAFE.sub("_", name.translate(_FOLD)).strip("_")[:64]
    return "o-" + s if s.lower() in _RESERVED else s


def mapped_name(sid: str) -> str:
    """The name mapped to ``<session_id>`` (``sessions/names/<session_id>``), or ``""``."""
    d = identity_dir()
    if not sid or not _SID.fullmatch(sid) or d is None:
        return ""
    try:
        f = d / sid
        if f.is_file() and not f.is_symlink():  # a link would show another file's text
            return _safe(f.read_text(encoding="utf-8").strip())
    except OSError:
        pass
    return ""


def session_name(hook_input: dict) -> str:
    """Name of the session the hook runs in.

    Order: the ``names/<session_id>`` mapping (written by the orchestrator, the ``memory.py
    session`` command or the first prompt's name declaration), then ``MEMLAYER_SESSION``, then
    ``s-<first 8 of session_id>``. The mapping wins because ``claude --bg`` hands its own
    environment (and so a parent's MEMLAYER_SESSION) to the sessions it opens.
    """
    sid = str(hook_input.get("session_id") or "")
    ad = mapped_name(sid)
    if ad:
        return ad
    ad = env_name()
    if ad and not (identity_dir() is None and os.environ.get("CLAUDE_JOB_DIR", "").strip()):
        # with the name mapping off, a background session's env name is its opener's
        # (``claude --bg`` hands its environment on): never taken
        return ad
    return "s-" + (_safe(sid)[:8] or "unknown")


# A name declaration: the FIRST non-empty line of the prompt (of its "Task:" part on Desktop) is
# "You are Session <NAME>" (optional Markdown marks or backticks, case-insensitive) followed by
# nothing or punctuation, or holds only ``MEMLAYER_SESSION=<NAME>``. Only the first line: a brief
# pasted further down, a code-block example or a narration never names the session. Names are
# short codes.
_NAME = r"[A-Za-z][A-Za-z0-9_-]{0,31}"
_MARKS = r"[ \t>*_-]*"
_DECLARE = re.compile(
    rf"{_MARKS}`?MEMLAYER_SESSION=([^\s`]{{1,40}})`?[ \t.]*$"
    rf"|{_MARKS}you[ \t]+are[ \t]+session[ \t]+`?([^\s`'’.:;,!]{{1,40}})`?[*_`]*"
    r"(?:[ \t]*(?:[.:;,!(—–-].*)?)$",
    re.IGNORECASE,
)
# a Desktop child session's first message: worktree note, the parent's "Background", then the
# prompt given to start_session after a "Task:" line
_TASK = re.compile(r"^Task:[ \t]*", re.MULTILINE)
_BACKGROUND = re.compile(r"^Background\b", re.MULTILINE)


def valid_name(raw: str) -> str:
    """``raw`` when it can name a session, else ``""``: a short code, not a reserved
    data-directory name, not the unnamed ``s-`` prefix."""
    raw = raw.strip()
    if not re.fullmatch(_NAME, raw) or raw.lower() in _RESERVED or raw.lower().startswith("s-"):
        return ""
    return raw


def declared_name(prompt: str) -> str | None:
    """The session name the prompt's first line declares, or None."""
    text = unicodedata.normalize("NFC", prompt or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    first = next((ln for ln in text.split("\n") if ln.strip()), "")
    m = _DECLARE.fullmatch(first)
    tasks = list(_TASK.finditer(text)) if not m and _BACKGROUND.search(text) else []
    if tasks:  # a Desktop child: the prompt it was started with
        rest = text[tasks[-1].end() :]
        m = _DECLARE.fullmatch(next((ln for ln in rest.split("\n") if ln.strip()), ""))
    if not m:
        return None
    return valid_name((m.group(1) or m.group(2) or "").translate(_FOLD)) or None


def _placeholder(name: str) -> bool:
    """An empty mapping or an ``s-…`` one (written for a session whose name was suspect)."""
    return not name or name.lower().startswith("s-")


def _write_mapping(sid: str, text: str, replace: bool) -> bool:
    """Write ``names/<sid>`` whole or not at all: a temporary file, then ``link`` (fails when the
    mapping exists: a hook and the CLI racing cannot both win, a reader never sees it half
    written) or ``replace``. False when ``link`` found a mapping (or mappings are off)."""
    d = identity_dir()
    if d is None:
        return False
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{sid}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp.write_text(text + "\n", encoding="utf-8")
    try:
        if replace:
            tmp.replace(d / sid)
            return True
        try:
            os.link(tmp, d / sid)
        except FileExistsError:
            return False
        return True
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()


def claim_name(sid: str, name: str, overwrite: bool = False) -> tuple[str, str]:
    """Write ``names/<sid>`` = ``name``. Never overwrites a real name silently.

    Returns (status, effective name): ``written``, ``same`` (already this name, case folded:
    APFS keeps one directory for QA and qa), ``taken`` (another name is mapped; kept unless
    ``overwrite``), ``invalid`` (bad id or name). A placeholder (empty, ``s-…``) is replaced.
    """
    name = valid_name(name)
    d = identity_dir()
    if not name or not sid or not _SID.fullmatch(sid) or d is None:
        return "invalid", ""
    f = d / sid
    for _ in range(3):
        if not (f.exists() or f.is_symlink()):
            if _write_mapping(sid, name, replace=False):
                return "written", name
            continue  # someone else wrote it meanwhile: look again
        old = mapped_name(sid)  # read after the file is known to exist: links appear whole
        if old and old.lower() == name.lower():
            return "same", old
        if _placeholder(old) or overwrite:
            _write_mapping(sid, name, replace=True)
            return "written", name
        return "taken", old
    return "taken", mapped_name(sid)


def hold_placeholder(sid: str) -> str:
    """Pin an unmapped session to ``s-<id8>`` (its environment name was suspect); returns it."""
    ph = "s-" + (_safe(sid)[:8] or "unknown")
    if sid and _SID.fullmatch(sid) and not mapped_name(sid):
        _write_mapping(sid, ph, replace=False)
    return ph


def name_holders(name: str, sid: str) -> list[str]:
    """Other session ids mapped to ``name`` (case folded)."""
    out = []
    d = identity_dir()
    if d is None:
        return out
    try:
        for f in d.iterdir():
            if f.name != sid and not f.name.startswith("."):
                other = mapped_name(f.name)
                if other and other.lower() == name.lower():
                    out.append(f.name)
    except OSError:
        pass
    return sorted(out)


def env_name() -> str:
    """The name the environment gives: ``MEMLAYER_SESSION``."""
    return _safe(profile.setting("SESSION"))


def env_name_suspect(sid: str) -> bool:
    """True when this session's ``MEMLAYER_SESSION`` most likely is not its own: it is set and the
    session runs in the background (``claude --bg`` hands the parent's environment to the
    sessions it opens, so it is never the opener's) or the name is another session's mapping."""
    env = env_name()
    if not env:
        return False
    return bool(os.environ.get("CLAUDE_JOB_DIR", "").strip()) or bool(name_holders(env, sid))


# The first-prompt window: SessionStart(startup|clear) leaves a marker holding the name its start
# context was given under ("*" = deferred); the first UserPromptSubmit takes it.
_FIRST_KEEP_S = 7 * 24 * 3600
DEFERRED = "*"


def _first_dir() -> Path:
    private_data_dir()
    return data_file("first_prompt")


def mark_first_prompt(sid: str, given: str) -> None:
    if not sid or not _SID.fullmatch(sid):
        return
    d = _first_dir()
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{sid}.{os.getpid()}.tmp"
    tmp.write_text(given or DEFERRED, encoding="utf-8")
    tmp.replace(d / sid)
    cutoff = time.time() - _FIRST_KEEP_S  # sessions that never got a prompt
    for p in d.iterdir():
        with contextlib.suppress(OSError):
            if p.stat().st_mtime < cutoff:
                p.unlink()


def take_first_prompt(sid: str) -> str | None:
    """The marker's content (and remove it), or None when this is not the first prompt."""
    if not sid or not _SID.fullmatch(sid):
        return None
    p = _first_dir() / sid
    try:
        given = p.read_text(encoding="utf-8")
        p.unlink()
    except OSError:
        return None
    return given.strip() or DEFERRED


def named_session(hook_input: dict) -> bool:
    """True when the session has a real name (board messages are addressed to names)."""
    return not session_name(hook_input).startswith("s-")


_SUBAGENT_TRANSCRIPT = re.compile(r"[/\\]subagents[/\\]agent-[^/\\]+\.jsonl$")


def subagent(hook_input: dict) -> bool:
    """True when the hook fires inside a subagent (Agent tool) or an in-process teammate.

    Such hooks carry the parent's ``session_id`` (so the same session name) plus the ``agent_id``
    of the running agent, which is absent in the main context. ``agent_type`` is no sign: it is
    also set for ``claude --agent``. A ``transcript_path`` under ``…/subagents/agent-*.jsonl``
    counts as a sign too, for a hook input that names the agent's own transcript."""
    if str(hook_input.get("agent_id") or "").strip():
        return True
    return bool(_SUBAGENT_TRANSCRIPT.search(str(hook_input.get("transcript_path") or "")))


def private_data_dir() -> Path:
    """The data directory, readable only by its owner (it holds conversation excerpts)."""
    root = data_dir()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.stat().st_mode & 0o077:
        root.chmod(0o700)
    if not (root / LAYOUT_MARK).is_file():
        with contextlib.suppress(OSError):
            (root / LAYOUT_MARK).write_text(LAYOUT_NUMBER + "\n", encoding="utf-8")
            if not (root / ".gitignore").exists():  # local only, never in git
                (root / ".gitignore").write_text("*\n", encoding="utf-8")
    # the folders the health marks and logs are written into (a mark is one ``touch``)
    for sub in ("runtime", "logs"):
        with contextlib.suppress(OSError):
            (root / sub).mkdir(exist_ok=True)
    return root


def session_dir(name: str) -> Path:
    """The session's folder for its state, logs and locks (created)."""
    private_data_dir()
    d = data_file("session", name)
    d.mkdir(parents=True, exist_ok=True)
    return d


def session_file(key: str, name: str) -> Path:
    """A session's file by logical name (``observations``, ``reflections``, ``handover`` …); its
    folder is created."""
    private_data_dir()
    p = data_file(key, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------- secrets
_LABEL = (
    r"[A-Za-z0-9_.\-]*?(?:password|passwd|passphrase|parola|şifre|sifre|pwd|token(?!s)|secret"
    r"|api[_\-]?key|access[_\-]?key|private[_\-]?key|credentials?)[A-Za-z0-9_\-]*"
)
_SECRETS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
        "[redacted-key]",
    ),
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}"), "[redacted-key]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"), "[redacted-key]"),
    (re.compile(r"AIza[0-9A-Za-z_\-]{20,}"), "[redacted-key]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"), "[redacted-key]"),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), "[redacted-key]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[redacted-key]"),
    (re.compile(r"https://hooks\.slack\.com/services/[A-Za-z0-9/_\-]+"), "[redacted-url]"),
    # user:password@ inside any URL (postgresql://app:…@db)
    (re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://[^\s:/@'\"]+:)[^\s@/'\"]+@"), r"\1[redacted]@"),
    (re.compile(r"(?i)\b(basic)(\s+|%20|\+)[A-Za-z0-9+/]{8,}={0,2}"), r"\1 [redacted]"),
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{8,}"), r"\1 [redacted]"),
    # labelled values, the label may be part of a longer name (SHOP_TEST_PASSWORD=…),
    # quoted (JSON / dict / shell) or bare
    (
        re.compile(
            rf"(?i)({_LABEL})(['\"]?\s*[:=]\s*)(?!\[redacted)"
            r"(\"[^\"\n]*\"|'[^'\n]*'|[^\s'\",;}\])]+)"
        ),
        r"\1\2[redacted]",
    ),
    # command line flags: --password X (a flag starts a word: "20-token-generated" and
    # ".../send-password-sms" are names, not flags; the value is on the same line)
    (
        re.compile(
            r"(?i)(?<![\w./{}-])(--?[A-Za-z0-9\-]*(?:password|passwd|parola|token|secret|api-key)"
            r"[A-Za-z0-9\-]*)([ \t]+)(?!-)(?!\[redacted)(\S+)"
        ),
        r"\1\2[redacted]",
    ),
    # cookie values (Playwright storage state, Set-Cookie dumps)
    (re.compile(r"(\"value\"\s*:\s*\")[A-Za-z0-9%._~+/=\-]{16,}(\")"), r"\1[redacted]\2"),
]
_SECRET_ENV = re.compile(
    r"PASSWORD|PASSWD|TOKEN|SECRET|API_?KEY|ACCESS_KEY|PRIVATE_KEY|DATABASE_URL|_DSN$|WEBHOOK"
    r"|COOKIE|CREDENTIAL",
    re.I,
)


def _env_secrets() -> list[str]:
    """Values of secret-named variables of this process (the .env file itself is never read)."""
    vals = {v for k, v in os.environ.items() if _SECRET_ENV.search(k) and len(v) >= 8}
    return sorted(vals, key=len, reverse=True)


def mask(text: str) -> str:
    for v in _env_secrets():
        text = text.replace(v, "[redacted]")
    for rx, repl in _SECRETS:
        text = rx.sub(repl, text)
    return text


# A document of an extra source is not ours and goes to the model when found: a few more
# forms than our own text (short "pass"/"pwd" labels, JWTs). Ordinary words ("passed: 3",
# "bypass") stay; the mask follows forms and never catches every secret (docs/privacy.md).
_DOC_SECRETS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),
        "[redacted-key]",
    ),
    (
        re.compile(
            r"(?i)\b([A-Za-z0-9_.\-]*?(?:pass|pwd|pw)\b)(['\"]?\s*[:=]\s*)(?!\[redacted)"
            r"(\"[^\"\n]*\"|'[^'\n]*'|[^\s'\",;}\])]+)"
        ),
        r"\1\2[redacted]",
    ),
]


def mask_document(text: str) -> str:
    text = mask(text)
    for rx, repl in _DOC_SECRETS:
        text = rx.sub(repl, text)
    return text


# ---------------------------------------------------------------- state (state.json)
@contextlib.contextmanager
def _flock(path: Path, blocking: bool = True) -> Iterator[bool]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open("a+")
    try:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        yield True
    finally:
        fh.close()  # closing releases the lock


def read_state(name: str) -> dict:
    """The session's state (``{}`` when there is none yet or it cannot be read)."""
    session_dir(name)
    try:
        return json.loads(data_file("state", name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def update_state(name: str, fn: Callable[[dict], object]) -> dict:
    """Read-modify-write ``state.json`` under a short lock (hooks and the observer share it)."""
    d = session_dir(name)
    with _flock(data_file("state_lock", name)):
        st = read_state(name)
        fn(st)
        tmp = d / f"state.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(data_file("state", name))
        return st


def bump(name: str, **inc: int) -> None:
    """Add to the machine-readable counters in ``state.json["counters"]``."""

    def f(s: dict) -> None:
        c = s.setdefault("counters", {})
        for k, v in inc.items():
            c[k] = int(c.get(k, 0)) + int(v)

    update_state(name, f)


@contextlib.contextmanager
def session_lock(name: str, blocking: bool = False) -> Iterator[bool]:
    """One observer/reflector per session at a time (flock; released when the process dies)."""
    session_dir(name)
    with _flock(data_file("observer_lock", name), blocking=blocking) as got:
        yield got


def lock_free(name: str) -> bool:
    with session_lock(name, blocking=False) as got:
        return got


# ---------------------------------------------------------------- misc
def now_utc() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)  # noqa: UP017 — runs on python 3.9 too


def stamp() -> str:
    return now_utc().strftime("%Y-%m-%dT%H:%MZ")


def log_error(where: str, exc: BaseException) -> None:
    """Hooks never break the session: errors land in ``logs/error.log`` (no secrets: masked)."""
    try:
        p = data_file("error_log")
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {where}: {mask(repr(exc))[:500]}\n")
    except OSError:
        pass


def clip(text: str, limit: int, tail: bool = False) -> str:
    if len(text) <= limit:
        return text
    if limit <= 1:
        return ""
    return ("…" + text[-(limit - 1) :]) if tail else (text[: limit - 1] + "…")
