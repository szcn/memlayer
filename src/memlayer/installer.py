"""Install the memory layer into a project, update it, and take it out again.

The memlayer repo is the single source: ``python3 install.py <project>`` from a clone, or
``memlayer install <project>`` from the uv tool, or ``python3 tools/memlayer/memory.py install``
from an installed copy. It copies the code into ``tools/memlayer/`` (``session_log.py`` only with
the profile's ``session_log``, ``tests/`` only with its ``install_tests``) and the skills the
profile lists (default ``memory-search`` and ``memory-setup``), writes a profile
``.claude/memlayer.json`` (``profile.NEW_PROFILE``) where there is none, MERGES the hooks into the
project's ``.claude/settings.json`` (other hooks and keys stay; a second run changes nothing; a
memory hook with another command is replaced in place, never doubled), writes
``autoCompactWindow`` 300000 only when the key is missing and makes git ignore the data folder and
the personal settings. A recorded file or hook the current source and profile do not bring is taken
out, while it is what the install wrote.

A project that has ``tools/memlayer`` but no install record (a copy made by hand) is refused unless
``adopt``: then the files and hooks that are byte for byte what this source would write are
recorded as ours, so an update replaces them; anything else differing is kept and named (``force``
writes it). ``dry_run`` computes everything and writes nothing.

What it did is written to ``.claude/memlayer-install.json`` (with the source version and commit);
``uninstall`` takes back exactly that: a hook it added (one it replaced gets its previous command
back), a file whose content is still what it wrote (a file changed since is kept and named), the
``autoCompactWindow`` it wrote while it still has that value, its ``.gitignore`` lines, the folders
it created when empty. The memory switch (``.memlayer/enabled``, ``settings.local.json``) and the
status line, when it is ours, go too. Memory data (``.memlayer``) is never removed.

Nothing is written when a step cannot be done (broken settings.json, a path leading outside the
project through a symbolic link): every change is computed first.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if __package__ in (None, ""):  # run as a file: say how it is meant to be run, no traceback
    raise SystemExit(
        "installer.py is a module, not a command. From a clone: python3 install.py <project>; "
        "in a project: python3 tools/memlayer/memory.py install <project>."
    )

from . import __version__, activation, common, profile  # noqa: E402

HERE = Path(__file__).resolve().parent
MANIFEST_REL = Path(".claude") / "memlayer-install.json"
SETTINGS_REL = Path(".claude") / "settings.json"
CODE_DIR_REL = Path("tools") / "memlayer"
AUTO_COMPACT = 300_000
CODE_FILES = (
    "__init__.py",
    "activation.py",
    "common.py",
    "compression.py",
    "context.py",
    "doctor.py",
    "features.py",
    "hooks.py",
    "installer.py",
    "memory.py",
    "observer.py",
    "plugin.py",
    "profile.py",
    "reembed.py",
    "reranker.py",
    "retrieval.py",
    "statusline.py",
)
INSTRUCTIONS_DIR = "instructions"
TEMPLATES_DIR = "templates"
SKILLS = ("memory-search", "memory-setup")
SESSION_LOG_FILE = "session_log.py"  # the session log: profile ``session_log``
TESTS_DIR = "tests"  # profile ``install_tests``
IGNORE_LINES = ("/.memlayer/", ".claude/settings.local.json")
IGNORE_COMMENT = "# memlayer (tools/memlayer): local memory data and personal settings"


def ignore_lines(root: Path) -> tuple[str, ...]:
    """The lines the project's ``.gitignore`` needs: the data root and the personal settings."""
    return IGNORE_LINES


# (event, matcher, timeout s): one entry each, all through the single entry point hooks.py
HOOKS: tuple[tuple[str, str | None, int], ...] = (
    ("SessionStart", "startup|resume|clear|compact", 60),
    ("UserPromptSubmit", None, 15),
    ("PostToolUse", "Bash|Grep|mcp__.*", 10),
    ("PostToolUse", "Read", 10),
    ("Stop", None, 10),
    ("PreCompact", None, 15),
    ("PostCompact", None, 15),
)
_GUARD = (
    '[ "${{{v}:-}}" = 1 ] || {{ [ -z "${{{v}:-}}" ] && '
    '{{ [ -f "$CLAUDE_PROJECT_DIR/.memlayer/enabled" ]'
    ' || [ -f "$CLAUDE_PROJECT_DIR/../../../.memlayer/enabled" ]; }}; }} || exit 0; '
)


# the session log (profile ``session_log``): (event, matcher, argument); never behind the memory
# switch, never fails a session (``2>/dev/null; exit 0``)
SESSION_LOG_HOOKS: tuple[tuple[str, str | None, str], ...] = (
    ("SessionStart", "startup|resume", "open"),
    ("Stop", None, "title"),
    ("SessionEnd", None, "close"),
)
SESSION_LOG_TIMEOUT = 5

_VAR_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")


def hook_command(enable_var: str, event: str) -> str:
    """The cheap shell guard (off → exits before python starts) + the single entry point."""
    return (
        _GUARD.format(v=enable_var)
        + f'python3 "$CLAUDE_PROJECT_DIR/tools/memlayer/hooks.py" {event}'
    )


def session_log_command(arg: str) -> str:
    script = f'"$CLAUDE_PROJECT_DIR/tools/memlayer/{SESSION_LOG_FILE}"'
    return f"python3 -I {script} {arg} 2>/dev/null; exit 0"


def _marked(command: str, script: str, arg: str) -> bool:
    d = CODE_DIR_REL.as_posix()
    return f'{d}/{script}" {arg}' in command or f"{d}/{script} {arg}" in command


# a whole command this layer wrote: the switch guard, the entry point or the session log,
# nothing else
_SWITCH_TEST = r'\[ -f "\$CLAUDE_PROJECT_DIR/(?:\.\./\.\./\.\./)?\.memlayer/enabled" \]'
_OWN_COMMAND = re.compile(
    r'(?:\[ "\$\{(?P<v>[A-Za-z_][A-Za-z0-9_]{0,63}):-\}" = 1 \] \|\| \{ \[ -z "\$\{(?P=v):-\}" \]'
    r" && \{ " + _SWITCH_TEST + r" \|\| " + _SWITCH_TEST + r"; \}; \}"
    r" \|\| exit 0; )?"
    r'python3 (?:-I )?(?P<q>"?)(?:\$CLAUDE_PROJECT_DIR/)?tools/'
    r"memlayer/(?P<s>hooks\.py|session_log\.py)"
    r"(?P=q) (?P<a>[A-Za-z]+)(?: 2>/dev/null; exit 0)?"
)


def own_command(command: str, event: str) -> bool:
    """``command`` is exactly a memory hook command of ``event`` (no other shell in it)."""
    m = _OWN_COMMAND.fullmatch(command)
    if m is None:
        return False
    if m["s"] == "hooks.py":
        return m["a"] == event
    return any(ev == event and a == m["a"] for ev, _, a in SESSION_LOG_HOOKS)


def hook_specs(
    enable_var: str, session_log: bool = False
) -> list[tuple[str, str | None, int, str, tuple[str, str]]]:
    """(event, matcher, timeout, command, (script, argument)) of every hook to wire."""
    out = [(ev, m, t, hook_command(enable_var, ev), ("hooks.py", ev)) for ev, m, t in HOOKS]
    if session_log:
        out += [
            (ev, m, SESSION_LOG_TIMEOUT, session_log_command(arg), (SESSION_LOG_FILE, arg))
            for ev, m, arg in SESSION_LOG_HOOKS
        ]
    return out


@dataclass
class Report:
    changed: bool = False
    added: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # files not written: the install is partial
    adopted: list[str] = field(default_factory=list)  # unrecorded identical files/hooks taken over
    removed: list[str] = field(default_factory=list)  # ours, not brought by this source and profile
    dry_run: bool = False


class SourceError(Exception):
    """This source cannot give what the target's profile asks (a part is missing)."""


# ---------------------------------------------------------------- settings.json
def _matcher(entry: dict) -> str | None:
    m = entry.get("matcher")
    return m if isinstance(m, str) and m != "" else None


def _entries(settings: dict, event: str) -> list:
    hooks = settings.get("hooks")
    if not isinstance(hooks, dict):
        return []
    lst = hooks.get(event)
    return lst if isinstance(lst, list) else []


def shape_error(settings: dict) -> str:
    """Why ``settings['hooks']`` is not the shape Claude Code reads (then nothing is written)."""
    if "hooks" not in settings:
        return ""
    hooks = settings["hooks"]
    if not isinstance(hooks, dict):
        return "hooks is not an object"
    for event, lst in hooks.items():
        if not isinstance(lst, list):
            return f"hooks.{event} is not a list"
        for e in lst:
            if not isinstance(e, dict) or not isinstance(e.get("hooks", []), list):
                return f"hooks.{event} has an entry of an unexpected shape"
    return ""


def _claim(
    settings: dict,
    event: str,
    matcher: str | None,
    taken: list[int],
    mark: tuple[str, str] | None = None,
) -> tuple[dict, dict] | None:
    """(entry, hook) of our hook for (event, matcher): one with the same matcher first, else one
    of ours whose matcher was changed by hand (not another of our matchers). ``taken``: ids
    already claimed. ``mark``: (script, argument) the command carries (default: the entry point
    of ``event``)."""
    script, arg = mark or ("hooks.py", event)
    if script == "hooks.py":
        ours_matchers = {m for ev, m, _ in HOOKS if ev == event}
    else:
        ours_matchers = {m for ev, m, a in SESSION_LOG_HOOKS if ev == event and a == arg}
    best = None
    for e in _entries(settings, event):
        if not isinstance(e, dict):
            continue
        for h in e.get("hooks") or []:
            if not isinstance(h, dict) or id(h) in taken:
                continue
            command = str(h.get("command", ""))
            # exactly a command this layer writes: a person's own hook that only mentions the
            # path (a note, a test -f) is theirs and is neither replaced nor removed
            if not (_marked(command, script, arg) and own_command(command, event)):
                continue
            if _matcher(e) == matcher:
                return e, h
            if best is None and _matcher(e) not in ours_matchers:
                best = (e, h)
    return best


def merge_settings(
    settings: dict, enable_var: str, session_log: bool = False
) -> tuple[dict, list[dict]]:
    """Add the memory hooks; returns (settings, changes). Changes: ``{event, matcher, command,
    previous}`` — ``previous`` is the command of a memory hook replaced in place. A hook
    of ours whose matcher was changed by hand is ours still: not doubled, the matcher stays (and
    is the one recorded, so uninstall looks there). ``session_log``: the session log's three
    hooks too (profile ``session_log``)."""
    changes: list[dict] = []
    taken: list[int] = []
    for event, matcher, timeout, cmd, mark in hook_specs(enable_var, session_log):
        found = _claim(settings, event, matcher, taken, mark)
        if found is not None:
            where, old = found
            taken.append(id(old))
            if old.get("command") == cmd:
                continue
            changes.append(
                {
                    "event": event,
                    "matcher": _matcher(where),
                    "command": cmd,
                    "previous": old["command"],
                }
            )
            old["command"] = cmd
            continue
        if not isinstance(settings.get("hooks"), dict):
            settings["hooks"] = {}
        created = event not in settings["hooks"]
        lst = settings["hooks"].setdefault(event, [])
        entry: dict = {"matcher": matcher} if matcher is not None else {}
        entry["hooks"] = [{"type": "command", "command": cmd, "timeout": timeout}]
        lst.append(entry)
        changes.append(
            {
                "event": event,
                "matcher": matcher,
                "command": cmd,
                "previous": None,
                "created_event": created,
            }
        )
    return settings, changes


def _follow_matchers(settings: dict, records: list[dict]) -> None:
    """A record whose hook's matcher was changed by hand takes the matcher the hook sits under
    now (uninstall looks only there): one no other record of the same command holds (the two
    PostToolUse hooks share one command)."""
    by_key: dict[tuple[str, str], list[dict]] = {}
    for o in records:
        by_key.setdefault((str(o.get("event")), str(o.get("command"))), []).append(o)
    for (ev, cmd), recs in by_key.items():
        free = [
            _matcher(e)
            for e in _entries(settings, ev)
            if isinstance(e, dict)
            and any(isinstance(h, dict) and h.get("command") == cmd for h in e.get("hooks") or [])
        ]
        lost = []
        for o in recs:
            if o.get("matcher") in free:
                free.remove(o.get("matcher"))
            else:
                lost.append(o)
        for o in lost:
            if free:
                o["matcher"] = free.pop(0)


_ANY = object()


def holds(settings: dict, event: str, cmd: str, matcher: object = _ANY) -> bool:
    """``cmd`` is wired for ``event`` (under ``matcher`` when one is given)."""
    return any(
        isinstance(h, dict) and h.get("command") == cmd
        for e in _entries(settings, event)
        if isinstance(e, dict) and (matcher is _ANY or _matcher(e) == matcher)
        for h in (e.get("hooks") or [])
    )


def unmerge_settings(
    settings: dict, changes: list[dict], hooks_created: bool = True
) -> tuple[dict, list[str]]:
    """Undo ``merge_settings``' changes; returns (settings, warnings). An event list or the
    ``hooks`` key goes only when install created it and it is empty again (an empty one of the
    project's own stays, so the file comes back byte for byte)."""
    warnings: list[str] = []
    created_events = {
        str(ch.get("event"))
        for ch in changes
        if ch.get("created_event", True) and not ch.get("previous")
    }
    for ch in changes:
        event, matcher, cmd = ch.get("event"), ch.get("matcher"), ch.get("command")
        found = False
        prev = ch.get("previous")
        if prev and not own_command(str(prev), str(event)):
            warnings.append(
                f"{event}: the previous command in the install record is not a memory hook; "
                "it was not written back."
            )
            prev = None
        # only under the recorded matcher: the same command under another matcher may be the
        # project's own; install keeps the record on a matcher changed by hand
        entries = [
            e
            for e in _entries(settings, str(event))
            if isinstance(e, dict) and _matcher(e) == matcher
        ]
        for e in entries:
            hs = e.get("hooks") if isinstance(e.get("hooks"), list) else []
            for h in list(hs):
                if isinstance(h, dict) and h.get("command") == cmd:
                    found = True
                    if prev:
                        h["command"] = prev
                    else:
                        hs.remove(h)
                    break
            if found:
                if not hs:
                    settings["hooks"][event].remove(e)
                break
        if not found:
            warnings.append(f"{event} hook not found (changed by hand); left as it is.")
            continue
        if event in created_events and settings["hooks"].get(event) == []:
            settings["hooks"].pop(event, None)
    if hooks_created and isinstance(settings.get("hooks"), dict) and not settings["hooks"]:
        settings.pop("hooks")
    return settings, warnings


# ---------------------------------------------------------------- helpers
def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha(p: Path) -> str | None:
    try:
        return _sha(p.read_bytes()) if p.is_file() and not p.is_symlink() else None
    except OSError:
        return None


def source_root() -> Path:
    """The folder holding this source: the repo for a clone (``<repo>/src/memlayer``), else the
    code folder itself (an installed copy, a wheel)."""
    return HERE.parents[1] if HERE.parent.name == "src" else HERE


def tests_source() -> Path:
    """Where this source keeps its tests: ``<repo>/tests`` for a clone, ``tests/`` inside the code
    folder for an installed copy (profile ``install_tests``)."""
    inside = HERE / TESTS_DIR
    return inside if inside.is_dir() or HERE.parent.name != "src" else source_root() / TESTS_DIR


def _ls_files(folder: Path) -> set[str] | None:
    try:
        r = subprocess.run(
            ["git", "-C", str(folder), "ls-files", "-z", "--", "."],
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return {p for p in r.stdout.decode("utf-8", "surrogateescape").split("\0") if p}


def _tracked() -> set[str] | None:
    """The files git tracks in this code folder (relative), or None when it is not a git checkout
    holding the code (a wheel, an untracked copy): then only the name rules below apply."""
    out = _ls_files(HERE)
    return out if out is not None and all(f in out for f in CODE_FILES) else None


def _read_source(rel: str) -> bytes:
    try:
        return (HERE / rel).read_bytes()
    except OSError as e:
        raise SourceError(
            f"{HERE / rel}: missing from this source or unreadable ({type(e).__name__}); this "
            "copy lacks a part the profile asks for (install from the memlayer repository)."
        ) from e


def _payload(cfg: dict | None = None) -> dict[str, bytes]:
    """Published path (relative to the project) → content, from this code folder; ``cfg`` (the
    target's profile) picks the optional parts: session log, tests, skills. Only files git tracks
    here (when it is a checkout), never a hidden file or folder, a link or a cache. A part the
    profile asks for that this copy lacks raises ``SourceError``."""
    cfg = cfg if cfg is not None else dict(profile.DEFAULTS)
    tracked = _tracked()
    out: dict[str, bytes] = {}
    files = list(CODE_FILES) + ([SESSION_LOG_FILE] if cfg.get("session_log") is True else [])
    for f in files:
        out[str(CODE_DIR_REL / f)] = _read_source(f)
    subs = [(sub, HERE / sub, tracked) for sub in (INSTRUCTIONS_DIR, TEMPLATES_DIR)]
    if cfg.get("install_tests") is True:
        tests = tests_source()
        listed = None
        if tracked is not None and tests.is_dir():
            listed = {f"{TESTS_DIR}/{p}" for p in _ls_files(tests) or ()}
        subs.append((TESTS_DIR, tests, listed))
    for sub, folder, known in subs:
        if not folder.is_dir() or folder.is_symlink():
            raise SourceError(
                f"{folder}: this source has no such folder; this copy lacks a part the profile "
                "asks for (install from the memlayer repository)."
            )
        for f in sorted(folder.rglob("*")):
            rel = Path(sub) / f.relative_to(folder)
            if (
                f.is_file()
                and not f.is_symlink()
                and not any(part.startswith(".") or part == "__pycache__" for part in rel.parts)
                and not f.name.endswith((".pyc", ".pyo"))
                and (known is None or rel.as_posix() in known)
            ):
                out[str(CODE_DIR_REL / rel)] = f.read_bytes()
    skills = cfg.get("skills", list(SKILLS))
    for sk in SKILLS:  # only our own names: a profile cannot point the copy elsewhere
        if isinstance(skills, list) and sk in skills:
            out[str(Path(".claude") / "skills" / sk / "SKILL.md")] = _read_source(
                f"{TEMPLATES_DIR}/skills/{sk}/SKILL.md"
            )
    return out


def source_info() -> dict:
    """Which source this install came from: version, and the commit when it is a git clone."""
    info: dict = {"name": "memlayer", "version": __version__}
    if (source_root() / ".git").exists():
        try:
            head = subprocess.run(
                ["git", "-C", str(source_root()), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            dirty = subprocess.run(
                ["git", "-C", str(source_root()), "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return info
        if head.returncode == 0:
            info["commit"] = head.stdout.strip()
            info["dirty"] = bool(dirty.stdout.strip())
    return info


_COMMIT = re.compile(r"[0-9a-f]{7,64}")


def _version_tuple(v: object) -> tuple[int, ...] | None:
    parts = str(v).split(".")
    return tuple(int(p) for p in parts) if all(p.isdigit() for p in parts) else None


def _older_source(recorded: object, ours: dict) -> tuple[str, str]:
    """(refusal, warning) when this source may be behind the one the target was installed from: a
    lower version, or the recorded commit not in this clone's history. A source without a commit
    (an installed copy) cannot tell: a warning only."""
    if not isinstance(recorded, dict) or not recorded:
        return "", ""
    rv, ov = _version_tuple(recorded.get("version")), _version_tuple(ours.get("version"))
    if rv and ov and ov < rv:
        return (
            f"this source's version ({ours.get('version')}) is older than the one installed in the "
            f"project ({recorded.get('version')}); an older version is not installed "
            "(--force installs it)",
            "",
        )
    rc, oc = recorded.get("commit"), ours.get("commit")
    if not isinstance(rc, str) or not _COMMIT.fullmatch(rc) or rc == oc:
        return "", ""
    if not oc:
        return "", (
            f"the source is not a git clone; it could not be compared with the commit installed in "
            f"the project ({rc[:12]}) (if this copy may be behind, install from the memlayer "
            "repository instead)."
        )
    try:
        r = subprocess.run(
            ["git", "-C", str(source_root()), "merge-base", "--is-ancestor", rc, str(oc)],
            capture_output=True,
            timeout=10,
        )
        newer = r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        newer = False
    if newer:
        return "", ""
    return (
        f"the commit installed in the project ({rc[:12]}) is not in this source's history (newer, "
        "or another branch); not installed over it (--force installs it)",
        "",
    )


def _inside(root: Path, p: Path) -> bool:
    try:
        return p.resolve().is_relative_to(root)
    except OSError:
        return False


def _read_json(p: Path) -> tuple[dict | None, str]:
    if not p.exists():
        return {}, ""
    try:
        d = json.loads(p.read_text(encoding="utf-8") or "{}")
    except (OSError, ValueError) as e:
        return (
            None,
            f"{p}: unreadable or invalid JSON ({type(e).__name__}); nothing was written.",
        )
    if not isinstance(d, dict):
        return None, f"{p}: not a JSON object; nothing was written."
    return d, ""


def _read_text(p: Path) -> str:
    """A text file whatever its encoding: bytes that are not UTF-8 come back unchanged."""
    return p.read_bytes().decode("utf-8", "surrogateescape") if p.is_file() else ""


def _text_bytes(t: str) -> bytes:
    return t.encode("utf-8", "surrogateescape")


if TYPE_CHECKING:  # a runtime alias with "|" would break Python 3.9 (macOS python3)
    Style = tuple[int | str | None, str]  # indent (None: one line), end of file


def _dump(d: dict, style: Style = (2, "\n")) -> bytes:
    return (json.dumps(d, ensure_ascii=False, indent=style[0]) + style[1]).encode("utf-8")


def _style_of(p: Path) -> Style:
    """The indent and the last newline (or none) of the project's JSON file: a rewrite keeps the
    file's look, so uninstall gives it back byte for byte."""
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return 2, "\n"
    indent: int | str | None = 2
    if ":" in text and len(text.strip().splitlines()) == 1:
        indent = None  # a one-line file with keys stays one line ("{}" grows indented)
    for line in text.splitlines()[1:]:
        lead = line[: len(line) - len(line.lstrip())]
        if lead:
            indent = "\t" if lead.startswith("\t") else len(lead)
            break
    return indent, "\n" if text.endswith("\n") or not text else ""


def _ignored(root: Path, rel: str) -> bool:
    probe = rel.strip("/") + ("/x" if rel.endswith("/") else "")
    try:
        r = subprocess.run(
            ["git", "-C", str(root), "check-ignore", "-q", probe],
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


def _write(p: Path, data: bytes) -> None:
    """Atomic write: a fresh temp file (O_EXCL, random name: a planted link is never followed),
    then rename over ``p``; a link at ``p`` itself is refused by ``_link_error``."""
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".memlayer")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _link_error(root: Path, rel: Path) -> str:
    p = root / rel
    if not _inside(root, p.parent):
        return f"{rel}: the path leads outside the project (symbolic link); nothing was written."
    if p.is_symlink():
        return f"{rel}: symbolic link; it is not overwritten (merge by hand), nothing was written."
    return ""


def _missing_dirs(root: Path, p: Path) -> list[Path]:
    out = []
    d = p.parent
    while d != root and not d.exists():
        out.append(d)
        d = d.parent
    return out


def _refuse_self(target: Path, cfg: dict, manifest: dict, adopt: bool = False) -> str:
    """The source checkout itself, or an unrecorded copy (without ``adopt``), is refused."""
    src = profile.code_root()
    if target in (src, common.main_root(src)) or target in (HERE, source_root()):
        return f"{target}: this is the memory layer's own repository; install into another project"
    if not manifest and not adopt and (target / CODE_DIR_REL / "hooks.py").exists():
        return (
            f"{target}: tools/memlayer is already there but there is no install record (a copy "
            "made by hand); not installed "
            "over it. Use --adopt to take over the files identical to this source, "
            "--adopt --force to also write the ones that differ"
        )
    return ""


def _prune_after(root: Path, removed: list[Path], recorded: set[str]) -> None:
    """Clean up behind files of ours an update took out: the bytecode an interpreter left for
    exactly those modules, then the folders the install made that are empty. A folder we did not
    make, or one that still holds anything, stays."""
    for folder in {p.parent for p in removed}:
        pyc = folder / "__pycache__"
        if pyc.is_dir() and not pyc.is_symlink() and _inside(root, pyc):
            stems = {p.stem for p in removed if p.parent == folder and p.suffix == ".py"}
            for f in pyc.iterdir():
                if f.is_file() and f.suffix == ".pyc" and f.name.split(".")[0] in stems:
                    f.unlink()
            if not any(pyc.iterdir()):
                pyc.rmdir()
    for d in sorted(recorded, key=lambda d: -len(Path(d).parts)):
        p = root / d
        if p.is_dir() and not p.is_symlink() and _inside(root, p) and not any(p.iterdir()):
            p.rmdir()


# ---------------------------------------------------------------- install
def install(
    target: Path, force: bool = False, adopt: bool = False, dry_run: bool = False
) -> Report:
    rep = Report()
    if not target.is_dir():
        rep.errors.append(f"{target}: no such directory.")
        return rep
    root = target.resolve()
    if not (root / ".git").exists():
        rep.notes.append(
            "The target is not a git repository; the .gitignore lines are written anyway."
        )
    manifest_p = root / MANIFEST_REL
    manifest, err = _read_json(manifest_p)
    if manifest is None:
        rep.errors.append(err)
        return rep
    settings_p = root / SETTINGS_REL
    settings, err = _read_json(settings_p)
    if settings is None:
        rep.errors.append(err)
        return rep
    cfg_p = root / profile.CONFIG_REL
    cfg, err = _read_json(cfg_p)
    if cfg is None:
        rep.errors.append(err)
        return rep
    why = _refuse_self(root, cfg, manifest, adopt) or shape_error(settings)
    for rel in (SETTINGS_REL, MANIFEST_REL, profile.CONFIG_REL, Path(".gitignore")):
        why = why or _link_error(root, rel)
    if why:
        rep.errors.append(why if "nothing was written" in why else f"{why}; nothing was written.")
        return rep
    prof = dict(profile.DEFAULTS)
    prof.update({k: v for k, v in cfg.items() if k in profile.DEFAULTS})
    enable_var = str(prof.get("enable_var") or profile.DEFAULTS["enable_var"])
    session_log = prof.get("session_log") is True
    if not _VAR_NAME.fullmatch(enable_var):
        rep.errors.append(
            f"memlayer.json enable_var is not a valid variable name ({enable_var!r}); "
            "nothing was written."
        )
        return rep
    if enable_var not in profile.ENABLE_VARS:
        # the hooks would read a switch "on"/"off" never writes (profile reads only these)
        rep.errors.append(
            f"memlayer.json enable_var can only be {' or '.join(profile.ENABLE_VARS)} "
            f"({enable_var!r}); nothing was written."
        )
        return rep
    src_info = source_info()
    refusal, caution = _older_source(manifest.get("source"), src_info)
    if refusal and not force:
        rep.errors.append(f"{refusal}; nothing was written.")
        return rep
    for w in (refusal, caution):
        if w:
            rep.warnings.append(w)
    try:
        payload = _payload(prof)
    except SourceError as e:
        rep.errors.append(f"{e} Nothing was written.")
        return rep

    files: dict[str, str] = dict(manifest.get("files") or {})
    adopted: list[str] = []
    writes: dict[Path, bytes] = {}
    removes: list[Path] = []
    created_dirs: set[str] = set(manifest.get("created_dirs") or [])

    def plan(rel: str, data: bytes) -> None:
        p = root / rel
        if not _inside(root, p.parent):
            rep.errors.append(
                f"{rel}: the path leads outside the project (symbolic link); nothing was written."
            )
            return
        if p.is_symlink():
            rep.errors.append(f"{rel}: symbolic link; it is not overwritten, nothing was written.")
            return
        cur = _file_sha(p)
        new = _sha(data)
        if cur == new:
            # there already: recorded as ours, or the project's own (never taken over) — unless
            # adopting an unrecorded copy of this very layer
            if adopt and rel not in files:
                files[rel] = new
                adopted.append(rel)
            return
        if cur is not None and files.get(rel) != cur:
            if not force:
                rep.warnings.append(f"{rel}: changed locally, not written (--force writes it).")
                rep.skipped.append(rel)
                return
            # said out loud: a local change is lost
            done = "will be overwritten" if dry_run else "was overwritten"
            rep.warnings.append(f"{rel}: changed locally; with --force it {done}.")
        writes[p] = data
        files[rel] = new
        created_dirs.update(str(d.relative_to(root)) for d in _missing_dirs(root, p))

    for rel, data in payload.items():
        plan(rel, data)
    if not cfg_p.exists():
        plan(str(profile.CONFIG_REL), _dump(dict(profile.NEW_PROFILE)))
    # files of ours this install does not bring (a part the profile turned off, a file the source
    # does not have) go, while they are what we wrote; a changed one stays, named
    for rel, sha in sorted(files.items()):
        if rel in payload or rel == str(profile.CONFIG_REL):
            continue
        p = root / rel
        cur = _file_sha(p) if _inside(root, p.parent) else None
        if cur is not None and cur == sha:
            removes.append(p)
        elif cur is not None or p.is_symlink():
            rep.warnings.append(
                f"{rel}: not part of this install and changed since it was written; kept "
                "(dropped from the record)."
            )
        files.pop(rel)

    merged, changes = merge_settings(json.loads(json.dumps(settings)), enable_var, session_log)
    # records of hooks deleted by hand are dropped: uninstall never writes back a "previous" for
    # a hook that is not there
    old_hooks = [
        dict(o)  # a copy: the new record is compared with the one on disk before it is written
        for o in (manifest.get("hooks") or [])
        if isinstance(o, dict) and holds(settings, str(o.get("event")), str(o.get("command")))
    ]
    for ch in changes:  # an update replacing our own recorded command keeps the first "previous"
        prev = next((o for o in old_hooks if o.get("command") == ch["previous"]), None)
        if prev is not None:
            ch["previous"] = prev.get("previous")
            old_hooks.remove(prev)
    _follow_matchers(merged, old_hooks + changes)
    # hooks of ours this profile does not wire (session_log turned off): taken out
    wired = {(ev, cmd) for ev, _m, _t, cmd, _mk in hook_specs(enable_var, session_log)}
    stale = [o for o in old_hooks if (o.get("event"), o.get("command")) not in wired]
    if stale:
        merged, warns = unmerge_settings(
            merged, [{**o, "previous": None} for o in stale], hooks_created=False
        )
        rep.warnings += warns
        old_hooks = [o for o in old_hooks if o not in stale]
        rep.removed += [f"hook {o.get('event')}" for o in stale]
    auto_added = bool(manifest.get("auto_compact_added"))
    if "autoCompactWindow" not in merged:
        merged["autoCompactWindow"] = AUTO_COMPACT
        auto_added = True
    settings_created = bool(manifest.get("settings_created")) or not settings_p.exists()
    if merged != settings or not settings_p.exists():
        writes[settings_p] = _dump(merged, _style_of(settings_p))
        created_dirs.update(str(d.relative_to(root)) for d in _missing_dirs(root, settings_p))

    gi = dict(manifest.get("gitignore") or {"lines": [], "created": False})
    gi_p = root / ".gitignore"
    gi_text = _read_text(gi_p)
    have = set(gi_text.splitlines())
    want = [ln for ln in ignore_lines(root) if ln not in have and not _ignored(root, ln)]
    if want:
        if not gi_p.exists():
            gi["created"] = True
        add = [IGNORE_COMMENT, *want] if IGNORE_COMMENT not in have else want
        nl = "\r\n" if "\r\n" in gi_text else "\n"
        sep = "" if not gi_text or gi_text.endswith("\n") else nl
        tail = sep + nl.join(add) + nl
        writes[gi_p] = _text_bytes(gi_text + tail)
        gi["lines"] = list(gi.get("lines") or []) + add
        gi["appended"] = list(gi.get("appended") or []) + [tail]

    if rep.errors:
        rep.changed = False
        return rep

    if adopt:
        # hooks already wired exactly as this source wires them become ours; the event list is the
        # project's, so uninstall leaves it (created_event False)
        recorded = {
            (o.get("event"), o.get("matcher"), o.get("command")) for o in old_hooks + changes
        }
        for event, matcher, _t, cmd, _m in hook_specs(enable_var, session_log):
            key = (event, matcher, cmd)
            if key not in recorded and holds(settings, event, cmd, matcher):
                old_hooks.append(
                    {
                        "event": event,
                        "matcher": matcher,
                        "command": cmd,
                        "previous": None,
                        "created_event": False,
                    }
                )
                recorded.add(key)
                adopted.append(f"hook {event}" + (f" ({matcher})" if matcher else ""))
    new_manifest = {
        "version": 1,
        "source": src_info,
        "files": dict(sorted(files.items())),
        "created_dirs": sorted(created_dirs),
        "hooks": old_hooks + changes,
        "settings_created": settings_created,
        "hooks_created": bool(manifest.get("hooks_created", "hooks" not in settings))
        if manifest
        else "hooks" not in settings,
        "auto_compact_added": auto_added,
        "gitignore": gi,
    }

    def _rest(m: dict) -> dict:
        return {k: v for k, v in m.items() if k != "source"}

    if (
        isinstance(manifest.get("source"), dict)
        and not writes
        and not removes
        and _rest(new_manifest) == _rest(manifest)
    ):
        # nothing installed changes (the source commit differs only outside the payload, e.g. in
        # README): the record keeps the commit it names, which describes these very bytes
        new_manifest["source"] = manifest["source"]
    if new_manifest != manifest:
        # the record first: a crash after it leaves nothing unrecorded (uninstall finds less)
        writes = {manifest_p: _dump(new_manifest), **writes}
    rep.adopted = adopted
    rep.dry_run = dry_run
    for p, data in writes.items():
        if not dry_run:
            _write(p, data)
        rep.added.append(str(p.relative_to(root)))
    for p in removes:
        if not dry_run:
            p.unlink()
        rep.removed.append(str(p.relative_to(root)))
    if removes and not dry_run:
        _prune_after(root, removes, created_dirs)
    rep.changed = bool(writes or removes)
    if dry_run:
        return rep
    rep.notes.append(
        "Next step (in the target project, per person): python3 tools/memlayer/memory.py on · "
        "python3 tools/memlayer/memory.py index · for semantic search: Ollama + bge-m3 "
        "(optional; memory.py profile shows what is active). "
        "Extra document folder: .claude/memlayer.json → extra_sources."
    )
    return rep


# ---------------------------------------------------------------- uninstall
def uninstall(target: Path) -> Report:
    rep = Report()
    root = target.resolve()
    manifest_p = root / MANIFEST_REL
    if not manifest_p.is_file():
        rep.errors.append(
            f"{MANIFEST_REL} not found: this project has no install record; nothing was touched."
        )
        return rep
    manifest, err = _read_json(manifest_p)
    if manifest is None:
        rep.errors.append(err)
        return rep
    settings_p = root / SETTINGS_REL
    settings, err = _read_json(settings_p)
    if settings is None:
        rep.errors.append(err)
        return rep
    why = shape_error(settings)
    for rel in (SETTINGS_REL, MANIFEST_REL, Path(".gitignore")):
        why = why or _link_error(root, rel)
    if why:
        rep.errors.append(why if "nothing was written" in why else f"{why}; nothing was written.")
        return rep

    original = json.loads(json.dumps(settings))
    settings, warns = unmerge_settings(
        settings, list(manifest.get("hooks") or []), bool(manifest.get("hooks_created", True))
    )
    rep.warnings += warns
    if manifest.get("auto_compact_added"):
        if settings.get("autoCompactWindow") == AUTO_COMPACT:
            settings.pop("autoCompactWindow")
        elif "autoCompactWindow" in settings:
            rep.warnings.append("autoCompactWindow was changed by hand; kept.")
    if settings_p.exists():
        if not settings and manifest.get("settings_created"):
            settings_p.unlink()
        elif settings != original:
            _write(settings_p, _dump(settings, _style_of(settings_p)))

    for rel, sha in (manifest.get("files") or {}).items():
        p = root / rel
        if not _inside(root, p.parent) or p.is_symlink():
            rep.warnings.append(
                f"{rel}: the path leads outside the project or is a link; left as it is."
            )
            continue
        cur = _file_sha(p)
        if cur is None:
            continue
        if cur != sha:
            rep.warnings.append(f"{rel}: changed since the install; kept.")
            continue
        p.unlink()
        rep.added.append(rel)
    code = root / CODE_DIR_REL
    pyc = code / "__pycache__"
    if pyc.is_dir() and not pyc.is_symlink():
        stems = {Path(f).stem for f in CODE_FILES}
        for f in pyc.iterdir():
            if f.is_file() and f.suffix == ".pyc" and f.name.split(".")[0] in stems:
                f.unlink()

    local = root / ".claude" / "settings.local.json"
    try:
        if not local.is_symlink() and activation.remove(local):
            rep.notes.append(
                "The memory switch and the status line were removed from the personal settings "
                "(settings.local.json)."
            )
    except (OSError, ValueError) as e:
        rep.warnings.append(
            f".claude/settings.local.json could not be read ({type(e).__name__}); remove the "
            "memory switch by hand."
        )
    switch = root / common.DATA_ROOT / "enabled"
    if switch.is_file() and not switch.is_symlink() and _inside(root, switch.parent):
        switch.unlink()  # the switch, not data: a hook left behind stays off

    gi = manifest.get("gitignore") or {}
    gi_p = root / ".gitignore"
    if gi.get("lines") and gi_p.is_file():
        text = _read_text(gi_p)
        keep = {".claude/settings.local.json"} if local.exists() else set()
        stripped = text
        for tail in reversed(list(gi.get("appended") or [])):
            if not keep and stripped.endswith(tail):
                stripped = stripped[: len(stripped) - len(tail)]
            else:
                stripped = None
                break
        if stripped is None or not gi.get("appended"):
            # lines moved or a kept line: take ours out line by line, line endings as they are
            gone = set(gi["lines"]) - keep
            stripped = "".join(
                ln for ln in text.splitlines(keepends=True) if ln.rstrip("\r\n") not in gone
            )
        if not stripped and gi.get("created"):
            gi_p.unlink()
        elif stripped != text:
            _write(gi_p, _text_bytes(stripped))
    manifest_p.unlink()
    dirs = sorted(
        set(manifest.get("created_dirs") or []) | {str(CODE_DIR_REL / "__pycache__")},
        key=lambda d: -len(Path(d).parts),
    )
    for d in dirs:
        p = root / d
        if p.is_dir() and not p.is_symlink() and _inside(root, p) and not any(p.iterdir()):
            p.rmdir()
    data = root / common.DATA_ROOT
    if data.exists():
        rep.notes.append(
            f"Memory data was not deleted: {data} (delete it by hand if you do not need it)."
        )
    rep.changed = True
    return rep


# ---------------------------------------------------------------- CLI
def main(
    cmd: str, target: Path, force: bool = False, adopt: bool = False, dry_run: bool = False
) -> int:
    rep = (
        install(target, force=force, adopt=adopt, dry_run=dry_run)
        if cmd == "install"
        else uninstall(target)
    )
    for e in rep.errors:
        print(f"ERROR: {e}")
    if rep.errors:
        return 1
    verb = "installed" if cmd == "install" else "removed"
    if rep.dry_run:
        print(f"Dry run (--dry-run): nothing was written. To be written ({len(rep.added)}):")
        for a in rep.added:
            print(f"  ~ {a}")
        for a in rep.adopted:
            print(f"  = to be adopted: {a}")
        for a in rep.removed:
            print(f"  - to be removed (not part of this install): {a}")
        for w in rep.warnings:
            print(f"Warning: {w}")
        return 3 if rep.skipped else 0
    if rep.skipped:
        print(
            f"Install INCOMPLETE: {len(rep.skipped)} file(s) changed locally and were not written; "
            "the modules may be left at mixed versions (--force writes them)."
        )
    elif not rep.changed:
        print(f"No change: the memory layer is already installed and up to date in {target}.")
    else:
        print(f"Memory layer {verb}: {target}")
        for a in rep.added:
            print(f"  {'+' if cmd == 'install' else '-'} {a}")
        if cmd == "install":
            for a in rep.removed:
                print(f"  - {a} (not part of this install)")
    for a in rep.adopted:
        print(f"  = adopted: {a}")
    for w in rep.warnings:
        print(f"Warning: {w}")
    for n in rep.notes:
        print(n)
    return 3 if rep.skipped else 0
