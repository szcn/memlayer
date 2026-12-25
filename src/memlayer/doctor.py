"""Health check of a Memlayer install: why the layer can or cannot run here, and what kind of
fix each gap is.

    python3 tools/memlayer/doctor.py            # short list, exit 1 when a required check fails
    python3 tools/memlayer/doctor.py --json     # machine readable
    python3 tools/memlayer/doctor.py --hook     # SessionStart use: silent when nothing is missing

Reads, never writes: no directory is created, no index is opened for writing, no setting is
changed. The only network use is short requests on the loopback address: the model list of the
local embedding runtime and the health check of a running reranker helper. Standard library only;
runs on Python 3.9.

Fix kinds say what may happen without asking the person:

* ``automatic`` — inside the project, nothing installed (turn the switch on, build the index);
* ``ask``       — needs a tool or a download from outside (Python, SQLite, a model): ask first;
* ``person``    — only the person can do it (repair a hand-edited file, decide an opt-out).

A check that cannot be evaluated reports ``ok = None`` ("not checked"), never ``True``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sqlite3
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

if not __package__:  # run by path: this folder is the package, whatever it is called
    import importlib.util as _ilu

    _here = Path(__file__).resolve().parent
    # the script's folder leaves sys.path: profile.py, compression.py … never shadow the stdlib
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _here]
    _spec = _ilu.spec_from_file_location(
        "memlayer", _here / "__init__.py", submodule_search_locations=[str(_here)]
    )
    _pkg = _ilu.module_from_spec(_spec)
    sys.modules["memlayer"] = _pkg
    _spec.loader.exec_module(_pkg)
    __package__ = "memlayer"

from . import activation, common, installer, memory, profile  # noqa: E402

REPORT_VERSION = 1
MIN_PYTHON = (3, 9)
RUNTIME_TAGS_URL = "http://127.0.0.1:11434/api/tags"
RUNTIME_TIMEOUT_S = 2.0

FIX_AUTO = "automatic"
FIX_ASK = "ask"
FIX_PERSON = "person"

# names an index file may use for its record table and its key/value table
_RECORD_TABLES = ("records",)
_VECTOR_COLUMNS = {"records": "vector"}
_META_SHAPES = (("meta", "key", "value"),)
RETRIEVAL_CHECKS = ("retrieval_profile", "fallback", "reranker")


@dataclass
class Check:
    id: str
    title: str
    ok: bool | None  # None: not checked, or not applicable (see ``state``)
    required: bool
    detail: str
    fix: str = ""  # FIX_* when something is missing and a fix is known
    hint: str = ""  # the command or the step
    state: str = ""  # e.g. "on", "opted_out", "never_set", "not_checked"
    # feature rows only: what the setting says, and where that comes from. Whether the feature
    # can actually work is ``ok``; the two are separate on purpose (on, but cannot run).
    setting: str = ""  # "on" | "off"
    source: str = ""  # "environment" | "profile" | "default"


@dataclass
class Probe:
    """What the checks read from the machine; replaced in tests."""

    env: Mapping[str, str] = field(default_factory=lambda: os.environ)
    python_version: tuple = field(default_factory=lambda: tuple(sys.version_info[:3]))
    fts5: Callable[[], tuple] = field(default=lambda: probe_fts5())
    runtime_models: Callable[[], list | None] = field(default=lambda: probe_runtime_models())
    which: Callable[[str], str | None] = field(default=lambda name: shutil.which(name))


# ---------------------------------------------------------------- probes
def probe_fts5() -> tuple:
    """(ok, detail): a real unicode61 table and a real trigram table, written and queried in a
    private in-memory database. A version number is not trusted."""
    try:
        c = sqlite3.connect(":memory:")
        try:
            c.execute("CREATE VIRTUAL TABLE w USING fts5(t, tokenize='unicode61')")
            c.execute("CREATE VIRTUAL TABLE p USING fts5(t, tokenize='trigram')")
            for table in ("w", "p"):
                c.execute(f"INSERT INTO {table}(t) VALUES (?)", ("önbellek süresi E4012",))
            words = c.execute("SELECT count(*) FROM w WHERE w MATCH ?", ("önbellek",)).fetchone()[0]
            parts = c.execute("SELECT count(*) FROM p WHERE p MATCH ?", ('"bell"',)).fetchone()[0]
        finally:
            c.close()
    except sqlite3.Error as e:
        return False, f"SQLite {sqlite3.sqlite_version}: {type(e).__name__}: {e}"
    if words != 1 or parts != 1:
        return False, f"SQLite {sqlite3.sqlite_version}: probe query found nothing"
    return True, f"SQLite {sqlite3.sqlite_version}: unicode61 and trigram work"


def probe_runtime_models() -> list | None:
    """Model names the local embedding runtime lists (tag stripped); None when it does not
    answer."""
    try:
        with common.open_local(RUNTIME_TAGS_URL, RUNTIME_TIMEOUT_S) as r:
            data = json.load(r)
    except Exception:  # noqa: BLE001 — unreachable is a result, not an error
        return None
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        return []
    return sorted({str(m.get("name", "")).split(":")[0] for m in models if isinstance(m, dict)})


def _read_json(p: Path) -> tuple:
    """(dict, error text). A missing file is ({}, "")."""
    try:
        text = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}, ""
    except OSError as e:
        return {}, f"cannot be read ({type(e).__name__})"
    try:
        d = json.loads(text or "{}")
    except ValueError:
        return {}, "is not valid JSON"
    return (d, "") if isinstance(d, dict) else ({}, "is not a JSON object")


def index_facts(db: Path) -> dict:
    """What a read-only look at an index file says. Never creates or changes the file."""
    out: dict = {"exists": db.is_file()}
    if not out["exists"]:
        return out
    try:
        c = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=1)
    except sqlite3.Error as e:
        out["error"] = type(e).__name__
        return out
    try:
        out["version"] = c.execute("PRAGMA user_version").fetchone()[0]
        tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        table = next((t for t in _RECORD_TABLES if t in tables), None)
        out["record_table"] = table
        if table:
            col = _VECTOR_COLUMNS[table]
            n, missing = c.execute(f"SELECT count(*), sum({col} IS NULL) FROM {table}").fetchone()
            out["records"], out["without_vector"] = n, int(missing or 0)
        for name, k, v in _META_SHAPES:
            if name in tables:
                try:
                    row = c.execute(f"SELECT {v} FROM {name} WHERE {k}='model'").fetchone()
                except sqlite3.Error:
                    continue
                out["model"] = row[0] if row else None
                break
    except sqlite3.Error as e:
        out["error"] = type(e).__name__
    finally:
        c.close()
    return out


# ---------------------------------------------------------------- checks
def _python(probe: Probe) -> Check:
    v = probe.python_version
    ok = tuple(v[:2]) >= MIN_PYTHON
    return Check(
        "python",
        "Python",
        ok,
        True,
        ".".join(str(x) for x in v) + ("" if ok else f" (needs {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+)"),
        "" if ok else FIX_ASK,
        ""
        if ok
        else "reinstall the plugin: its bundled runtime is used when it is there"
        if common.plugin_mode()
        else "install a newer python3; the hooks run on the machine's python3",
    )


def _sqlite(probe: Probe) -> Check:
    ok, detail = probe.fts5()
    return Check(
        "sqlite_fts5",
        "SQLite FTS5 (unicode61 + trigram)",
        bool(ok),
        True,
        detail,
        "" if ok else FIX_ASK,
        ""
        if ok
        else "reinstall the plugin: its bundled runtime carries a SQLite that can"
        if common.plugin_mode()
        else "a python3 built with SQLite 3.34+ and FTS5 is needed",
    )


def _profile() -> Check:
    err = profile.config_error()
    path = profile.config_path()
    return Check(
        "profile",
        "Project profile",
        not err,
        True,
        err or (str(path) if path.is_file() else f"defaults (no file at {path})"),
        "" if not err else FIX_PERSON,
        "" if not err else "repair the profile file; hooks do nothing while it is broken",
    )


def _switch(probe: Probe, data: Path, local: dict) -> Check:
    names = dict.fromkeys((profile.enable_var(), *activation.SWITCH_VARS))
    proc = next((probe.env.get(k, "").strip() for k in names if probe.env.get(k, "").strip()), "")
    env = local.get("env") if isinstance(local.get("env"), dict) else {}
    saved = next((str(env[k]).strip() for k in names if str(env.get(k, "")).strip()), "")
    switch_path = common.switch_file()
    marker = activation.opt_out_marker(switch_path).is_file()
    switch = switch_path.is_file()
    value = proc or saved
    if value == "1" or (not value and switch):
        where = "environment" if proc else "personal settings" if saved else "switch file"
        return Check("switch", "Memory switch", True, True, f"on ({where})", state="on")
    if value or marker:
        why = "set to off" if value else "opt-out marker present"
        return Check(
            "switch",
            "Memory switch",
            None,
            True,
            f"turned off on purpose ({why}); not turned on again unasked",
            FIX_PERSON,
            "memory.py on, when the person asks for it",
            "opted_out",
        )
    return Check(
        "switch",
        "Memory switch",
        False,
        True,
        "never turned on for this person",
        FIX_AUTO,
        "memory.py on",
        "never_set",
    )


def _data_dir(data: Path) -> Check:
    if not data.is_dir():
        return Check(
            "data_dir",
            "Data directory",
            False,
            True,
            f"missing: {data}",
            FIX_AUTO,
            "memory.py on",
        )
    open_to_others = bool(data.stat().st_mode & 0o077)
    return Check(
        "data_dir",
        "Data directory",
        not open_to_others,
        True,
        f"{data}" + (" (readable by other users)" if open_to_others else ""),
        FIX_AUTO if open_to_others else "",
        "memory.py on (sets owner-only access)" if open_to_others else "",
    )


def _index(check_id: str, title: str, db: Path, required: bool, model: str) -> Check:
    f = index_facts(db)
    hint = "memory.py index"
    if not f["exists"]:
        return Check(check_id, title, False, required, f"missing: {db}", FIX_AUTO, hint)
    if f.get("error"):
        return Check(
            check_id, title, False, required, f"cannot be opened ({f['error']})", FIX_AUTO, hint
        )
    if not f.get("record_table"):
        return Check(check_id, title, False, required, "empty (no record table)", FIX_AUTO, hint)
    if f.get("version") != memory.INDEX_VERSION:
        detail = (
            f"another index version (file {f.get('version')}, code {memory.INDEX_VERSION}); "
            "rebuilt by index"
        )
        return Check(check_id, title, False, required, detail, FIX_AUTO, hint)
    detail = f"{f['records']} record(s), {f['without_vector']} without vector"
    held = f.get("model")
    if held and held != model:
        # usable for word search; meaning search is off until the index adopts the setting
        detail += f"; vectors belong to {held}, setting is {model}: meaning search off until index"
    elif held:
        detail += f"; model {held}"
    return Check(check_id, title, True, required, detail)


def _statusline(local: dict) -> Check:
    line = local.get("statusLine")
    cmd = line.get("command") if isinstance(line, dict) else None
    if not cmd:
        return Check(
            "statusline",
            "Status line",
            False,
            False,
            "not set",
            FIX_AUTO,
            "memory.py on",
        )
    if cmd == activation.status_command():
        return Check("statusline", "Status line", True, False, "set to the memory status line")
    return Check(
        "statusline",
        "Status line",
        None,
        False,
        "the person has a status line of their own; left alone",
        state="own",
    )


def _hooks(probe: Probe, root: Path) -> Check:
    settings, err = _read_json(root / installer.SETTINGS_REL)
    if err:
        return Check(
            "hooks",
            "Hooks",
            False,
            True,
            f"{installer.SETTINGS_REL} {err}",
            FIX_PERSON,
            "repair the settings file",
        )
    new = 0
    events = settings.get("hooks") if isinstance(settings.get("hooks"), dict) else {}
    for event, entries in events.items():
        for entry in entries if isinstance(entries, list) else []:
            for h in entry.get("hooks", []) if isinstance(entry, dict) else []:
                cmd = str(h.get("command", "")) if isinstance(h, dict) else ""
                if installer.own_command(cmd, event):
                    new += 1
    if new:
        return Check("hooks", "Hooks", True, True, f"{new} project hook(s) wired", state="classic")
    return Check(
        "hooks",
        "Hooks",
        False,
        True,
        "no memory hook is wired in the project settings",
        FIX_AUTO,
        "install <project>",
        "none",
    )


def _runtime(probe: Probe, models_needed: list) -> list:
    if profile.setting("EMBED").lower() == "off":
        off = "meaning search is turned off by setting"
        return [
            Check("embed_runtime", "Embedding runtime", None, False, off, state="off"),
            Check("embed_model", "Embedding model", None, False, off, state="off"),
        ]
    have = probe.runtime_models()
    if have is None:
        return [
            Check(
                "embed_runtime",
                "Embedding runtime",
                False,
                False,
                "not reachable on the loopback address; word search works without it",
                FIX_ASK,
                "install and start the local runtime (optional)",
            ),
            Check(
                "embed_model",
                "Embedding model",
                None,
                False,
                "not checked: the runtime does not answer",
                state="not_checked",
            ),
        ]
    wanted = list(dict.fromkeys(m.split(":")[0] for m in models_needed))
    missing = [m for m in wanted if m not in have]
    return [
        Check("embed_runtime", "Embedding runtime", True, False, f"answers, {len(have)} model(s)"),
        Check(
            "embed_model",
            "Embedding model",
            not missing,
            False,
            "installed: " + ", ".join(wanted) if not missing else "missing: " + ", ".join(missing),
            "" if not missing else FIX_ASK,
            "" if not missing else "; ".join(f"ollama pull {m}" for m in missing),
        ),
    ]


# ---------------------------------------------------------------- features
FEATURE_TITLES = {
    "board": "Session board",
    "session_names": "Session names",
    "progress_notes": "Progress notes",
    "session_log": "Session log",
    "observation": "Observations",
    "reflection": "Reflection",
    "context_recovery": "Context recovery",
    "shared_memory": "Shared memory",
    "change_notification": "Change notification",
    "output_compression": "Output compression",
}
_MODEL_FEATURES = ("observation", "reflection")
_FAILURE_KEYS = ("observe_failures",)  # state.json


def _observe_failures(data: Path) -> int:
    """The highest count of observer calls that failed in a row, over the sessions' state files.
    Read directly: ``common.read_state`` would create the session's folder."""
    worst = 0
    for pattern in (common.DATA_FILES["state"].replace("{s}", "*"),):
        for f in data.glob(pattern):
            st, _ = _read_json(f)
            for key in _FAILURE_KEYS:
                with contextlib.suppress(TypeError, ValueError):
                    worst = max(worst, int(st.get(key) or 0))
    return worst


def _hook_events(root: Path) -> set:
    """Events for which one of our hook commands is wired: in the project settings, or — when
    the plugin is the executor — in the plugin's own hooks.json."""
    if common.plugin_mode() and not _classic_beside_plugin(root):
        return _plugin_hook_events(_plugin_root())[0]
    settings, _ = _read_json(root / installer.SETTINGS_REL)
    events = settings.get("hooks") if isinstance(settings.get("hooks"), dict) else {}
    out = set()
    for event, entries in events.items():
        for entry in entries if isinstance(entries, list) else []:
            for h in entry.get("hooks", []) if isinstance(entry, dict) else []:
                cmd = str(h.get("command", "")) if isinstance(h, dict) else ""
                if installer.own_command(cmd, event):
                    out.add((event, installer.SESSION_LOG_FILE in cmd))
    return out


def _needs_hook(wired: set, hooks: Check, *events: str) -> tuple:
    """(ok, detail) of a feature that runs inside hooks of ``events``."""
    missing = [e for e in events if (e, False) not in wired]
    if missing:
        return False, "no hook wired for " + ", ".join(missing)
    return True, "hook wired (" + ", ".join(events) + ")"


def _feature_works(name: str, probe: Probe, root: Path, data: Path, hooks: Check) -> tuple:
    """(ok, detail, fix, hint) for a feature that is on: can it actually run here?"""
    wired = _hook_events(root)
    if name in _MODEL_FEATURES:
        binary = profile.setting("CLAUDE_BIN") or "claude"
        if not probe.which(binary):
            return (
                False,
                f"'{binary}' was not found on PATH: the model cannot be called",
                FIX_ASK,
                "install Claude Code, or name the binary with MEMLAYER_CLAUDE_BIN",
            )
        ok, detail = _needs_hook(wired, hooks, "Stop")
        if ok is False:
            return False, detail, FIX_AUTO, "install <project>"
        failed = _observe_failures(data) if name == "observation" else 0
        if failed:
            return (
                False,
                f"the last {failed} observer call(s) of a session failed (signed out, no quota or "
                "no network); see that session's observer.log",
                FIX_PERSON,
                "run 'claude' once and sign in",
            )
        return ok, f"'{binary}' found; sign-in is not checked (that needs a model call)", "", ""
    if name == "board":
        p = common.board_path()
        return (p is not None, f"{p}" if p else "no board file is set for this profile", "", "")
    if name == "session_names":
        p = common.identity_dir()
        return (p is not None, f"{p}" if p else "no place for name mappings is set", "", "")
    if name == "progress_notes":
        p = common.progress_dir()
        return (p is not None, f"{p}" if p else "no place for progress notes is set", "", "")
    if name == "session_log":
        if any(is_log for _event, is_log in wired):
            return True, "session log hook wired", "", ""
        return False, "no session log hook is wired", FIX_AUTO, "install <project>"
    events = {
        "context_recovery": ("SessionStart",),
        "shared_memory": ("UserPromptSubmit",),
        "change_notification": ("UserPromptSubmit",),
        "output_compression": ("PostToolUse",),
    }[name]
    ok, detail = _needs_hook(wired, hooks, *events)
    if ok is False:
        return False, detail, FIX_AUTO, "install <project>"
    needs_index = name in ("shared_memory", "change_notification")
    if needs_index and not index_facts(data / f"{memory.MAIN}.db").get("record_table"):
        return False, "the search index is missing or empty", FIX_AUTO, "memory.py index"
    return ok, detail, "", ""


def _features(probe: Probe, root: Path, data: Path, hooks: Check) -> list:
    """One row per feature: the setting and its source, and separately whether it can run."""
    out = []
    for name in getattr(profile, "FEATURES", ()):
        on = profile.feature(name)
        source = profile.feature_source(name)
        title = FEATURE_TITLES.get(name, name)
        if not on:
            out.append(
                Check(
                    f"feature_{name}",
                    title,
                    None,
                    False,
                    f"turned off ({source})",
                    state="off",
                    setting="off",
                    source=source,
                )
            )
            continue
        try:
            ok, detail, fix, hint = _feature_works(name, probe, root, data, hooks)
        except Exception as e:  # noqa: BLE001 — a check that breaks is "not checked", never "ok"
            ok, detail, fix, hint = None, f"not checked ({type(e).__name__})", "", ""
        out.append(
            Check(
                f"feature_{name}",
                title,
                ok,
                False,
                detail,
                fix if ok is False else "",
                hint if ok is False else "",
                "works" if ok else "cannot_run" if ok is False else "not_checked",
                "on",
                source,
            )
        )
    return out


# ---------------------------------------------------------------- retrieval profile
def _retrieval() -> list:
    """Preferred profile, active profile and the reason for a fallback, each on its own row; and
    the reranker. Read with ``retrieval.status(readonly=True)``: no checksum is computed, no
    note or folder is written, no helper is started."""
    from . import reranker, retrieval

    st = retrieval.status(readonly=True)
    want, source, act, why = (
        st["preferred"],
        st["preferred_source"],
        st["active"],
        st["fallback_reason"],
    )
    emb_ok = st["embedding"]["ok"] is not False
    rep = st["reranker"]
    get = "memory.py reranker plan shows source, size and licence; reranker download --yes gets it"
    rr_ok, rr_detail, rr_hint = None, "", ""
    if want == retrieval.ADVANCED:
        s = rep["state"]
        binary = rep["runtime"]
        if s == reranker.READY:
            rr_ok, rr_detail = True, f"{rep['artefact']}, helper running; runtime {binary}"
        elif s in (reranker.STOPPED, reranker.WARMING):
            # installed and verified; a helper that is not running is how it rests between uses
            rr_ok, rr_detail = True, f"{rep['artefact']}, verified; runtime {binary}; {s}"
        elif s == reranker.NOT_CHECKED:
            rr_detail = (
                "model file present with the pinned size; its checksum is not verified yet "
                "(memory.py reranker status verifies it)"
            )
        elif s == reranker.RUNTIME_MISSING:
            rr_ok, rr_detail = False, f"{reranker.RUNTIME} (llama.cpp) was not found"
            rr_hint = "install llama.cpp, or name the binary with MEMLAYER_RERANKER_BIN"
        elif s == reranker.MODEL_MISSING:
            rr_ok, rr_detail, rr_hint = False, f"model file missing ({rep['model']})", get
        elif s == reranker.MODEL_WRONG:
            rr_ok, rr_detail, rr_hint = False, s, get
        else:  # failed to start, lately
            rr_ok, rr_detail = False, s
            rr_hint = "memory.py reranker probe shows why; it is tried again by itself later"
    resting = want == retrieval.ADVANCED and emb_ok and rr_ok is True and act != want
    if resting:  # nothing is missing: the first Advanced search starts the helper
        act, why = want, ""
    unknown = want == retrieval.ADVANCED and emb_ok and rr_ok is None
    said = f"preferred {want} ({source}), active {act}"
    if want == retrieval.ADVANCED and act == want:
        said += f", rerank mode {st.get('rerank_mode') or retrieval.rerank_mode()}"
        if resting:
            said += "; the helper starts with the first search"
    profile_row = Check(
        "retrieval_profile",
        "Retrieval profile",
        None if unknown else act == want,
        False,
        said + (" (not checked: the reranker model is unverified)" if unknown else ""),
        state="not_checked" if unknown else act,
    )
    if not why:
        fallback = Check("fallback", "Fallback reason", True, False, "none: no fallback")
    elif unknown:
        fallback = Check("fallback", "Fallback reason", None, False, why, state="not_checked")
    else:
        model = st["embedding"]["model"]
        hint = (
            rr_hint
            if emb_ok
            else f"start the embedding runtime; if the model is missing: ollama pull {model}"
        )
        fallback = Check(
            "fallback", "Fallback reason", False, False, why, FIX_ASK, hint, "fallback"
        )
    if want != retrieval.ADVANCED:
        reranker_row = Check(
            "reranker",
            "Reranker runtime and model",
            None,
            False,
            f"not used by the {want} profile",
            state="not_used",
        )
    else:
        reranker_row = Check(
            "reranker",
            "Reranker runtime and model",
            rr_ok,
            False,
            rr_detail,
            FIX_ASK if rr_ok is False else "",
            rr_hint,
            "ready" if rr_ok else "not_checked" if rr_ok is None else "missing",
        )
    return [profile_row, fallback, reranker_row]


# ---------------------------------------------------------------- the Claude Code plugin
# what a classic install's command is called when the plugin is the one running
_PLUGIN_WORDS = (
    ("memory.py on, when the person asks for it", "/memlayer:enable, when the person asks for it"),
    ("memory.py on (sets owner-only access)", "/memlayer:enable (sets owner-only access)"),
    ("memory.py on", "/memlayer:enable"),
    ("memory.py index", "/memlayer:reindex"),
    ("install <project>", "reinstall the plugin (/plugin install memlayer@szcn)"),
    ("memory.py reranker", "memlayer reranker"),
)


def _plugin_root() -> Path | None:
    v = os.environ.get("MEMLAYER_PLUGIN_ROOT", "").strip()
    return Path(v) if v else None


def _plugin_hook_events(plugin_root: Path | None) -> tuple:
    """((event, is the session log) of every hook the plugin's hooks.json sends to its own
    launcher, why the file cannot be used)."""
    if plugin_root is None:
        return set(), "the plugin's folder is not known (MEMLAYER_PLUGIN_ROOT is not set)"
    path = plugin_root / "hooks" / "hooks.json"
    if not path.is_file():
        return set(), f"{path} is missing"
    data, err = _read_json(path)
    if err:
        return set(), f"{path} {err}"
    events = data.get("hooks") if isinstance(data.get("hooks"), dict) else {}
    out = set()
    for event, entries in events.items():
        for entry in entries if isinstance(entries, list) else []:
            for h in entry.get("hooks", []) if isinstance(entry, dict) else []:
                if not isinstance(h, dict):
                    continue
                args = h.get("args") if isinstance(h.get("args"), list) else []
                if not str(h.get("command", "")).endswith("/bin/memlayer") or not args:
                    continue
                if args[0] == "hook" and args[1:2] == [event]:
                    out.add((event, False))
                elif args[0] == "hook-log":
                    out.add((event, True))
    return out, ""


def _plugin_hooks(probe: Probe, root: Path) -> Check:
    """Hooks when the plugin's launcher runs this: they come from the plugin, not from a
    settings file. Beside a classic install the plugin stays silent, so that one is checked."""
    from . import plugin

    classic = plugin.classic_install(root)
    if classic:
        c = _hooks(probe, root)
        if c.state == "none":
            return Check(
                "hooks",
                "Hooks",
                False,
                True,
                f"the project carries a classic install ({classic}) whose hooks are not wired, "
                "and the plugin stays silent beside a classic install: nothing records here",
                FIX_ASK,
                "wire the classic hooks again (install <project>), or remove the classic copy "
                "(uninstall <project>) so that the plugin runs",
                "nobody",
            )
        if c.ok:
            c.detail += "; the plugin's own hooks stay silent in this project (one executor)"
        return c
    wired, err = _plugin_hook_events(_plugin_root())
    if err:
        return Check(
            "hooks", "Hooks", False, True, err, FIX_PERSON, "reinstall the plugin", "plugin_broken"
        )
    missing = [e for e in plugin.HOOK_EVENTS if (e, False) not in wired]
    if missing:
        return Check(
            "hooks",
            "Hooks",
            False,
            True,
            "the plugin's hooks.json has no hook for " + ", ".join(missing),
            FIX_PERSON,
            "reinstall the plugin",
            "plugin_broken",
        )
    launcher = _plugin_root() / "bin" / "memlayer"
    if not os.access(launcher, os.X_OK):
        return Check(
            "hooks",
            "Hooks",
            False,
            True,
            f"the launcher {launcher} is missing or cannot be executed",
            FIX_PERSON,
            "reinstall the plugin",
            "plugin_broken",
        )
    return Check(
        "hooks",
        "Hooks",
        True,
        True,
        f"{len(wired)} hook(s) come from the plugin (hooks/hooks.json); no settings file is "
        "involved. Claude Code runs them while the plugin is enabled",
        state="plugin",
    )


def _plugin_switch() -> Check:
    """On by default in a project; off where the person said so. No settings file is read."""
    from . import plugin

    on, why = plugin.enabled_why()
    if on:
        return Check("switch", "Memory switch", True, True, f"on: {why}", state="on")
    if "on purpose" in why or "by the environment" in why:
        return Check(
            "switch",
            "Memory switch",
            None,
            True,
            f"{why}; not turned on again unasked",
            FIX_PERSON,
            "/memlayer:enable, when the person asks for it",
            "opted_out",
        )
    if os.environ.get("MEMLAYER_PLUGIN_AUTO") != "1":
        return Check(
            "switch", "Memory switch", None, True, why, FIX_PERSON, "/memlayer:enable", "off"
        )
    return Check("switch", "Memory switch", False, True, why, FIX_AUTO, "/memlayer:enable", "off")


def _executor(root: Path) -> list:
    """Who runs the hooks in this project, and (for the plugin) on which runtime."""
    if not common.plugin_mode():
        return [
            Check(
                "executor",
                "Executor",
                True,
                False,
                f"classic install ({installer.CODE_DIR_REL.as_posix()} in the project)",
                state="classic",
            )
        ]
    from . import plugin

    classic = plugin.classic_install(root)
    rt = plugin.runtime()
    rows = [
        Check(
            "executor",
            "Executor",
            True,
            False,
            f"classic install ({classic}); this plugin's hooks stay silent here, its commands work"
            if classic
            else f"plugin {plugin.__version__} ({_plugin_root() or 'folder not known'})",
            state="classic" if classic else "plugin",
        )
    ]
    if rt["bundled"]:
        rows.append(
            Check(
                "runtime",
                "Runtime",
                True,
                False,
                f"bundled with the plugin: Python {rt['python']} ({rt['python_path']})",
                state="bundled",
            )
        )
    else:
        rows.append(
            Check(
                "runtime",
                "Runtime",
                False,
                False,
                f"the system's Python {rt['python']} ({rt['python_path']}): the plugin's bundled "
                "runtime is missing or is not for this platform",
                FIX_ASK,
                "reinstall the plugin; until then every check below is about the system's python3",
                "system",
            )
        )
    return rows


def _plugin_statusline() -> Check:
    return Check(
        "statusline",
        "Status line",
        None,
        False,
        "a Claude Code plugin cannot provide a status line (documented limit); the person's own "
        "status line is left alone. /memlayer:status shows the same state",
        state="not_available",
    )


def _plugin_words(checks: list) -> list:
    for c in checks:
        for old, new in _PLUGIN_WORDS:
            c.hint = c.hint.replace(old, new)
            c.detail = c.detail.replace(old, new)
    return checks


def _classic_beside_plugin(root: Path) -> bool:
    from . import plugin

    return bool(plugin.classic_install(root))


def run(probe: Probe | None = None) -> list:
    """Every check, in the order a person would fix them. Nothing is written."""
    probe = probe or Probe()
    root = common.main_root()
    data = common.data_dir()
    local, local_err = _read_json(activation.settings_path(root))
    by_plugin = common.plugin_mode() and not _classic_beside_plugin(root)
    checks = [*_executor(root), _python(probe), _sqlite(probe), _profile()]
    if local_err and not by_plugin:  # the plugin reads and writes no settings file
        checks.append(
            Check(
                "personal_settings",
                "Personal settings file",
                False,
                True,
                f"{activation.settings_path(root).name} {local_err}",
                FIX_PERSON,
                "repair the file; it is yours and is never rewritten while it is broken",
            )
        )
    hooks = _plugin_hooks(probe, root) if common.plugin_mode() else _hooks(probe, root)
    # beside a classic install that is the executor, its switch (per person) is the one that counts
    switch = _plugin_switch() if by_plugin else _switch(probe, data, local)
    checks += [switch, _data_dir(data), hooks]
    checks.append(
        _index(
            "index",
            "Search index (own records)",
            data / f"{memory.MAIN}.db",
            True,
            memory.embed_model(memory.MAIN),
        )
    )
    docs_db = data / f"{memory.DOCS}.db"
    needed = [memory.embed_model(memory.MAIN)]
    if docs_db.is_file() or common.extra_sources():
        needed.append(memory.embed_model(memory.DOCS))
        checks.append(
            _index(
                "documents_index",
                "Search index (documents)",
                docs_db,
                False,
                memory.embed_model(memory.DOCS),
            )
        )
    checks.append(_plugin_statusline() if by_plugin else _statusline(local))
    checks += _runtime(probe, needed)
    checks += _features(probe, root, data, hooks)
    checks += _retrieval()
    return _plugin_words(checks) if common.plugin_mode() else checks


# ---------------------------------------------------------------- output
def healthy(checks: list) -> bool:
    """No required check failed. An opt-out and a "not checked" are not failures."""
    return not any(c.required and c.ok is False for c in checks)


def report(checks: list) -> dict:
    return {
        "version": REPORT_VERSION,
        "ok": healthy(checks),
        "opted_out": any(c.id == "switch" and c.state == "opted_out" for c in checks),
        "checks": [asdict(c) for c in checks],
    }


def _mark(c: Check) -> str:
    if c.setting:  # a feature: the setting first, then whether it can run
        works = {True: "works", False: "CANNOT RUN", None: "not checked"}[c.ok]
        return f"{c.setting}, {c.source}" + ("" if c.setting == "off" else f"; {works}")
    if c.ok is True:
        return "ok"
    if c.ok is False:
        return "missing" if c.required else "optional"
    words = {
        "opted_out": "off",
        "own": "own",
        "off": "off",
        "not_used": "not used",
        "not_available": "not available",
    }
    return words.get(c.state, "not checked")


def human_text(checks: list) -> str:
    lines = []
    for c in checks:
        line = f"[{_mark(c)}] {c.title}: {c.detail}"
        if c.hint and c.ok is not True:
            line += f" -> {c.hint} ({c.fix})"
        lines.append(line)
    lines.append("Memory layer: ready." if healthy(checks) else "Memory layer: not ready.")
    return "\n".join(lines)


def hook_text(checks: list) -> str:
    """What a SessionStart hook passes on; "" when nothing required is missing or the person
    opted out."""
    if any(c.id == "switch" and c.state == "opted_out" for c in checks):
        return ""
    bad = [c for c in checks if c.required and c.ok is False]
    if not bad:
        return ""
    items = "; ".join(f"{c.title}: {c.detail} ({c.fix})" for c in bad)
    return f"Memlayer is not ready on this machine: {items}. Run the doctor for the steps."


def main(argv: list | None = None, probe: Probe | None = None) -> int:
    ap = argparse.ArgumentParser(prog="doctor", description="Check a Memlayer install.")
    ap.add_argument("--json", action="store_true", help="machine-readable report")
    ap.add_argument("--hook", action="store_true", help="silent unless a required check fails")
    x = ap.parse_args(argv)
    if common.is_observer():  # the observer's own process: say and do nothing
        return 0
    checks = run(probe)
    if x.hook:
        text = hook_text(checks)
        if text:
            print(text)
        return 0  # a hook never fails the session
    print(
        json.dumps(report(checks), ensure_ascii=False, indent=2) if x.json else human_text(checks)
    )
    return 0 if healthy(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
