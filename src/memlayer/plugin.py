#!/usr/bin/env python3
"""Entry point of the Claude Code plugin: ``bin/memlayer <command> …``, ``bin/memlayer hook
<Event>`` and ``bin/memlayer hook-log open|title|close`` (the session log).

The plugin's code lives in the plugin folder (``CLAUDE_PLUGIN_ROOT``, replaced on every update),
never in the project. Four places are kept apart:

    plugin root      this code and the bundled runtime; read-only, nothing is written there
    model cache      per user, outside the plugin (reranker.cache_dir): survives updates/uninstall
    project data     ``<project>/.memlayer/`` and ``<project>/.claude/memlayer.json``
    project identity the main checkout of the folder the session started in

A project is found from ``CLAUDE_PROJECT_DIR`` (hooks) or the working directory (commands):
the nearest folder upwards with ``.git``, ``.memlayer/`` or ``.claude/memlayer.json``; a Git
worktree is its main checkout; a folder with none of these is its own project. Memory is on in a
project by default and never where it was turned off (``disable``); it never turns itself on in
the home folder or ``/`` (there ``enable`` is the person's own step).

One executor only: where the hooks of a classic install (``tools/memlayer/hooks.py``) are wired in
the checkout's ``.claude/settings.json``, this plugin's hooks do nothing and ``status`` says so.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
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

from . import __version__, common, profile  # noqa: E402

PROJECT_SIGNS = (".git", ".memlayer", ".claude/memlayer.json")
CLASSIC_HOOKS = ("tools/memlayer/hooks.py",)
HOOK_EVENTS = (
    "SessionStart",
    "UserPromptSubmit",
    "PostToolUse",
    "Stop",
    "PreCompact",
    "PostCompact",
)
LOG_EVENTS = ("open", "title", "close")


# ---------------------------------------------------------------- which project
def find_project(start: Path) -> tuple[Path, bool]:
    """(the project's root, may memory be on there without being asked).

    Upwards from ``start`` to the nearest folder that carries a project sign; none → ``start``
    itself. The home folder and the filesystem root are never a project by themselves."""
    start = start.resolve()
    home = Path.home().resolve()
    never = {home, Path(start.anchor)}
    for d in (start, *start.parents):
        if d in never:
            break
        if any((d / s).exists() for s in PROJECT_SIGNS):
            return common.main_root(d), True
    return start, start not in never


def prepare(start: Path | None = None) -> Path:
    """Point the engine at the project (before anything reads a setting) and return its root."""
    begin = start or Path(os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd())
    root, auto = find_project(begin)
    os.environ["MEMLAYER_PLUGIN"] = "1"
    os.environ["MEMLAYER_PROJECT"] = str(root)
    os.environ["MEMLAYER_CHECKOUT"] = str(_checkout(begin))
    os.environ["MEMLAYER_PLUGIN_AUTO"] = "1" if auto else "0"
    return root


def _checkout(start: Path) -> Path:
    """The checkout this session runs in: a worktree is its own (its settings file is what
    Claude Code reads), unlike the project root, which is the main checkout."""
    start = start.resolve()
    home = Path.home().resolve()
    for d in (start, *start.parents):
        if d in (home, Path(start.anchor)):
            break
        if any((d / s).exists() for s in PROJECT_SIGNS):
            return d
    return start


def classic_files(root: Path) -> str:
    """A classic install's hook script lying in this session's checkout ("" when none)."""
    here = Path(os.environ.get("MEMLAYER_CHECKOUT") or root)
    for rel in CLASSIC_HOOKS:
        if (here / rel).is_file():
            return rel
    return ""


def classic_install(root: Path) -> str:
    """The classic install that is the executor in this session's checkout: its hook script
    ("" when there is none). Decided by what is wired — one of its hook commands in that
    checkout's ``.claude/settings.json`` — not by a file lying there: files without hooks run
    nothing, and then the plugin must not stay silent."""
    from . import installer

    here = Path(os.environ.get("MEMLAYER_CHECKOUT") or root)
    try:
        doc = json.loads((here / installer.SETTINGS_REL).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    events = (
        doc.get("hooks") if isinstance(doc, dict) and isinstance(doc.get("hooks"), dict) else {}
    )
    for event, entries in events.items():
        for entry in entries if isinstance(entries, list) else []:
            inner = entry.get("hooks") if isinstance(entry, dict) else None
            for h in inner if isinstance(inner, list) else []:
                cmd = str(h.get("command", "")) if isinstance(h, dict) else ""
                if installer.own_command(cmd, event):
                    return next((rel for rel in CLASSIC_HOOKS if rel in cmd), CLASSIC_HOOKS[0])
    return ""


def classic_on() -> bool:
    """The classic install's own switch for this person: its variable, else its switch file
    (it is off until one of them says on)."""
    v = os.environ.get(profile.enable_var(), "").strip() or profile.setting("ENABLED")
    return v == "1" if v else common.switch_file().is_file()


# ---------------------------------------------------------------- the runtime
def sqlite_check() -> tuple[bool, str]:
    """A real unicode61 table and a real trigram table, written and queried in memory with the
    SQLite this runtime loaded. A version number is not trusted."""
    import sqlite3

    try:
        c = sqlite3.connect(":memory:")
        try:
            c.execute(
                "CREATE VIRTUAL TABLE w USING fts5(t, tokenize='unicode61 remove_diacritics 2')"
            )
            c.execute("CREATE VIRTUAL TABLE p USING fts5(t, tokenize='trigram')")
            for table in ("w", "p"):
                c.execute(f"INSERT INTO {table}(t) VALUES (?)", ("önbellek süresi E4012",))  # noqa: S608
            words = c.execute("SELECT count(*) FROM w WHERE w MATCH ?", ("onbellek",)).fetchone()[0]
            parts = c.execute("SELECT count(*) FROM p WHERE p MATCH ?", ('"bell"',)).fetchone()[0]
        finally:
            c.close()
    except sqlite3.Error as e:
        return False, f"SQLite {sqlite3.sqlite_version}: {type(e).__name__}: {e}"
    if words != 1 or parts != 1:
        return False, f"SQLite {sqlite3.sqlite_version}: the probe query found nothing"
    return True, f"SQLite {sqlite3.sqlite_version}: unicode61 and trigram search work"


def runtime() -> dict:
    ok, detail = sqlite_check()
    root = os.environ.get("MEMLAYER_PLUGIN_ROOT", "")
    exe = Path(sys.executable).resolve()
    bundled = bool(root) and Path(root).resolve() in exe.parents
    return {
        "python": ".".join(map(str, sys.version_info[:3])),
        "python_path": str(exe),
        "bundled": bundled,
        "sqlite_ok": ok,
        "sqlite": detail,
    }


# ---------------------------------------------------------------- on / off (no settings file)
def enable(root: Path) -> str:
    """Memory on in this project: the data root and its switch. No settings file is touched (the
    plugin brings the hooks) and nothing a person turned off elsewhere changes."""
    common.private_data_dir()
    common.data_file("opt_out").unlink(missing_ok=True)
    common.switch_file().write_text(
        "Memory layer on (to stop it without deleting anything: /memlayer:disable)\n",
        encoding="utf-8",
    )
    return f"Memory is on in {root} (data: {common.data_dir()})."


def disable(root: Path) -> str:
    """Memory off in this project; every record stays where it is."""
    common.private_data_dir()
    common.switch_file().unlink(missing_ok=True)
    common.data_file("opt_out").write_text(
        "Memory layer turned off on purpose (to turn it on: /memlayer:enable)\n", encoding="utf-8"
    )
    return (
        f"Memory is off in {root}. Nothing was deleted: the records are still under "
        f"{common.data_dir()} and come back with /memlayer:enable."
    )


def enabled_why() -> tuple[bool, str]:
    if common.data_file("opt_out").is_file():
        return False, "turned off in this project on purpose (/memlayer:enable turns it on)"
    if common.enabled():
        if common.switch_file().is_file():
            return True, "turned on in this project"
        return True, "on by default in a project (no one turned it off)"
    v = os.environ.get(profile.enable_var(), "").strip() or profile.setting("ENABLED")
    if v:
        return False, f"turned off by the environment ({profile.enable_var()}={v})"
    if os.environ.get("MEMLAYER_PLUGIN_AUTO") != "1":
        return False, "this folder is not a project (home or /): /memlayer:enable turns it on here"
    return False, "off"


# ---------------------------------------------------------------- status / setup
def status(root: Path) -> dict:
    from . import retrieval

    on, why = enabled_why()
    classic = classic_install(root)
    if classic and on and not classic_on():
        # the project install runs the hooks here, and it is off until this person turns it on
        on, why = (
            False,
            (
                "the project install runs the hooks here and is not switched on for you "
                "(/memlayer:enable switches it on)"
            ),
        )
    rt = runtime()
    out = {
        "plugin_version": __version__,
        "project": str(root),
        "data_root": str(common.data_dir()),
        "enabled": on,
        "enabled_reason": why,
        "executor": "classic install" if classic else "plugin",
        "classic_install": classic,
        "runtime": rt,
        "profile_file": str(profile.config_path()),
        "profile_error": profile.config_error() or "",
    }
    if rt["sqlite_ok"] and not profile.config_error():
        out["retrieval"] = retrieval.status()
        out["index"] = _index_facts()
    return out


def _index_facts() -> dict:
    """Records and vectors of each index that exists; nothing is created or updated here."""
    import sqlite3

    from . import memory

    out = {}
    for store in (memory.MAIN, memory.DOCS):
        db = common.data_dir() / f"{store}.db"
        if not db.is_file():
            out[store] = {"exists": False}
            continue
        try:
            c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            try:
                n, v = c.execute("SELECT count(*), count(vector) FROM records").fetchone()
                meta = dict(c.execute("SELECT key, value FROM meta").fetchall())
            finally:
                c.close()
            out[store] = {
                "exists": True,
                "records": n,
                "with_vector": v,
                "model": meta.get("model", ""),
            }
        except sqlite3.Error as e:
            out[store] = {"exists": True, "error": f"{type(e).__name__}: {e}"}
    return out


def status_text(st: dict) -> str:
    rt = st["runtime"]
    rows = [
        ("Memlayer", f"{st['plugin_version']} (Claude Code plugin)"),
        ("Project", st["project"]),
        ("Memory", ("on" if st["enabled"] else "off") + f" — {st['enabled_reason']}"),
        (
            "Executor",
            st["executor"] + (f" ({st['classic_install']})" if st["classic_install"] else ""),
        ),
        ("Data root", st["data_root"]),
        (
            "Runtime",
            f"Python {rt['python']} ({'bundled' if rt['bundled'] else 'system'}) · {rt['sqlite']}",
        ),
    ]
    if st["profile_error"]:
        rows.append(("Profile file", f"cannot be used: {st['profile_error']}"))
    r = st.get("retrieval")
    if r:
        rows.append(("Preferred profile", f"{r['preferred']} [{r['preferred_source']}]"))
        rows.append(("Active profile", r["active"]))
        rows.append(("Fallback reason", r["fallback_reason"] or "none"))
        emb = r["embedding"]
        if emb["used"]:
            state = "ready" if emb["ok"] else f"not usable: {emb['reason']}"
            rows.append(("Embedding model", f"{emb['model']} — {state}"))
        else:
            rows.append(("Embedding model", "not used (Lite)"))
        if r["preferred"] == "advanced":
            rows.append(("Reranker", f"{r['reranker']['model']} — {r['reranker']['state']}"))
    for store, f in (st.get("index") or {}).items():
        if not f.get("exists"):
            rows.append((f"Index: {store}", "not built yet"))
        elif "error" in f:
            rows.append((f"Index: {store}", f"cannot be read: {f['error']}"))
        else:
            model = f" · vectors of {f['model']}" if f["model"] else ""
            rows.append(
                (
                    f"Index: {store}",
                    f"{f['records']} records, {f['with_vector']} with a vector{model}",
                )
            )
    if st["classic_install"]:
        rows.append(
            (
                "Note",
                "this project has a classic install: its hooks run, this plugin's hooks stay "
                "silent (one executor, no double records)",
            )
        )
    width = max(len(k) for k, _ in rows)
    return "\n".join(f"{k.ljust(width)}  {v}" for k, v in rows)


def setup(root: Path, choose: str | None) -> tuple[dict, str]:
    """The first-use check: runtime, project, profile, models. Chooses a profile when asked;
    downloads nothing (a model is fetched only by the person's own yes, elsewhere)."""
    from . import features, reranker

    rt = runtime()
    if not rt["sqlite_ok"]:
        text = (
            f"Memlayer cannot run here: {rt['sqlite']}.\n"
            "The bundled runtime carries its own SQLite; this session is using another Python "
            f"({rt['python_path']}). Reinstall the plugin, or run /memlayer:doctor."
        )
        return {"ok": False, "runtime": rt}, text
    if choose:
        features.set_retrieval_profile(None if choose == "default" else choose)
    if common.enabled():
        common.private_data_dir()  # the empty data root, ready before the first record
    st = status(root)
    if "retrieval" not in st:  # the profile file cannot be read: say that, nothing else
        text = (
            f"{status_text(st)}\n\nThe project profile cannot be read: {st['profile_error']}\n"
            f"Repair or remove {st['profile_file']}; nothing runs while it is broken."
        )
        return {"ok": False, "status": st}, text
    r = st["retrieval"]
    models = _embedding_models()
    emb_model = r["embedding"]["model"]
    lines = [status_text(st), "", "Profiles:"]
    lines.append("  lite      works now: word and part search, no model, no automatic recall")
    if models is None:
        lines.append(
            "  standard  needs a local embedding runtime (Ollama) that answers; none does now → "
            "runs as lite until one is up"
        )
    elif emb_model.split(":")[0] in models:
        lines.append(f"  standard  ready: {emb_model} is installed")
    else:
        lines.append(
            f"  standard  needs the embedding model: `ollama pull {emb_model}` (about 1.2 GB, MIT; "
            "your own step) → runs as lite until then"
        )
    plan = reranker.plan()
    rs, _ = reranker.state()
    if rs in (reranker.READY, reranker.STOPPED, reranker.WARMING):
        lines.append(
            "  advanced  ready: runtime and model file are installed (starts on first use)"
        )
    else:
        need = []
        if not reranker.runtime_path():
            need.append("llama-server (llama.cpp, MIT; e.g. `brew install llama.cpp`)")
        if reranker.model_state() != reranker.READY:
            need.append(
                f"the model file {plan['file']} ({plan['size_bytes'] / 1e6:.0f} MB, "
                f"{plan['licence']}) from {plan['source']} — fetched only by "
                "`memlayer reranker download --yes`"
            )
        if not need:  # both are there: the helper itself could not start, or is held back
            need.append(f"the reranker helper to start (now: {rs}; see /memlayer:doctor)")
        lines.append("  advanced  needs " + "; ".join(need) + " → runs as standard until then")
    lines.append("")
    lines.append(f"Preferred: {r['preferred']} · active now: {r['active']}")
    lines.append("Choose: /memlayer:profile lite|standard|advanced")
    return {"ok": True, "status": st, "embedding_models": models, "reranker_plan": plan}, "\n".join(
        lines
    )


def _embedding_models() -> list | None:
    """Names the local embedding runtime lists; None when it does not answer (1 s)."""
    from . import memory

    url = memory.OLLAMA_URL.rsplit("/api/", 1)[0] + "/api/tags"
    try:
        with common.open_local(url, 1.0) as r:  # loopback only, never through a proxy
            data = json.load(r)
    except Exception:  # noqa: BLE001 — not answering is a result
        return None
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        return []
    return sorted({str(m.get("name", "")).split(":")[0] for m in models if isinstance(m, dict)})


# ---------------------------------------------------------------- recall / reindex
def recall(query: str, session: str) -> str:
    """The session's context with its sources: without a question, what a start would hand back;
    with one, the records automatic recall would give for it (same guards)."""
    from . import context

    sid = os.environ.get("CLAUDE_CODE_SESSION_ID", "")
    inp = {"session_id": sid}
    name = session or common.session_name(inp)
    if not query.strip():
        if session:
            os.environ["MEMLAYER_SESSION"] = session
        text = context.start_context(inp, "recall")
        return text or f"Nothing is recorded for session {name} yet."
    text = context.recall(query, name)
    if text:
        return text
    return (
        "No record passed the confidence guards of automatic recall for this question "
        "(word AND meaning must both rank it high). Try an explicit search: /memlayer:search"
    )


def reindex(seconds: float) -> int:
    """Refresh the index safely: say first what a re-embedding would change (nothing is changed
    by looking), then update the index in place. Records are never deleted by this."""
    from . import memory, reembed, retrieval

    if retrieval.meaning_on():  # a Lite index has no vectors: nothing to re-embed
        print("Re-embedding preview (nothing is changed by this):")
        try:
            reembed.main(["--model", memory.embed_model(memory.MAIN)])
        except SystemExit:
            pass
        except Exception as e:  # noqa: BLE001 — the preview must not stop the index update
            print(f"  preview not available ({type(e).__name__}: {e})")
        print()
    print("Index update:")
    return memory.main(["index", "--seconds", str(seconds)])


# ---------------------------------------------------------------- hooks
def hook(event: str, root: Path) -> int:
    """One hook event. Never breaks the session: exit 0, a short note at most."""
    if classic_install(root):
        return 0  # the classic install is the executor here: no second observation or context
    if event in LOG_EVENTS:
        if common.enabled() and profile.feature("session_log") and not profile.config_error():
            from . import session_log

            return session_log.main([event])
        return 0
    if event not in HOOK_EVENTS or not common.enabled():
        return 0
    if event == "SessionStart":
        ok, detail = sqlite_check()
        if not ok:  # said once per start, shortly; the session goes on without memory
            msg = f"Memlayer is paused: {detail}. Run /memlayer:doctor."
            sys.stdout.write(json.dumps({"systemMessage": msg}))
            return 0
        common.private_data_dir()  # the empty data root, before the first record
    from . import hooks

    return hooks.main([event])


# ---------------------------------------------------------------- CLI
PASS_THROUGH = (
    "search", "settings", "profile", "sessions", "session", "board", "progress", "doctor",
    "notice", "reranker", "index", "reembed",
)  # fmt: skip
USAGE = (
    "usage: memlayer <command> [arguments]\n"
    "  setup [lite|standard|advanced]   first-use check, profile choice, model readiness\n"
    "  status [--json]                  project, version, models, index, fallback reason\n"
    "  search <query> [-n N] [--docs|--own] [--json]\n"
    "  settings [<feature> on|off|default]\n"
    "  profile [lite|standard|advanced|default]\n"
    "  sessions | session <name>        list the sessions | name this one\n"
    "  board [post <text> [--to NAME]]\n"
    "  progress [show|add <line>|list]\n"
    "  recall [<question>] [--session NAME]\n"
    "  reindex [--seconds N]            re-embedding preview, then a safe index update\n"
    "  doctor [--json]\n"
    "  enable | disable                 memory on / off in this project (nothing is deleted)\n"
)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    is_hook = bool(args) and args[0] in ("hook", "hook-log")
    try:
        root = prepare()
        if is_hook:
            return hook(args[1] if len(args) > 1 else "", root)
        return _command(args, root)
    except BrokenPipeError:
        return 0
    except Exception as e:  # noqa: BLE001 — a hook never breaks the session; a command says why
        if is_hook:
            with contextlib.suppress(Exception):
                common.log_error("plugin hook", e)
            return 0
        print(f"memlayer: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


def _command(args: list[str], root: Path) -> int:
    from . import memory

    as_json = "--json" in args
    if not args or args[0] in ("-h", "--help", "help"):
        print(USAGE, end="")
        return 0
    cmd, rest = args[0], args[1:]
    if cmd == "version":
        print(__version__)
        return 0
    if cmd == "status":
        st = status(root)
        print(json.dumps(st, ensure_ascii=False, indent=1) if as_json else status_text(st))
        return 0
    if cmd == "setup":
        words = [a for a in rest if not a.startswith("-")]
        choose = words[0] if words else None
        if choose and choose not in ("lite", "standard", "advanced", "default"):
            print(
                f"memlayer: unknown profile {choose!r} (lite, standard, advanced).", file=sys.stderr
            )
            return 2
        data, text = setup(root, choose)
        print(json.dumps(data, ensure_ascii=False, indent=1) if as_json else text)
        return 0 if data["ok"] else 1
    if cmd in ("enable", "disable"):
        text = enable(root) if cmd == "enable" else disable(root)
        if cmd == "enable" and classic_install(root):
            text += "\nNote: this project has a classic install; its hooks do the recording."
        print(text)
        return 0
    ok, detail = sqlite_check()
    if not ok:
        print(
            f"memlayer: this runtime cannot search: {detail}. Run /memlayer:doctor.",
            file=sys.stderr,
        )
        return 3 if cmd != "doctor" else memory.main(["doctor", *rest])
    if cmd == "recall":
        session, words, it = "", [], iter(rest)
        for a in it:
            if a == "--session":
                session = next(it, "")
            else:
                words.append(a)
        print(recall(" ".join(words), session))
        return 0
    if cmd == "reindex":
        seconds = 120.0
        if "--seconds" in rest:
            try:
                seconds = float(rest[rest.index("--seconds") + 1])
            except (IndexError, ValueError):
                print("memlayer: --seconds needs a number.", file=sys.stderr)
                return 2
        return reindex(seconds)
    if cmd in PASS_THROUGH:
        return memory.main([cmd, *rest])
    print(f"memlayer: unknown command {cmd!r}.\n{USAGE}", file=sys.stderr, end="")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
