"""Project profile of the memory layer: setting names and the project's own parts.

The profile file ``.claude/memlayer.json`` of the checkout this code is in says which parts the
project uses. A key that is not in the file has its default (``DEFAULTS``): every feature in
``FEATURES`` is on. Only a literal ``false`` turns one off; a missing key, an empty file and no
file at all mean the defaults.

Order, strongest first: the main switch (off: nothing runs, whatever the features say) → a
feature named in the environment (``MEMLAYER_FEATURE_<NAME>=off|on``; a person's own choice for
their sessions) → the project's profile file → the default. Secret masking and project isolation
are not features: nothing turns them off.

Settings: environment variables named ``MEMLAYER_<KEY>`` (``SETTINGS``).

Standard library only, no import of ``common`` (it imports this module).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

PREFIX = "MEMLAYER_"
CONFIG_REL = Path(".claude") / "memlayer.json"

# the setting keys (``MEMLAYER_<KEY>``)
SETTINGS: tuple[str, ...] = (
    "ENABLED",
    "DATA_DIR",
    "DECISIONS_DIR",
    "TEAM_FILE",
    "EMBED",
    "CLAUDE_BIN",
    "OBSERVER_PROCESS",
    "EXTRA_SOURCES",
    "EMBED_MODEL",  # meaning model of memory.db
    "DOC_EMBED_MODEL",  # meaning model of documents.db
    "ONE_PER_FILE",  # measurement option: our own kinds collapsed per file
    "CONFIG",
    "SESSION",  # the session's name, given by whoever starts it
    "ORCHESTRATOR",  # addressee of a new session's board message
    "BOARD_FILE",
    "PROGRESS_DIR",
    "NAMES_DIR",
    "RECALL_MIN_Z",  # how far above the others a record must score to be recalled
    "OBSERVER_MODEL",  # the Claude model of the observer / reflector (a model id or alias)
    "RETRIEVAL_PROFILE",  # lite | standard | advanced (a person's own choice)
    "RERANK_MODE",  # always | uncertain (Advanced: when the cross-encoder is asked)
    "RERANKER_BIN",  # the llama-server to run for the cross-encoder
    "RERANKER_MODEL",  # a model file of the person's own (not checked against the pin)
    "MODEL_CACHE",  # the user's model cache (shared by their projects)
)

# The features a person can turn off one by one; all on unless the file says false.
FEATURES = (
    "board",  # the sessions' board: who works on what
    "session_names",  # a session's name → its records
    "progress_notes",  # progress and handover notes
    "session_log",  # one line when a session opens, one when it closes
    "observation",  # short observations of the conversation (a model call)
    "reflection",  # periodic rewrite of the observations (a model call)
    "context_recovery",  # give the context back at start and after compaction
    "shared_memory",  # recall of the same project's other sessions' records
    "change_notification",  # push a changed decision to the sessions it concerns
    "output_compression",  # long tool outputs shortened, the full text kept on disk
)
PROFILE_VERSION = 2

# What a key means when the file does not have it (no file and an empty file: all of these).
DEFAULTS: dict = {
    "version": PROFILE_VERSION,
    "enable_var": "MEMLAYER_ENABLED",
    **dict.fromkeys(FEATURES, True),
    "decisions_dir": "",
    "team_file": "docs/memlayer/knowledge.md",
    "extra_sources": [],
    "retrieval_profile": "standard",  # lite | standard | advanced (retrieval.py)
    # what the installer brings:
    "skills": ["memory-search", "memory-setup"],  # skills it writes into .claude/skills
    "install_tests": False,  # tests/ copied too (a host project may run them in its own suite)
}
# What the installer writes into a new project: the version alone (a missing key is a default)
NEW_PROFILE: dict = {"version": PROFILE_VERSION}

# the switch name the hooks read (``on``/``off`` write it; the installer refuses any other, so
# the guard and the switch never differ)
ENABLE_VARS = ("MEMLAYER_ENABLED",)

_BOOL_KEYS = ("install_tests", *FEATURES)
_ON, _OFF = ("1", "on", "true", "yes"), ("0", "off", "false", "no")
_cache: dict[str, object] = {}


def code_root() -> Path:
    """The checkout this code is in: the project for an installed copy
    (``<project>/tools/memlayer/profile.py``), the memlayer repo itself for its source checkout.
    ``MEMLAYER_PROJECT`` names it when the code runs from the plugin's own folder."""
    v = os.environ.get(PREFIX + "PROJECT", "").strip()
    if v:  # the plugin's code is not in the project: its launcher says which project this is
        return Path(v)
    here = Path(__file__).resolve().parent
    if here.parent.name in ("tools", "src"):
        # an installed copy (<project>/tools/memlayer) or the source checkout (<repo>/src/memlayer)
        return here.parents[1]
    return here


def config_path() -> Path:
    v = os.environ.get(PREFIX + "CONFIG", "").strip()
    return Path(v).expanduser() if v else code_root() / CONFIG_REL


def _read(path: Path) -> tuple[dict, str, dict]:
    """(profile, why the file could not be used, the keys the file itself says)."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return dict(DEFAULTS), "", {}
    except OSError as e:
        return dict(DEFAULTS), f"{path}: could not be read ({type(e).__name__})", {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        return dict(DEFAULTS), f"{path}: invalid JSON ({e.msg}, line {e.lineno})", {}
    if not isinstance(data, dict):
        return dict(DEFAULTS), f"{path}: not a JSON object", {}
    cfg = dict(DEFAULTS)
    said: dict = {}
    for k, v in data.items():
        if k not in DEFAULTS:
            continue
        if k in _BOOL_KEYS:
            if not isinstance(v, bool):
                continue  # not a choice: the key keeps its default
            cfg[k] = v
        elif k in ("extra_sources", "skills"):
            cfg[k] = (
                [str(x) for x in v if isinstance(x, str) and x.strip()]
                if isinstance(v, list)
                else []
            )
        elif isinstance(v, (str, int)) and not isinstance(v, bool):
            cfg[k] = v
        else:
            continue
        said[k] = cfg[k]
    if cfg["enable_var"] not in ENABLE_VARS:
        cfg["enable_var"] = DEFAULTS["enable_var"]
    return cfg, "", said


def _current() -> tuple[dict, str]:
    """The profile, read again only when the file changed (hooks call this often)."""
    path = config_path()
    try:
        st = path.stat()
        key = f"{path}:{st.st_mtime_ns}:{st.st_size}"
    except OSError:
        key = f"{path}:-"
    if _cache.get("key") != key:
        _cache["key"] = key
        _cache["value"] = _read(path)
    return _cache["value"][:2]  # type: ignore[index, return-value]


def chosen() -> dict:
    """The keys the profile file itself says (a missing key is a default, not a choice)."""
    _current()
    return dict(_cache["value"][2])  # type: ignore[index]


def config() -> dict:
    return dict(_current()[0])


def config_error() -> str:
    """Why the profile file could not be used ("" when it was, or when there is none)."""
    return _current()[1]


def feature_env(name: str) -> bool | None:
    """What the environment says about a feature (``MEMLAYER_FEATURE_<NAME>``), None if nothing."""
    v = os.environ.get(f"{PREFIX}FEATURE_{name.upper()}", "").strip().lower()
    return True if v in _ON else False if v in _OFF else None


def feature(name: str) -> bool:
    """A feature is on: the environment's word first, then the profile file, then the default."""
    if name in FEATURES:
        said = feature_env(name)
        if said is not None:
            return said
    return bool(config().get(name))


def feature_source(name: str) -> str:
    """Where a feature's value comes from: ``environment``, ``profile`` or ``default``."""
    if name in FEATURES and feature_env(name) is not None:
        return "environment"
    return "profile" if name in chosen() else "default"


def enable_var() -> str:
    """The switch variable ``on`` writes and the hook guard checks."""
    return str(config()["enable_var"])


def setting(key: str) -> str:
    """The value of ``MEMLAYER_<key>`` ("" when it is not set)."""
    return os.environ.get(PREFIX + key, "").strip()
