#!/usr/bin/env python3
"""Turn the memory layer on or off for ONE person.

``python3 tools/memlayer/memory.py on`` / ``off``.

``turn_on`` writes ``"env": {"<switch>": "1"}`` into the personal, git-ignored
``.claude/settings.local.json`` (Claude Code hands settings ``env`` to hook processes) and the
switch file ``enabled`` in the main checkout's data root, because Desktop sessions may not
inherit the shell environment. The switch variable is the project profile's
(``profile.enable_var``: ``MEMLAYER_ENABLED``). It also sets the status line to
``statusline.py`` unless the person already has a status line of their own (ours is told by the
exact command: ``own_status_command``).

``turn_off`` removes only the switches; the status line then shows "memory off". It leaves the
opt-out marker next to the switch file (``disabled``; ``turn_on`` removes it), so a setup hook of
the project knows the layer was closed on purpose and never sets it up again unasked.

``remove`` (used by uninstall) takes out the switches and the status line when it is ours, and
deletes the file when nothing else is left in it.

Other keys of the settings file are kept. A change takes effect in sessions opened afterwards.
"""

from __future__ import annotations

import json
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

from . import common, profile  # noqa: E402

STATUS_SCRIPT = "statusline.py"


def opt_out_marker(switch: Path) -> Path:
    """Next to the switch file: "closed on purpose"."""
    return switch.parent / common.DATA_FILES["opt_out"]


SWITCH_VARS = ("MEMLAYER_ENABLED",)


def settings_path(root: Path | None = None) -> Path:
    return (root or common.main_root()) / ".claude" / "settings.local.json"


def _load(p: Path) -> dict:
    if not p.is_file():
        return {}
    text = p.read_text(encoding="utf-8").strip()
    return json.loads(text) if text else {}


def _save(p: Path, d: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def status_command() -> str:
    return f'python3 "$CLAUDE_PROJECT_DIR/tools/memlayer/{STATUS_SCRIPT}"'


def own_status_command(command: object) -> bool:
    """``command`` is exactly the status line command this layer writes. Never a substring
    test: a person's own script may be called ``statusline.py`` too, and a longer command that
    only mentions our path is theirs."""
    return isinstance(command, str) and command == status_command()


def _drop_switches(d: dict) -> None:
    env = d.get("env")
    if isinstance(env, dict):
        for k in SWITCH_VARS:
            env.pop(k, None)
        if env:
            d["env"] = env
        else:
            d.pop("env", None)


def turn_on(p: Path | None = None, switch: Path | None = None, var: str | None = None) -> None:
    p = p or settings_path()
    sw = switch or common.switch_file()
    var = var or profile.enable_var()
    sw.parent.mkdir(mode=0o700, parents=True, exist_ok=True)  # it will hold conversation excerpts
    sw.write_text(
        "Memory layer on (to turn it off: python3 tools/memlayer/memory.py off)\n",
        encoding="utf-8",
    )
    opt_out_marker(sw).unlink(missing_ok=True)
    d = _load(p)
    _drop_switches(d)
    env: dict = d["env"] if isinstance(d.get("env"), dict) else {}
    env[var] = "1"
    d["env"] = env
    sl = d.get("statusLine")
    if not isinstance(sl, dict) or own_status_command(sl.get("command")):
        d["statusLine"] = {"type": "command", "command": status_command()}
    _save(p, d)


def turn_off(p: Path | None = None, switch: Path | None = None) -> None:
    p = p or settings_path()
    sw = switch or common.switch_file()
    sw.unlink(missing_ok=True)
    sw.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    opt_out_marker(sw).write_text(
        "Memory layer turned off on purpose (to turn it on: python3 tools/memlayer/memory.py on)\n",
        encoding="utf-8",
    )
    d = _load(p)
    _drop_switches(d)
    _save(p, d)


def remove(p: Path) -> bool:
    """Take the person's switch and OUR status line out of ``p`` (uninstall); the file goes when
    nothing else is left. A status line of the person's own stays. True when ``p`` changed."""
    if not p.is_file():
        return False
    d = _load(p)
    before = json.dumps(d, sort_keys=True)
    _drop_switches(d)
    sl = d.get("statusLine")
    if isinstance(sl, dict) and own_status_command(sl.get("command")):
        d.pop("statusLine")
    if json.dumps(d, sort_keys=True) == before:
        return False
    if d:
        _save(p, d)
    else:
        p.unlink()
    return True


# the words ``main`` accepts
_ON_WORDS = ("on",)
_OFF_WORDS = ("off",)


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0] not in _ON_WORDS + _OFF_WORDS:
        print("usage: activation.py on|off", file=sys.stderr)
        return 2
    p = settings_path()
    on = argv[0] in _ON_WORDS
    (turn_on if on else turn_off)(p)
    state = "on" if on else "off"
    print(f"Memory layer {state}: {p} (takes effect in sessions opened from now on)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
