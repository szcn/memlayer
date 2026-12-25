#!/usr/bin/env python3
"""Single entry point of every memory hook: ``python3 tools/memlayer/hooks.py <HookEvent>``.

Does nothing at all unless the layer is on (``common.enabled``: the environment, the switch file
or the plugin's default) and never inside the observer process
(``MEMLAYER_OBSERVER_PROCESS=1``).
Never breaks the session: any error is logged to the error log of the data root
(``logs/error.log``) and the hook exits 0 with no output.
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

from . import common  # noqa: E402


def _board_read(inp: dict) -> bool:
    ti = inp.get("tool_input")
    return isinstance(ti, dict) and common.is_board_path(str(ti.get("file_path") or ""))


def main(argv: list[str]) -> int:
    if not common.enabled() or not argv:
        return 0
    from . import profile

    if profile.config_error():
        # a profile that cannot be read is not replaced by the defaults (they could run what the
        # person turned off, or work without the project's decision files): nothing is done, the
        # log says why
        common.log_error("profile", ValueError(profile.config_error()))
        return 0
    event = argv[0]
    try:
        inp = json.loads(sys.stdin.read() or "{}")
    except ValueError:
        return 0
    if not isinstance(inp, dict):
        return 0
    if event == "PostToolUse" and inp.get("tool_name") == "Read" and not _board_read(inp):
        return 0  # Read is never shortened; only a board read feeds recall — leave the rest fast
    try:
        from . import context, observer

        handlers = {
            "SessionStart": context.session_start,
            "UserPromptSubmit": context.user_prompt,
            "PreCompact": context.pre_compact,
            "PostCompact": context.post_compact,
            "Stop": observer.on_stop,
            "PostToolUse": context.on_post_tool_use,  # compression, board recall, change push
        }
        h = handlers.get(event)
        out = h(inp) if h else None
        if isinstance(out, str):
            sys.stdout.write(out)
        elif out is not None:
            sys.stdout.write(json.dumps(out, ensure_ascii=False))
    except Exception as e:  # noqa: BLE001 — a memory hook must never break the session
        common.log_error(event, e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
