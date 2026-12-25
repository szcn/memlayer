#!/usr/bin/env python3
"""Status line of the memory layer.

``<session> · memory on · context 182K (18%) · compaction 1 · observation 3``

Hooks never learn the context size; Claude Code gives it only to the status line
(``context_window.total_input_tokens``). With memory on, the number is written to the data root's
sensor folder (``runtime/sensor/<session_id>.json``). Fast: no network, no model. With memory off
it only prints the line ("memory off") and writes nothing.
"""

from __future__ import annotations

import json
import re
import sys
import time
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


def line(inp: dict) -> str:
    on = common.enabled()
    name = common.session_name(inp)
    cw = inp.get("context_window") or {}
    tok, pct = cw.get("total_input_tokens"), cw.get("used_percentage")
    parts = [name, "memory on" if on else "memory off"]
    if isinstance(tok, (int, float)):
        parts.append(
            f"context {round(tok / 1000)}K"
            + (f" ({round(pct)}%)" if isinstance(pct, (int, float)) else "")
        )
    if not on:
        return " · ".join(parts)
    sid = str(inp.get("session_id") or "")
    if sid and re.fullmatch(r"[A-Za-z0-9-]+", sid):
        sensor = common.data_file("sensor")
        sensor.mkdir(parents=True, exist_ok=True)
        rec = {
            "session": name,
            "session_id": sid,
            "tokens": tok,
            "window": cw.get("context_window_size"),
            "percent": pct,
            "transcript": inp.get("transcript_path"),
            "time": time.time(),
        }
        tmp = sensor / f"{sid}.tmp"
        tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        tmp.replace(sensor / f"{sid}.json")
    st = common.read_state(name)
    if st.get("compactions"):
        parts.append(f"compaction {st['compactions']}")
    parts.append(f"observation {st.get('observations', 0)}")
    if st.get("reflections"):
        parts.append(f"reflection {st['reflections']}")
    return " · ".join(parts)


def main() -> None:
    try:
        inp = json.loads(sys.stdin.read() or "{}")
        print(line(inp if isinstance(inp, dict) else {}))
    except Exception:  # noqa: BLE001 — the status line must always print something
        print("memory ?")


if __name__ == "__main__":
    main()
