"""The ``memlayer`` command: install, update or remove the layer in a project.

From a clone ``python3 install.py <project>``; from the uv tool (``uv tool install <path|git-url>``)
the same commands run as ``memlayer install .`` / ``memlayer uninstall .`` / ``memlayer version``.
``memlayer doctor`` and ``memlayer reembed`` work on the current project and parse their own
arguments. Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):  # run as a file: say how it is meant to be run, no traceback
    raise SystemExit(
        "cli.py is not run by path. From a clone: python3 install.py <project>; "
        "as a tool: memlayer install <project>."
    )

from . import installer  # noqa: E402

COMMANDS = ("install", "uninstall", "version", "doctor", "reembed")
PROJECT_COMMANDS = {"doctor": "doctor", "reembed": "reembed"}  # run for the current project


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="memlayer",
        description="Install, update or remove the memlayer memory layer in a project.",
    )
    sp = ap.add_subparsers(dest="cmd", required=True)
    i = sp.add_parser("install", help="install or update the layer in a project")
    i.add_argument("project", help="project directory (usually a git repository)")
    i.add_argument("--force", action="store_true", help="also overwrite locally changed files")
    i.add_argument(
        "--adopt",
        action="store_true",
        help="take over an unrecorded copy: identical files and hooks are recorded as ours",
    )
    i.add_argument(
        "--dry-run", action="store_true", help="show what would be written; write nothing"
    )
    u = sp.add_parser("uninstall", help="take back exactly what install added")
    u.add_argument("project")
    sp.add_parser("version", help="print the source version (and commit for a clone)")
    sp.add_parser("doctor", help="check the install of the current project", add_help=False)
    sp.add_parser("reembed", help="re-embed the current project's index", add_help=False)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] not in COMMANDS and not args[0].startswith("-"):
        args = ["install", *args]  # python3 install.py <project>
    if args and args[0] in PROJECT_COMMANDS:  # their own parsers: the rest is theirs
        import importlib

        mod = importlib.import_module(f".{PROJECT_COMMANDS[args[0]]}", __package__)
        return int(mod.main(args[1:]) or 0)
    x = _parser().parse_args(args)
    if x.cmd == "version":
        info = installer.source_info()
        extra = f" {info['commit'][:12]}" if info.get("commit") else ""
        extra += " (dirty)" if info.get("dirty") else ""
        print(f"memlayer {info['version']}{extra} · {installer.source_root()}")
        return 0
    return installer.main(
        x.cmd,
        Path(x.project).expanduser(),
        force=getattr(x, "force", False),
        adopt=getattr(x, "adopt", False),
        dry_run=getattr(x, "dry_run", False),
    )


if __name__ == "__main__":
    sys.exit(main())
