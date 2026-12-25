#!/usr/bin/env python3
"""memlayer installer — Python 3 standard library only (sqlite3 included).

From a clone::

    python3 install.py <project>                 # install or update
    python3 install.py install <project> [--force] [--adopt] [--dry-run]
    python3 install.py uninstall <project>
    python3 install.py version

From the uv tool (``uv tool install <path|git-url>``) the same commands run as ``memlayer``::

    memlayer install .
    memlayer uninstall .

``install`` copies the layer into ``<project>/tools/memlayer/``, merges its hooks into
``<project>/.claude/settings.json`` (other hooks and keys stay; a second run changes nothing) and
records what it did in ``<project>/.claude/memlayer-install.json``; ``uninstall`` takes back
exactly that. See README.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from memlayer.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
