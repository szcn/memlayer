#!/usr/bin/env python3
"""Build the Memlayer Claude Code plugin and its local marketplace.

    python3 scripts/build_plugin.py [--out dist] [--no-runtime] [--runtime-tarball FILE]

Writes ``<out>/szcn/`` — a marketplace folder (``.claude-plugin/marketplace.json``) holding
``plugins/memlayer/``: the manifest, hooks, the thirteen command skills, the launcher
(``bin/memlayer``), the engine (``lib/memlayer``) and a self-contained runtime
(``runtime/python``: CPython with its own SQLite, from python-build-standalone, pinned by URL and
SHA-256). Nothing is installed on this machine and nothing outside ``<out>`` and the download
cache is written.

The runtime is for macOS on Apple Silicon only. Other platforms get no bundled runtime from this
script (``--no-runtime`` builds that slim package); they are not tested and not supported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src" / "memlayer"
TEMPLATE = REPO / "plugin"

RUNTIME = {
    "name": "CPython (python-build-standalone, install_only_stripped)",
    "version": "3.13.18",
    "release": "20261215",
    "platform": "aarch64-apple-darwin",
    "file": "cpython-3.13.18+20261215-aarch64-apple-darwin-install_only_stripped.tar.gz",
    "url": (
        "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/"
        "cpython-3.13.18%2B20261215-aarch64-apple-darwin-install_only_stripped.tar.gz"
    ),
    "size": 22_986_874,
    "sha256": "d48c41b0e03bb060c3a87e18b00e4b1947671fb0286fa6c9066e1637f40c82c8",
}
# parts of the standard library and the distribution the engine never loads
TRIM = (
    "include", "share", "lib/pkgconfig", "lib/tcl*", "lib/tk*", "lib/itcl*", "lib/thread*",
    "lib/libtcl*", "lib/libtk*", "bin/pip*", "bin/idle*", "bin/pydoc*", "bin/2to3*",
    "bin/python*-config", "lib/python3.*/test", "lib/python3.*/idlelib", "lib/python3.*/tkinter",
    "lib/python3.*/turtledemo", "lib/python3.*/turtle.py", "lib/python3.*/ensurepip",
    "lib/python3.*/lib2to3", "lib/python3.*/pydoc_data", "lib/python3.*/venv",
    "lib/python3.*/config-*", "lib/python3.*/site-packages/pip*",
    "lib/python3.*/site-packages/setuptools*", "lib/python3.*/lib-dynload/_tkinter*",
    "lib/python3.*/lib-dynload/_test*", "lib/python3.*/lib-dynload/xxlimited*",
    "lib/python3.*/lib-dynload/_ctypes_test*",
)  # fmt: skip


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def version() -> str:
    ns: dict = {}
    exec((SRC / "__init__.py").read_text(encoding="utf-8"), ns)  # noqa: S102 — our own file
    return str(ns["__version__"])


def fetch_runtime(cache: Path, given: Path | None) -> Path:
    """The pinned runtime archive: the file given, the cached one, or a download. Always checked
    against the pinned size and SHA-256; a file that does not match is refused."""
    tarball = given or cache / RUNTIME["file"]
    if not tarball.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        part = tarball.with_name(tarball.name + ".part")
        print(f"downloading {RUNTIME['url']} ({RUNTIME['size'] / 1e6:.1f} MB)")
        with urllib.request.urlopen(RUNTIME["url"], timeout=120) as r, part.open("wb") as fh:  # noqa: S310
            shutil.copyfileobj(r, fh)
        part.replace(tarball)
    if tarball.stat().st_size != RUNTIME["size"] or sha256(tarball) != RUNTIME["sha256"]:
        raise SystemExit(f"{tarball}: size or SHA-256 does not match the pinned runtime; refused")
    return tarball


def add_runtime(dest: Path, tarball: Path) -> dict:
    """Unpack the archive's ``python/`` into ``dest`` and drop what the engine never loads."""
    tmp = dest.with_name(dest.name + ".unpack")
    shutil.rmtree(tmp, ignore_errors=True)
    with tarfile.open(tarball) as tf:
        root = tmp.resolve()
        for m in tf.getmembers():  # the archive is pinned, and still: nothing leaves the folder
            target = (tmp / m.name).resolve()
            if root != target and root not in target.parents:
                raise SystemExit(f"unsafe path in runtime archive: {m.name}")
        try:
            tf.extractall(tmp, filter="tar")  # noqa: S202 — members checked above
        except TypeError:  # a Python whose tarfile has no filter argument
            tf.extractall(tmp)  # noqa: S202
    shutil.rmtree(dest, ignore_errors=True)
    (tmp / "python").replace(dest)
    shutil.rmtree(tmp, ignore_errors=True)
    before = _size(dest)
    for pattern in TRIM:
        for p in dest.glob(pattern):
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p)
            else:
                p.unlink()
    for cache in dest.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)
    return {"unpacked_bytes": before, "bundled_bytes": _size(dest)}


def _size(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink())


def notices(plugin: Path, with_runtime: bool) -> None:
    lines = [
        "# Third-party notices",
        "",
        "This package contains the Memlayer engine (`lib/memlayer`, standard library only; MIT,",
        "see `LICENSE`) and, when built with a runtime, the third-party component below.",
        "",
    ]
    if with_runtime:
        lines += [
            "## Bundled runtime",
            "",
            f"- {RUNTIME['name']} {RUNTIME['version']}, release {RUNTIME['release']}, "
            f"{RUNTIME['platform']}",
            f"- Source: {RUNTIME['url']}",
            f"- Archive SHA-256: `{RUNTIME['sha256']}` ({RUNTIME['size']} bytes)",
            "- Project: https://github.com/astral-sh/python-build-standalone",
            "- CPython is distributed under the Python Software Foundation License Version 2;",
            "  its text is in `runtime/python/lib/python3.13/LICENSE.txt` of this package.",
            "- The distribution statically links further libraries (among them SQLite, OpenSSL,",
            "  zlib, bzip2, xz, libffi, ncurses, readline-compatible libedit, mpdecimal, expat);",
            "  their licence texts ship inside the same archive and are kept where the archive",
            "  puts them. This file does not restate them.",
            "- Parts of the standard library the engine never loads were removed from the copy",
            "  (tests, IDLE, Tk, pip, headers); see `TRIM` in `scripts/build_plugin.py`.",
            "",
        ]
    lines += [
        "## Not bundled",
        "",
        "- No embedding model, no reranker model and no model runtime is in this package.",
        "  The Standard profile uses an embedding runtime the person runs themselves (Ollama,",
        "  `bge-m3`); the Advanced profile uses `llama-server` (llama.cpp, MIT) and a model",
        "  file fetched only on the person's explicit yes (`memlayer reranker plan` shows",
        "  source, size and licence first).",
        "- Models and their licences, for attribution: BAAI/bge-m3 (MIT) and",
        "  BAAI/bge-reranker-v2-m3 (Apache-2.0), both by the Beijing Academy of Artificial",
        "  Intelligence; the reranker file Memlayer fetches is the GGUF conversion",
        "  gpustack/bge-reranker-v2-m3-GGUF (Apache-2.0, a third-party conversion).",
        "",
    ]
    (plugin / "THIRD-PARTY-NOTICES.md").write_text("\n".join(lines), encoding="utf-8")


def checksums(plugin: Path) -> int:
    rows = []
    for p in sorted(plugin.rglob("*")):
        if p.is_file() and not p.is_symlink() and p.name != "SHA256SUMS":
            rows.append(f"{sha256(p)}  {p.relative_to(plugin).as_posix()}")
    (plugin / "SHA256SUMS").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows)


def _git(*args: str) -> str:
    try:
        r = subprocess.run(  # noqa: S603
            ["git", "-C", str(REPO), *args],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout if r.returncode == 0 else ""


def tracked(folder: Path) -> set[Path] | None:
    """The files of ``folder`` that Git tracks (None outside a Git checkout: then everything is
    taken). A stray file in the working tree — a note, a scratch script — is not shipped."""
    out = _git("ls-files", "-z", "--", str(folder.relative_to(REPO)))
    if not out:
        return None
    return {(REPO / rel).resolve() for rel in out.split("\0") if rel}


def copy_tracked(src: Path, dst: Path) -> list[str]:
    """Copy ``src`` to ``dst``, tracked files only; returns what was left out."""
    keep = tracked(src)
    left: list[str] = []

    def ignore(folder: str, names: list[str]) -> list[str]:
        skip = []
        for n in names:
            p = (Path(folder) / n).resolve()
            if n == "__pycache__" or n.endswith(".pyc"):
                skip.append(n)
            elif keep is not None and p.is_file() and p not in keep:
                skip.append(n)
                left.append(str(p.relative_to(REPO)))
        return skip

    shutil.copytree(src, dst, ignore=ignore)
    return left


def source_time() -> tuple[str, str, bool]:
    """(commit, its time, is the packaged source exactly that commit). The build stamp is the
    commit's time, not the clock's: the same commit gives the same package, byte for byte."""
    commit = _git("rev-parse", "HEAD").strip()
    stamp = _git("show", "-s", "--format=%cI", "HEAD").strip()
    dirty = bool(
        _git("status", "--porcelain", "--", "src/memlayer", "plugin", "LICENSE", "README.md")
    )
    return commit, stamp, bool(commit) and not dirty


def verify(plugin: Path) -> list[str]:
    """Check a built package against its own SHA256SUMS; returns what does not match."""
    bad: list[str] = []
    listed: set[str] = set()
    if not (plugin / "SHA256SUMS").is_file():
        return [f"no SHA256SUMS in {plugin}: not a built Memlayer plugin package"]
    for line in (plugin / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, _, rel = line.partition("  ")
        listed.add(rel)
        p = plugin / rel
        if not p.is_file():
            bad.append(f"missing: {rel}")
        elif sha256(p) != digest:
            bad.append(f"changed: {rel}")
    for p in sorted(plugin.rglob("*")):
        rel = p.relative_to(plugin).as_posix()
        if p.is_file() and not p.is_symlink() and rel != "SHA256SUMS" and rel not in listed:
            bad.append(f"not listed: {rel}")
    return bad


def build(out: Path, with_runtime: bool, tarball: Path | None, cache: Path) -> Path:
    market = out / "szcn"
    plugin = market / "plugins" / "memlayer"
    shutil.rmtree(market, ignore_errors=True)
    left = copy_tracked(TEMPLATE / "marketplace", market)
    left += copy_tracked(TEMPLATE / "memlayer", plugin)
    left += copy_tracked(SRC, plugin / "lib" / "memlayer")
    for rel in left:
        print(f"not packaged (not tracked by Git): {rel}")
    ver = version()
    for f, key in (
        (plugin / ".claude-plugin" / "plugin.json", None),
        (market / ".claude-plugin" / "marketplace.json", "plugins"),
    ):
        data = json.loads(f.read_text(encoding="utf-8"))
        if key:
            for p in data[key]:
                p["version"] = ver
        else:
            data["version"] = ver
        f.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (plugin / "bin" / "memlayer").chmod(0o755)
    shutil.copy2(REPO / "LICENSE", plugin / "LICENSE")
    shutil.copy2(REPO / "README.md", plugin / "README.md")
    commit, stamp, exact = source_time()
    info: dict = {
        "plugin": "memlayer",
        "version": ver,
        "source_commit": commit or None,
        "source_exact": exact,  # False: built from a working tree that differs from the commit
        "built": stamp if exact else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime": None,
    }
    if with_runtime:
        sizes = add_runtime(plugin / "runtime" / "python", fetch_runtime(cache, tarball))
        info["runtime"] = {**RUNTIME, **sizes}
    (plugin / "BUILD.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    notices(plugin, with_runtime)
    n = checksums(plugin)
    bad = verify(plugin)
    if bad:
        raise SystemExit("the package does not match its own SHA256SUMS: " + "; ".join(bad[:5]))
    print(f"built {plugin} — version {ver}, {n} files, {_size(plugin) / 1e6:.1f} MB")
    return market


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=REPO / "dist")
    ap.add_argument("--no-runtime", action="store_true", help="a slim package (no bundled Python)")
    ap.add_argument("--runtime-tarball", type=Path, help="use this copy of the pinned archive")
    ap.add_argument(
        "--cache", type=Path, default=REPO / ".build-cache", help="where the archive is kept"
    )
    ap.add_argument(
        "--verify", type=Path, metavar="PLUGIN_DIR", help="check a built package; build nothing"
    )
    x = ap.parse_args(argv)
    if x.verify:
        bad = verify(x.verify.resolve())
        print("\n".join(bad) if bad else f"{x.verify}: every file matches SHA256SUMS")
        return 1 if bad else 0
    build(x.out.resolve(), not x.no_runtime, x.runtime_tarball, x.cache.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
