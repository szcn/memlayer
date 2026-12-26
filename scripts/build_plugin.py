#!/usr/bin/env python3
"""Build the Memlayer Claude Code plugin and its local marketplace.

    python3 scripts/build_plugin.py [--out dist] [--no-runtime] [--runtime-tarball FILE]
    python3 scripts/build_plugin.py --release DIR [--pin]      # … and the release archives

Writes ``<out>/szcn/`` — a marketplace folder (``.claude-plugin/marketplace.json``) holding
``plugins/memlayer/``: the manifest, hooks, the thirteen command skills, the launcher
(``bin/memlayer``), the engine (``lib/memlayer``) and a self-contained runtime
(``runtime/python``: CPython with its own SQLite, from python-build-standalone, pinned by URL and
SHA-256). Nothing is installed on this machine and nothing outside ``<out>`` and the download
cache is written.

``--release DIR`` also writes the two release archives and their ``.sha256`` files into ``DIR``:
``memlayer-<version>-macos-arm64.zip`` (the plugin folder itself; the file the repository's
``.claude-plugin/marketplace.json`` points at, which is how ``/plugin install`` gets the package
from GitHub) and ``memlayer-<version>-macos-arm64.tar.gz`` (the marketplace folder ``szcn/``, for
an install from a local path). ``--pin`` then writes the zip's address and SHA-256 into that
marketplace file; commit it and attach exactly these archives to the release ``v<version>``.

The runtime is for macOS on Apple Silicon only. Other platforms get no bundled runtime from this
script (``--no-runtime`` builds that slim package); they are not tested and not supported.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src" / "memlayer"
TEMPLATE = REPO / "plugin"
CATALOG = REPO / ".claude-plugin" / "marketplace.json"  # what `marketplace add szcn/memlayer` reads
RELEASES = "https://github.com/szcn/memlayer/releases/download"
PLATFORM = "macos-arm64"
# what a package is made from; a commit that changes none of it leaves the package as it was
PACKAGED = ("src/memlayer", "plugin", "LICENSE", "README.md", "scripts/build_plugin.py")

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
    """(commit, its time, is the packaged source exactly that commit). The commit is the last one
    that changed what goes into the package, and the build stamp is its time, not the clock's:
    the same source gives the same package, byte for byte, also from a later commit that only
    touched something else (the marketplace file that pins a release, a test, a document)."""
    commit = _git("log", "-1", "--format=%H", "--", *PACKAGED).strip()
    stamp = _git("log", "-1", "--format=%cI", "--", *PACKAGED).strip()
    dirty = bool(_git("status", "--porcelain", "--", *PACKAGED))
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


def archive_names(ver: str) -> tuple[str, str]:
    return f"memlayer-{ver}-{PLATFORM}.zip", f"memlayer-{ver}-{PLATFORM}.tar.gz"


def archive_url(ver: str) -> str:
    return f"{RELEASES}/v{ver}/{archive_names(ver)[0]}"


def _stamp(plugin: Path) -> float:
    """One time for every archive member: the build's own (the commit's, for an exact build)."""
    built = json.loads((plugin / "BUILD.json").read_text(encoding="utf-8"))["built"]
    return datetime.fromisoformat(built.replace("Z", "+00:00")).timestamp()


def _mode(p: Path) -> int:
    return 0o755 if p.is_dir() or p.stat().st_mode & 0o111 else 0o644


def write_zip(plugin: Path, dest: Path) -> None:
    """The plugin folder as a zip, its root at the top of the archive. Regular files and folders
    only, each with its mode: a zip extraction keeps the executable bit but may write a link as a
    small text file, so the runtime's ``python3`` links are left out (the launcher starts the
    versioned file they point to). Same input, same bytes: sorted, one time stamp."""
    when = time.gmtime(max(_stamp(plugin), 315532800))[:6]  # zip knows no year before 1980
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in sorted(plugin.rglob("*"), key=lambda q: q.relative_to(plugin).as_posix()):
            if p.is_symlink():
                continue
            rel = p.relative_to(plugin).as_posix()
            info = zipfile.ZipInfo(rel + "/" if p.is_dir() else rel, date_time=when)
            info.create_system = 3  # unix: the mode below is read
            kind = stat.S_IFDIR if p.is_dir() else stat.S_IFREG
            info.external_attr = (kind | _mode(p)) << 16 | (0x10 if p.is_dir() else 0)
            if p.is_dir():
                zf.writestr(info, b"")
            else:
                info.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(info, p.read_bytes(), compresslevel=9)


def write_tar(market: Path, dest: Path) -> None:
    """The marketplace folder as ``szcn/…`` in a gzipped tar, links kept. Same input, same bytes."""
    when = int(_stamp(market / "plugins" / "memlayer"))

    def plain(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        ti.uid = ti.gid = 0
        ti.uname = ti.gname = ""
        ti.mtime = when
        if not ti.issym():
            ti.mode = 0o755 if ti.isdir() or ti.mode & 0o111 else 0o644
        return ti

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tf:
        tf.add(market, arcname=market.name, recursive=False, filter=plain)
        for p in sorted(market.rglob("*"), key=lambda q: q.relative_to(market).as_posix()):
            arc = f"{market.name}/{p.relative_to(market).as_posix()}"
            tf.add(p, arcname=arc, recursive=False, filter=plain)
    with dest.open("wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=when, filename="") as gz:
        gz.write(buf.getvalue())


def release(market: Path, dest: Path) -> dict[str, str]:
    """Write both archives and a ``.sha256`` beside each (``shasum -a 256 -c`` reads it)."""
    plugin = market / "plugins" / "memlayer"
    ver = json.loads((plugin / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    zip_name, tar_name = archive_names(ver["version"])
    dest.mkdir(parents=True, exist_ok=True)
    write_zip(plugin, dest / zip_name)
    write_tar(market, dest / tar_name)
    digests = {}
    for name in (zip_name, tar_name):
        digests[name] = sha256(dest / name)
        (dest / (name + ".sha256")).write_text(f"{digests[name]}  {name}\n", encoding="utf-8")
        print(f"wrote {dest / name} — {(dest / name).stat().st_size / 1e6:.1f} MB")
        print(f"  sha256 {digests[name]}")
    return digests


def pin(ver: str, digest: str) -> None:
    """Point the repository's marketplace file at this version's zip, by address and SHA-256."""
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    for entry in data["plugins"]:
        if entry["name"] == "memlayer":
            entry["version"] = ver
            entry["source"] = {"source": "archive", "url": archive_url(ver), "sha256": digest}
    CATALOG.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"pinned {CATALOG.relative_to(REPO)} to {archive_url(ver)}")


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
    ap.add_argument(
        "--release", type=Path, metavar="DIR", help="also write the release archives into DIR"
    )
    ap.add_argument(
        "--pin",
        action="store_true",
        help="with --release: write the zip's address and SHA-256 into .claude-plugin/",
    )
    x = ap.parse_args(argv)
    if x.pin and (not x.release or x.no_runtime):
        ap.error("--pin goes with --release and a package that has its runtime")
    if x.verify:
        bad = verify(x.verify.resolve())
        print("\n".join(bad) if bad else f"{x.verify}: every file matches SHA256SUMS")
        return 1 if bad else 0
    market = build(x.out.resolve(), not x.no_runtime, x.runtime_tarball, x.cache.resolve())
    if x.release:
        digests = release(market, x.release.resolve())
        if x.pin:
            pin(version(), digests[archive_names(version())[0]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
