"""Change the embedding model of a search index safely (re-embedding), and put the previous
index back when wanted. It never runs on its own.

    python3 tools/memlayer/reembed.py --model bge-m3            # preview only, writes nothing
    python3 tools/memlayer/reembed.py --model bge-m3 --apply
    python3 tools/memlayer/reembed.py --rollback                # the backup of an unfinished run
    python3 tools/memlayer/reembed.py --rollback --backup <data root>/backups/<file>

The same options follow ``memory.py reembed`` and ``memlayer reembed``. Without ``--model`` the
target is the model the index is meant to use (the setting, else the index's own, else the
default). ``--store documents`` works on the index of the extra document sources instead of our
own records; ``--json`` prints the result as JSON.

What it guarantees:

* the default is a dry run; ``--apply`` is needed to write;
* the model must be installed in the local runtime, and free disk space is checked, before
  anything is written;
* one run at a time per index (a non-blocking file lock; the second run is refused);
* the live SQLite index is backed up with the backup API, never as a file, then checked with
  ``PRAGMA integrity_check`` and a per-table row count;
* vectors of another or an unknown model are made again, never relabelled and never mixed;
* indexing runs in a bounded number of rounds, and the result is verified;
* an interrupted run continues with the backup it made first;
* the backup is never deleted. Rollback restores the index from it and keeps the replaced index.

Standard library only; runs on Python 3.9.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import errno
import fcntl
import json
import os
import shutil
import sqlite3
import sys
import time
from collections.abc import Callable, Iterator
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

from . import common, memory  # noqa: E402

LOCK_SUFFIX = ".reembed.lock"
BACKUP_DIR = "backups"
REEMBED_STATE = "reembed-state.json"
SPACE_MARGIN = 1.10  # needed bytes × this, plus SPACE_FLOOR
SPACE_FLOOR = 8 * 1024 * 1024
COPY_ATTEMPTS = 3  # an index that changes while it is copied is copied again
MAX_ROUNDS = 8
VECTOR_TOLERANCE = 20  # records left without a vector (open sessions add records meanwhile)
SQLITE_SIDECARS = ("-wal", "-shm", "-journal")
UNKNOWN_MODEL = "an unknown model"


class ReembedError(Exception):
    """A refusal or a failed check."""


@dataclass
class Result:
    action: str
    ok: bool = True
    dry_run: bool = True
    source: str = ""
    destination: str = ""
    notes: list = field(default_factory=list)  # what changes for the person
    steps: list = field(default_factory=list)  # what was done, in order
    errors: list = field(default_factory=list)
    bytes_needed: int = 0
    bytes_free: int = 0
    resumed: int = 0  # 1: continued an earlier, interrupted run
    backup: str = ""

    def fail(self, msg: str) -> Result:
        self.ok = False
        self.errors.append(msg)
        return self


# ---------------------------------------------------------------- small tools
def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def free_bytes(p: Path) -> int:
    """Free space on the volume that will hold ``p`` (its nearest existing parent)."""
    q = p
    while not q.exists() and q != q.parent:
        q = q.parent
    return shutil.disk_usage(q).free


@contextlib.contextmanager
def exclusive(lock_path: Path) -> Iterator[None]:
    """One run at a time. A second caller is refused at once, it does not wait."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            if e.errno in (errno.EAGAIN, errno.EACCES):
                raise ReembedError(
                    f"another re-embedding is running (lock held: {lock_path})"
                ) from None
            raise
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _ro(db: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=120)


def table_counts(db: Path) -> dict:
    """Rows per ordinary table (FTS shadow tables are covered by integrity_check)."""
    c = _ro(db)
    try:
        names = [
            r[0]
            for r in c.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
                " AND sql NOT LIKE 'CREATE VIRTUAL%' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        return {n: c.execute(f'SELECT count(*) FROM "{n}"').fetchone()[0] for n in names}
    finally:
        c.close()


def integrity(db: Path) -> str:
    c = _ro(db)
    try:
        return str(c.execute("PRAGMA integrity_check").fetchone()[0])
    finally:
        c.close()


def backup_database(src: Path, dst: Path) -> dict:
    """A consistent copy of a (possibly live, WAL) database through the SQLite backup API, then
    checked. Returns the copy's row counts. Raises ReembedError when the copy is not sound."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    for stale in (tmp, *(tmp.with_name(tmp.name + s) for s in SQLITE_SIDECARS)):
        with contextlib.suppress(FileNotFoundError):
            stale.unlink()
    last = ""
    for _ in range(COPY_ATTEMPTS):
        s = _ro(src)
        d = sqlite3.connect(tmp)
        try:
            s.backup(d, sleep=0.05)
            d.commit()
            # the copy inherits WAL mode from a live source; some SQLite versions cannot open such
            # a file read-only without its side files. The copy is a plain single file.
            d.execute("PRAGMA journal_mode=DELETE").fetchone()
        finally:
            d.close()
            s.close()
        state = integrity(tmp)
        if state != "ok":
            raise ReembedError(f"copy of {src.name} failed its integrity check: {state[:120]}")
        copied, source = table_counts(tmp), table_counts(src)
        if copied == source:
            os.replace(tmp, dst)
            return copied
        last = f"row counts differ (copy {copied}, source {source})"
        tmp.unlink()
    raise ReembedError(
        f"{src.name} keeps changing while it is copied: {last}. Close the open sessions and retry."
    )


def vector_facts(db: Path) -> dict:
    """Read-only: record count, records without vector, distinct vector sizes, stored model.
    ``{}`` when there is no index yet; ``model`` is None when the index does not name one."""
    if not db.is_file():
        return {}
    c = _ro(db)
    try:
        tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "records" not in tables:
            return {}
        n, missing = c.execute("SELECT count(*), sum(vector IS NULL) FROM records").fetchone()
        sizes = c.execute(
            "SELECT DISTINCT length(vector)/4 FROM records WHERE vector IS NOT NULL"
        ).fetchall()
        row = None
        if "meta" in tables:
            row = c.execute("SELECT value FROM meta WHERE key='model'").fetchone()
        return {
            "records": n,
            "without_vector": int(missing or 0),
            "dimensions": sorted(r[0] for r in sizes),
            "model": row[0] if row else None,
        }
    finally:
        c.close()


def _drop_vectors(db: Path) -> None:
    c = sqlite3.connect(db, timeout=120)
    try:
        c.execute("UPDATE records SET vector=NULL WHERE vector IS NOT NULL")
        c.commit()
    finally:
        c.close()


def _same_model(a: str | None, b: str | None) -> bool:
    return bool(a) and bool(b) and a.split(":")[0] == b.split(":")[0]


def _default_indexer(store: str) -> Callable[[str, float], dict]:
    """One indexing round with the target model, through the engine's own index step."""

    def run(model: str, seconds: float) -> dict:
        return memory.index_store(store, seconds, model=model)

    return run


def _marks(data: Path) -> list:
    """(file, seconds it keeps embedding off) of the runtime marks; there is one "slow" mark per
    model, all with the same beginning."""
    down = data / common.DATA_FILES["embed_down"]
    slow = data / common.DATA_FILES["embed_slow"]
    out = [(down, memory.OLLAMA_DOWN_SECONDS + 5)]
    if slow.parent.is_dir():
        out += [(p, memory.OLLAMA_SLOW_SECONDS + 5) for p in slow.parent.glob(slow.name + "*")]
    return out


def wait_for_marks(
    data: Path,
    now: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    limit: float = 400.0,
) -> float:
    """Wait until no fresh "runtime slow / down" mark is left: with one in place an indexing
    round embeds nothing. Returns the seconds waited."""
    start = now()
    while now() - start < limit:
        pending = 0.0
        for mark, keep in _marks(data):
            with contextlib.suppress(OSError):
                pending = max(pending, keep - (now() - mark.stat().st_mtime))
        if pending <= 0:
            break
        sleep(min(5.0, pending))
    return now() - start


# ---------------------------------------------------------------- re-embedding
def reembed(
    model: str,
    store: str | None = None,
    *,
    dry_run: bool = True,
    data: Path | None = None,
    model_available: Callable[[str], bool | None] | None = None,
    indexer: Callable[[str, float], dict] | None = None,
    probe: Callable[[], bool] | None = None,
    free: Callable[[Path], int] = free_bytes,
    seconds: float = 1800.0,
    max_rounds: int = MAX_ROUNDS,
    tolerance: int = VECTOR_TOLERANCE,
    wait: Callable[[Path], float] | None = None,
) -> Result:
    """Change the embedding model of one index. Vectors of another model are dropped and made
    again by the engine; they are never relabelled and never mixed (one model, one dimension).

    ``model_available(model)``: True / False, or None when the runtime does not answer.
    ``probe()``: an optional end-to-end check (a real search or hook call) after indexing.
    The person's setting is not written here: the caller sets it after ``ok``.
    """
    store = store or memory.MAIN
    data = Path(data or common.data_dir())
    db = data / f"{store}.db"
    res = Result("reembed", dry_run=dry_run, source=str(db), destination=model)
    f = vector_facts(db)
    if not f:
        res.steps.append("nothing to re-embed: no index yet (the first index uses the new model)")
        return res
    held = f["model"]
    vectors = f["records"] - f["without_vector"]
    state_file = data / BACKUP_DIR / REEMBED_STATE
    state = _read_state(state_file)
    resuming = bool(
        state and state.get("store") == store and _same_model(state.get("model"), model)
    )
    if len(f["dimensions"]) > 1:
        res.notes.append(
            f"the index holds vectors of {len(f['dimensions'])} sizes {f['dimensions']}: "
            "mixed vectors are dropped and rebuilt"
        )
    elif _same_model(held, model) and f["without_vector"] <= tolerance and not resuming:
        res.steps.append(
            f"nothing to do: the index already uses {held} "
            f"({f['records']} record(s), {f['without_vector']} without vector); "
            "no vector is made again"
        )
        return res
    if not held and vectors:
        res.notes.append(
            "the index does not say which model its vectors belong to: they are rebuilt, "
            f"never relabelled as {model}"
        )
    if _same_model(held, model):
        res.notes.append(f"{f['without_vector']} record(s) lack a vector: only those are embedded")
    else:
        res.notes.append(
            f"{vectors} vector(s) of {held or UNKNOWN_MODEL} are dropped and "
            f"{f['records']} record(s) embedded with {model}"
        )
    res.notes.append(
        "sessions that are open keep working on word search until they restart; "
        "the previous index is kept as a backup"
    )
    available = model_available(model) if model_available else None
    if available is False:
        return res.fail(f"model '{model}' is not installed in the local runtime")
    if available is None:
        res.notes.append(
            "model availability could not be checked (the local runtime does not answer)"
            if model_available
            else "model availability was not checked"
        )
    size = db.stat().st_size
    res.bytes_needed = int(size * 2 * SPACE_MARGIN) + SPACE_FLOOR  # backup + regrown vectors
    res.bytes_free = free(data)
    if res.bytes_free < res.bytes_needed:
        return res.fail(
            f"not enough free disk space: {res.bytes_needed} bytes needed, {res.bytes_free} free"
        )
    if dry_run:
        res.steps.append("preview: nothing written")
        return res
    if available is None and model_available is not None:
        return res.fail("the local runtime does not answer; nothing was changed")
    indexer = indexer or _default_indexer(store)
    wait = wait or wait_for_marks
    try:
        with exclusive(data / (store + LOCK_SUFFIX)):
            if resuming and Path(state["backup"]).is_file():
                res.backup = state["backup"]
                res.resumed = 1
                res.steps.append(f"continuing an interrupted run; backup kept: {res.backup}")
            else:
                backup = data / BACKUP_DIR / f"{store}-{_now()}.db"
                backup_database(db, backup)
                res.backup = str(backup)
                _write_state(
                    state_file,
                    {"store": store, "model": model, "backup": res.backup, "previous": held},
                )
                res.steps.append(f"backup: {res.backup}")
            if not held and vectors:
                # the engine writes its own model into an index that names none: without this the
                # unknown vectors would pass as the target model's
                _drop_vectors(db)
            for n in range(1, max(1, max_rounds) + 1):
                waited = wait(data)
                if waited >= 1:
                    res.steps.append(f"waited {int(waited)} s for the runtime marks to expire")
                indexer(model, seconds)
                now = vector_facts(db)
                left = now["without_vector"]
                res.steps.append(f"index round {n}: {left} record(s) without vector")
                if left <= tolerance and _same_model(now["model"], model):
                    break
            final = vector_facts(db)
            problems = []
            if not _same_model(final["model"], model):
                problems.append(f"stored model is {final['model']}, expected {model}")
            if len(final["dimensions"]) > 1:
                problems.append(f"vectors of several sizes: {final['dimensions']}")
            if final["without_vector"] > tolerance:
                problems.append(f"{final['without_vector']} record(s) still without vector")
            if integrity(db) != "ok":
                problems.append("integrity check failed")
            if not problems and probe is not None and not probe():
                problems.append("the end-to-end probe found nothing")
            if problems:
                return res.fail(
                    "verification failed: "
                    + "; ".join(problems)
                    + ". The index is usable for word search. Run again to continue, or roll back."
                )
            res.steps.append(
                f"verified: model {final['model']}, {final['records']} record(s), "
                f"{final['without_vector']} without vector"
            )
            state_file.unlink()
    except ReembedError as e:
        return res.fail(str(e))
    return res


def _read_state(p: Path) -> dict | None:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) and d.get("backup") else None


def _write_state(p: Path, d: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def rollback(
    store: str | None = None, *, data: Path | None = None, backup: Path | None = None
) -> Result:
    """Put the index back from its backup (the backup of an unfinished run, or one named). The
    replaced index is kept next to it. The model setting is the caller's to put back."""
    store = store or memory.MAIN
    data = Path(data or common.data_dir())
    db = data / f"{store}.db"
    res = Result("rollback reembed", dry_run=False, destination=str(db))
    state_file = data / BACKUP_DIR / REEMBED_STATE
    state = _read_state(state_file)
    if backup is None and state and state.get("store") == store:
        backup = Path(state["backup"])
    if backup is None or not Path(backup).is_file():
        return res.fail("no backup to restore: give one with --backup (see the backups folder)")
    try:
        with exclusive(data / (store + LOCK_SUFFIX)):
            if integrity(Path(backup)) != "ok":
                return res.fail(f"the backup fails its integrity check: {backup}")
            if db.is_file():
                aside = data / BACKUP_DIR / f"{store}-replaced-{_now()}.db"
                backup_database(db, aside)
                res.steps.append(f"kept the replaced index: {aside}")
            restored = db.with_name(db.name + ".restore")
            backup_database(Path(backup), restored)
            for side in SQLITE_SIDECARS:
                with contextlib.suppress(FileNotFoundError):
                    db.with_name(db.name + side).unlink()
            os.replace(restored, db)
            res.backup = str(backup)
            res.steps.append(f"restored {db.name} from {backup}")
            if state and state.get("previous"):
                res.notes.append(f"set the model setting back to {state['previous']}")
            with contextlib.suppress(FileNotFoundError):
                state_file.unlink()
    except ReembedError as e:
        return res.fail(str(e))
    return res


# ---------------------------------------------------------------- command line
def human_text(res: Result) -> str:
    head = f"{res.action}: " + ("preview (nothing written)" if res.dry_run else "applied")
    lines = [head if res.ok else f"{res.action}: REFUSED / FAILED"]
    if res.source:
        lines.append(f"  from: {res.source}")
    if res.destination:
        lines.append(f"  to:   {res.destination}")
    if res.bytes_needed:
        lines.append(f"  disk: {res.bytes_needed} bytes needed, {res.bytes_free} free")
    lines += [f"  note: {n}" for n in res.notes]
    lines += [f"  step: {s}" for s in res.steps]
    lines += [f"  error: {e}" for e in res.errors]
    return "\n".join(lines)


def runtime_has(model: str) -> bool | None:
    """Is ``model`` installed in the local embedding runtime? None when it does not answer. A
    look at its list only: no model is asked or downloaded."""
    from . import retrieval

    names = retrieval.runtime_models()
    if names is None:
        return None
    return any(n == model or n.split(":")[0] == model.split(":")[0] for n in names)


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="reembed", description="Change the embedding model of a search index safely."
    )
    ap.add_argument("--model", help="target model (default: the one the index is meant to use)")
    ap.add_argument("--store", choices=(memory.MAIN, memory.DOCS), default=memory.MAIN)
    ap.add_argument("--apply", action="store_true", help="write (default: preview only)")
    ap.add_argument("--rollback", action="store_true", help="restore the index from its backup")
    ap.add_argument("--backup", help="with --rollback: the backup file to restore")
    ap.add_argument("--json", action="store_true")
    x = ap.parse_args(argv)
    if x.rollback and (x.model or x.apply):
        ap.error("--rollback restores at once; it takes no --model or --apply")
    if x.backup and not x.rollback:
        ap.error("--backup is only for --rollback")
    if x.rollback:
        res = rollback(x.store, backup=Path(x.backup) if x.backup else None)
    else:
        model = x.model or memory.embed_model(x.store)
        res = reembed(model, x.store, dry_run=not x.apply, model_available=runtime_has)
    print(json.dumps(asdict(res), ensure_ascii=False, indent=2) if x.json else human_text(res))
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
