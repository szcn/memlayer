"""reembed: changing an index's embedding model, its backup and rollback, on temporary data."""

from __future__ import annotations

import json
import os
import sqlite3
import struct
from pathlib import Path

import pytest

from memlayer import common, memory, reembed, retrieval


# ---------------------------------------------------------------- helpers
def _index(db: Path, rows: int = 5, with_vector: int = 5, model: str | None = "nomic-embed-text",
           dim: int = 4) -> None:  # fmt: skip
    """A schema-4 index file with ``rows`` records, ``with_vector`` of them embedded."""
    db.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(db)
    c.executescript(
        """
        CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, mtime REAL, size INTEGER);
        CREATE TABLE IF NOT EXISTS records(id INTEGER PRIMARY KEY, path TEXT, kind TEXT, title TEXT,
            text TEXT, date TEXT, time TEXT, session TEXT, position INTEGER, vector BLOB);
        CREATE VIRTUAL TABLE IF NOT EXISTS words USING fts5(title, text, tokenize='unicode61');
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
        """
    )
    c.execute("PRAGMA user_version=4")
    for i in range(rows):
        vec = struct.pack(f"{dim}f", *([0.5] * dim)) if i < with_vector else None
        c.execute(
            "INSERT INTO records(path, kind, title, text, vector) VALUES (?, 'decision', ?, ?, ?)",
            (f"d{i}.md", f"title {i}", f"text {i}", vec),
        )
        c.execute("INSERT INTO words(title, text) VALUES (?, ?)", (f"title {i}", f"text {i}"))
    if model:
        c.execute("INSERT OR REPLACE INTO meta VALUES ('model', ?)", (model,))
    c.commit()
    c.close()


def _fake_indexer(db: Path, per_round: int = 1000, fail_first: bool = False):
    """Stands in for the engine's index step: adopts the model, embeds missing records."""
    calls = {"n": 0}

    def run(model: str, seconds: float) -> dict:
        calls["n"] += 1
        c = sqlite3.connect(db)
        held = c.execute("SELECT value FROM meta WHERE key='model'").fetchone()
        if not held or held[0] != model:  # another model's vectors are dropped, never relabelled
            c.execute("UPDATE records SET vector=NULL")
            c.execute("INSERT OR REPLACE INTO meta VALUES ('model', ?)", (model,))
            c.commit()
        if fail_first and calls["n"] == 1:
            c.close()
            raise KeyboardInterrupt  # the person stops the run half way
        ids = [
            r[0]
            for r in c.execute("SELECT id FROM records WHERE vector IS NULL LIMIT ?", (per_round,))
        ]
        vec = struct.pack("8f", *([0.25] * 8))
        c.executemany("UPDATE records SET vector=? WHERE id=?", [(vec, i) for i in ids])
        c.commit()
        c.close()
        return {}

    run.calls = calls
    return run


NO_WAIT = lambda data: 0.0  # noqa: E731


# ---------------------------------------------------------------- backup
def test_live_wal_database_is_backed_up_consistently(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _index(db)
    live = sqlite3.connect(db)
    live.execute("PRAGMA journal_mode=WAL")
    live.execute("INSERT INTO records(path, kind) VALUES ('late.md', 'decision')")
    live.commit()  # sits in the -wal file while the connection stays open
    try:
        counts = reembed.backup_database(db, tmp_path / "backups" / "copy.db")
    finally:
        live.close()
    assert counts["records"] == 6
    assert reembed.integrity(tmp_path / "backups" / "copy.db") == "ok"


# ---------------------------------------------------------------- reembed
def test_valid_index_on_the_target_model_makes_no_vector_again(tmp_path: Path) -> None:
    _index(tmp_path / "memory.db", model="bge-m3")
    run = _fake_indexer(tmp_path / "memory.db")
    res = reembed.reembed("bge-m3", data=tmp_path, dry_run=False, indexer=run, wait=NO_WAIT)
    assert res.ok and "nothing to do" in res.steps[0]
    assert run.calls["n"] == 0 and not (tmp_path / reembed.BACKUP_DIR).exists()


def test_an_index_already_on_the_named_model_keeps_it(tmp_path: Path) -> None:
    _index(tmp_path / "memory.db", model="nomic-embed-text")
    run = _fake_indexer(tmp_path / "memory.db")
    res = reembed.reembed(
        "nomic-embed-text:latest", data=tmp_path, dry_run=False, indexer=run, wait=NO_WAIT
    )
    assert res.ok and run.calls["n"] == 0
    assert reembed.vector_facts(tmp_path / "memory.db")["model"] == "nomic-embed-text"


def test_untagged_vectors_are_rebuilt_never_relabelled(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _index(db, model=None)  # vectors of a model nobody knows
    preview = reembed.reembed("bge-m3", data=tmp_path)
    assert preview.ok and preview.dry_run
    assert any("never relabelled" in n for n in preview.notes)
    assert reembed.vector_facts(db)["model"] is None  # the preview changed nothing
    res = reembed.reembed(
        "bge-m3", data=tmp_path, dry_run=False, indexer=_fake_indexer(db), wait=NO_WAIT
    )
    assert res.ok, res.errors
    f = reembed.vector_facts(db)
    assert f["model"] == "bge-m3" and f["dimensions"] == [8] and f["without_vector"] == 0
    backup = reembed.vector_facts(Path(res.backup))
    assert backup["model"] is None and backup["dimensions"] == [4]  # the backup is unchanged


def test_half_index_is_completed_in_bounded_rounds(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _index(db, rows=60, with_vector=10, model="bge-m3", dim=8)
    run = _fake_indexer(db, per_round=20)
    res = reembed.reembed("bge-m3", data=tmp_path, dry_run=False, indexer=run, wait=NO_WAIT)
    assert res.ok, res.errors
    assert run.calls["n"] == 2  # 50 missing → 30 → 10 (within the tolerance of 20)
    assert reembed.vector_facts(db)["without_vector"] <= reembed.VECTOR_TOLERANCE


def test_rounds_are_bounded_and_failure_is_reported(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _index(db, rows=200, with_vector=0, model="nomic-embed-text")
    run = _fake_indexer(db, per_round=10)
    res = reembed.reembed(
        "bge-m3", data=tmp_path, dry_run=False, indexer=run, wait=NO_WAIT, max_rounds=3
    )
    assert not res.ok and run.calls["n"] == 3
    assert "still without vector" in res.errors[0]
    assert (tmp_path / reembed.BACKUP_DIR / reembed.REEMBED_STATE).is_file()  # can continue


def test_interrupted_reembed_continues_with_the_first_backup(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _index(db, model="nomic-embed-text")
    with pytest.raises(KeyboardInterrupt):
        reembed.reembed(
            "bge-m3", data=tmp_path, dry_run=False, wait=NO_WAIT,
            indexer=_fake_indexer(db, fail_first=True),
        )  # fmt: skip
    state = json.loads((tmp_path / reembed.BACKUP_DIR / reembed.REEMBED_STATE).read_text())
    assert reembed.vector_facts(db)["without_vector"] == 5  # half done: vectors dropped
    res = reembed.reembed(
        "bge-m3", data=tmp_path, dry_run=False, indexer=_fake_indexer(db), wait=NO_WAIT
    )
    assert res.ok and res.resumed == 1 and res.backup == state["backup"]
    backups = list((tmp_path / reembed.BACKUP_DIR).glob("memory-*.db"))
    assert len(backups) == 1  # no second backup of the half-converted index
    assert reembed.vector_facts(backups[0])["model"] == "nomic-embed-text"
    assert not (tmp_path / reembed.BACKUP_DIR / reembed.REEMBED_STATE).exists()


def test_missing_model_and_silent_runtime_change_nothing(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _index(db)
    content = db.read_bytes()
    run = _fake_indexer(db)
    gone = reembed.reembed(
        "bge-m3", data=tmp_path, dry_run=False, indexer=run, model_available=lambda m: False
    )
    silent = reembed.reembed(
        "bge-m3", data=tmp_path, dry_run=False, indexer=run, model_available=lambda m: None
    )
    assert not gone.ok and "not installed" in gone.errors[0]
    assert not silent.ok and "does not answer" in silent.errors[0]
    assert run.calls["n"] == 0 and db.read_bytes() == content


def test_reembed_disk_space_and_concurrency(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _index(db)
    run = _fake_indexer(db)
    tight = reembed.reembed("bge-m3", data=tmp_path, dry_run=False, indexer=run, free=lambda p: 10)
    assert not tight.ok and "free disk space" in tight.errors[0]
    with reembed.exclusive(tmp_path / (memory.MAIN + reembed.LOCK_SUFFIX)):
        busy = reembed.reembed("bge-m3", data=tmp_path, dry_run=False, indexer=run, wait=NO_WAIT)
    assert not busy.ok and "another re-embedding is running" in busy.errors[0]
    assert run.calls["n"] == 0


def test_failed_probe_fails_the_run(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _index(db)
    res = reembed.reembed(
        "bge-m3", data=tmp_path, dry_run=False, indexer=_fake_indexer(db), wait=NO_WAIT,
        probe=lambda: False,
    )  # fmt: skip
    assert not res.ok and "probe" in res.errors[0]


def test_rollback_restores_the_previous_index(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _index(db, model="nomic-embed-text")
    res = reembed.reembed(
        "bge-m3", data=tmp_path, dry_run=False, indexer=_fake_indexer(db), wait=NO_WAIT
    )
    assert reembed.vector_facts(db)["model"] == "bge-m3"
    back = reembed.rollback(data=tmp_path, backup=Path(res.backup))
    assert back.ok, back.errors
    f = reembed.vector_facts(db)
    assert f["model"] == "nomic-embed-text" and f["dimensions"] == [4] and f["without_vector"] == 0
    kept = list((tmp_path / reembed.BACKUP_DIR).glob("memory-replaced-*.db"))
    assert len(kept) == 1 and reembed.vector_facts(kept[0])["model"] == "bge-m3"
    assert not reembed.rollback(data=tmp_path).ok  # nothing named, nothing pending


def test_no_index_yet_is_not_an_error(tmp_path: Path) -> None:
    res = reembed.reembed("bge-m3", data=tmp_path, dry_run=False)
    assert res.ok and "nothing to re-embed" in res.steps[0]


def test_wait_for_marks_waits_only_for_fresh_marks(tmp_path: Path) -> None:
    clock = {"t": 1000.0}
    mark = tmp_path / "runtime" / "embed-slow.bge-m3"
    mark.parent.mkdir()
    mark.write_text("")
    os.utime(mark, (995.0, 995.0))  # 5 s old; keeps embedding off for 35 s

    def sleep(s: float) -> None:
        clock["t"] += s

    waited = reembed.wait_for_marks(tmp_path, now=lambda: clock["t"], sleep=sleep)
    assert 29 <= waited <= 31
    assert reembed.wait_for_marks(tmp_path, now=lambda: clock["t"], sleep=sleep) == 0


def _engine_index(env: Path, monkeypatch: pytest.MonkeyPatch, model: str) -> Path:
    """An index the engine itself built with ``model`` (embedder replaced by the test one)."""
    decisions = env / "decisions"
    decisions.mkdir(exist_ok=True)
    (decisions / "2026-01-05-cache.md").write_text(
        "# Cache lifetime (2026-01-05)\n\nListing pages are cached for five minutes.\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MEMLAYER_DECISIONS_DIR", str(decisions))
    memory.index_store(memory.MAIN, 30, model=model)
    db = common.data_dir() / "memory.db"
    f = reembed.vector_facts(db)
    assert f["model"] == model and f["records"] >= 1 and f["without_vector"] == 0
    return db


def test_real_engine_adopts_the_model_through_the_default_indexer(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _engine_index(env, monkeypatch, "nomic-embed-text")
    res = reembed.reembed("bge-m3", dry_run=False, wait=NO_WAIT, model_available=lambda m: True)
    assert res.ok, res.errors
    f = reembed.vector_facts(db)
    assert f["model"] == "bge-m3" and f["without_vector"] == 0 and f["records"] >= 1


def test_real_engine_rebuilds_untagged_vectors(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine names its own model in an index without one; vectors of the same size as the
    target model's must still be made again, not passed on under its name."""
    db = _engine_index(env, monkeypatch, "nomic-embed-text")
    stale = struct.pack("64f", *([9.0] * 64))
    c = sqlite3.connect(db)
    c.execute("DELETE FROM meta WHERE key='model'")
    c.execute("UPDATE records SET vector=?", (stale,))
    c.commit()
    c.close()
    res = reembed.reembed("bge-m3", dry_run=False, wait=NO_WAIT, model_available=lambda m: True)
    assert res.ok, res.errors
    f = reembed.vector_facts(db)
    assert f["model"] == "bge-m3" and f["without_vector"] == 0
    c = sqlite3.connect(db)
    left = c.execute("SELECT count(*) FROM records WHERE vector=?", (stale,)).fetchone()[0]
    c.close()
    assert left == 0


# ---------------------------------------------------------------- command line
@pytest.fixture
def project_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The index of the current project's data root, as the command line finds it."""
    data = tmp_path / ".memlayer"
    _index(data / "memory.db")
    monkeypatch.setattr(common, "data_dir", lambda: data)
    return data / "memory.db"


def _runtime(monkeypatch: pytest.MonkeyPatch, models: list | None) -> None:
    monkeypatch.setattr(retrieval, "runtime_models", lambda timeout=1.0: models)


def test_command_line_previews_by_default(
    project_index: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _runtime(monkeypatch, ["bge-m3:latest"])
    content = project_index.read_bytes()
    assert reembed.main(["--model", "bge-m3", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["dry_run"] is True and out["destination"] == "bge-m3"
    assert project_index.read_bytes() == content
    assert not (project_index.parent / reembed.BACKUP_DIR).exists()
    # without --model: the model the index is meant to use, here the one it already has
    assert reembed.main([]) == 0
    assert "already uses nomic-embed-text" in capsys.readouterr().out


def test_the_command_line_checks_the_model_before_it_changes_an_index(
    project_index: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The runtime's own list is looked at first: a model that is not installed, or a runtime
    that does not answer, changes nothing."""
    content = project_index.read_bytes()
    _runtime(monkeypatch, ["other:latest"])
    assert reembed.main(["--model", "bge-m3", "--apply"]) == 1
    assert "is not installed" in capsys.readouterr().out
    _runtime(monkeypatch, None)
    assert reembed.main(["--model", "bge-m3", "--apply"]) == 1
    assert "does not answer; nothing was changed" in capsys.readouterr().out
    assert project_index.read_bytes() == content
    assert reembed.runtime_has("bge-m3") is None
    _runtime(monkeypatch, ["bge-m3:latest"])
    assert reembed.runtime_has("bge-m3") is True


def test_command_line_rollback(project_index: Path, capsys: pytest.CaptureFixture[str]) -> None:
    backup = project_index.parent / reembed.BACKUP_DIR / "memory-kept.db"
    reembed.backup_database(project_index, backup)
    _fake_indexer(project_index)("bge-m3", 1.0)
    assert reembed.main(["--rollback"]) == 1  # nothing named, nothing pending
    assert "no backup to restore" in capsys.readouterr().out
    assert reembed.main(["--rollback", "--backup", str(backup)]) == 0
    assert reembed.vector_facts(project_index)["model"] == "nomic-embed-text"
    for wrong in (["--rollback", "--apply"], ["--backup", str(backup)]):
        with pytest.raises(SystemExit):
            reembed.main(wrong)
