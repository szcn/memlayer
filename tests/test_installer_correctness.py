"""Correctness of the profile, the extra documents and install / uninstall in edge cases: broken
or changed profiles, sources only one process names, hooks edited by hand, byte-for-byte undo."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import pytest

from memlayer import common, context, hooks, installer, memory, profile


def _project(tmp_path: Path, name: str = "project") -> Path:
    p = tmp_path / name
    (p / ".claude").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(p)], check=True)
    return p


def _memory_hooks(s: dict) -> list[str]:
    return [
        h["command"]
        for lst in s.get("hooks", {}).values()
        for e in lst
        for h in e.get("hooks", [])
        if "tools/memlayer/hooks.py" in h.get("command", "")
    ]


def _src(tmp_path: Path, files: dict[str, str]) -> Path:
    src = tmp_path / "guide"
    src.mkdir(exist_ok=True)
    for name, text in files.items():
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        (src / name).write_text(text, encoding="utf-8")
    return src


def _documents(c) -> int:  # noqa: ANN001
    return c.execute("SELECT COUNT(DISTINCT path) FROM records WHERE kind='document'").fetchone()[0]


@pytest.fixture
def clean_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "no-gitconfig"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "no-xdg"))


# ---------------------------------------------------------------- a broken profile
def test_a_broken_profile_makes_the_hook_do_nothing_and_log(
    env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "memlayer.json"
    cfg.write_text("<<<<<<< HEAD\n{}\n", encoding="utf-8")
    monkeypatch.setenv("MEMLAYER_CONFIG", str(cfg))
    monkeypatch.setattr(
        "sys.stdin", io.StringIO(json.dumps({"session_id": "abc", "source": "startup"}))
    )
    assert hooks.main(["SessionStart"]) == 0
    assert capsys.readouterr().out == ""
    log = common.data_file("error_log")
    assert log.is_file() and "memlayer.json" in log.read_text(encoding="utf-8")


def test_index_refuses_a_broken_profile(
    env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "memlayer.json"
    cfg.write_text("{ broken", encoding="utf-8")
    monkeypatch.setenv("MEMLAYER_CONFIG", str(cfg))
    assert memory.main(["index"]) == 1


# ---------------------------------------------------------------- another process's sources
def test_a_hook_without_the_source_keeps_the_documents(
    env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _src(tmp_path, {"a.md": "# A\n\nzebra\n", "b.md": "# B\n\ntiger\n"})
    monkeypatch.setenv("MEMLAYER_EXTRA_SOURCES", str(src))
    c = memory.connect(memory.DOCS)  # documents live in documents.db
    memory.index_update(c, vector_budget_s=0)
    assert _documents(c) == 2
    monkeypatch.delenv("MEMLAYER_EXTRA_SOURCES")
    memory.index_update(c, vector_budget_s=0)  # a hook of a process without the setting
    assert _documents(c) == 2
    memory.index_update(c, vector_budget_s=0, max_docs=None)  # ``index``: the person's own view
    assert _documents(c) == 0


def test_a_deleted_document_goes_from_the_index_in_a_hook(
    env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _src(tmp_path, {"a.md": "# A\n\nzebra\n", "b.md": "# B\n\ntiger\n"})
    monkeypatch.setenv("MEMLAYER_EXTRA_SOURCES", str(src))
    c = memory.connect(memory.DOCS)
    memory.index_update(c, vector_budget_s=0)
    (src / "a.md").unlink()
    memory.index_update(c, vector_budget_s=0)
    assert _documents(c) == 1


# ---------------------------------------------------------------- documents do not push
def test_a_document_never_pushes_a_decision_change(
    env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    common.session_file("observations", "QA").write_text(
        "## 2026-11-24\n\n* 🔴 (08:00) Return period 30 days; the return form follows it.\n",
        encoding="utf-8",
    )
    src = _src(
        tmp_path,
        {
            "returns.md": "# Return policy\n\nReturn period 14 days (instead of 30 days) was a "
            "draft; the draft was rejected, the return period of 30 days holds.\n"
        },
    )
    monkeypatch.setenv("MEMLAYER_EXTRA_SOURCES", str(src))
    dc = memory.connect(memory.DOCS)
    memory.index_update(dc, vector_budget_s=0)
    assert _documents(dc) == 1
    c = memory.connect()  # the index the hooks push from
    memory.index_update(c, vector_budget_s=0)
    assert _documents(c) == 0
    # a document row inside the memory index itself: the filter must hold there too. Control: the
    # same text as a decision does push, so it is the kind that keeps the document out.
    text = dc.execute("SELECT title, text FROM records WHERE kind='document'").fetchone()
    for kind, path in (
        ("document", str(src / "returns.md")),
        ("decision", str(src / "decision.md")),
    ):
        cur = c.execute(
            "INSERT INTO records(path, kind, title, text, date, time, session, position)"
            " VALUES(?,?,?,?,?,?,?,0)",
            (path, kind, text[0], text[1], "2026-11-24", "", ""),
        )
        c.execute(
            "INSERT INTO words(rowid, title, text) VALUES(?,?,?)",
            (cur.lastrowid, memory.fold(text[0]), memory.fold(text[1])),
        )
    c.commit()
    kinds = [ch[1]["kind"] for ch in context._changes(c, "QA", [])]
    assert "decision" in kinds
    assert "document" not in kinds


# ---------------------------------------------------------------- partial install
def test_a_skipped_file_is_not_up_to_date_and_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = _project(tmp_path)
    installer.install(p)
    (p / "tools" / "memlayer" / "common.py").write_text("# local change\n")
    manifest = json.loads((p / installer.MANIFEST_REL).read_text())
    manifest["files"]["tools/memlayer/memory.py"] = "0" * 64  # the package moved on
    (p / installer.MANIFEST_REL).write_text(json.dumps(manifest))
    assert installer.main("install", p) == 3
    out = capsys.readouterr().out
    assert "up to date" not in out and "INCOMPLETE" in out


# ---------------------------------------------------------------- a folder that changes its kind
def test_a_folder_that_becomes_the_decision_folder_is_reindexed(
    env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _src(tmp_path, {"adr-1.md": "# ADR 1\n\nDecision: the queue runs on Redis.\n"})
    monkeypatch.delenv("MEMLAYER_DECISIONS_DIR")
    monkeypatch.setenv("MEMLAYER_EXTRA_SOURCES", str(src))
    dc = memory.connect(memory.DOCS)
    memory.index_update(dc, vector_budget_s=0)
    assert _documents(dc) == 1
    monkeypatch.setenv("MEMLAYER_DECISIONS_DIR", str(src))  # still a source too: ours wins
    c = memory.connect()
    memory.index_update(c, vector_budget_s=0)
    kinds = {r[0] for r in c.execute("SELECT kind FROM records WHERE path LIKE ?", (f"{src}%",))}
    assert kinds == {"decision"}
    memory.index_update(dc, vector_budget_s=0)  # a bounded call (search) already drops it
    assert _documents(dc) == 0


# ---------------------------------------------------------------- skipped documents are told
def test_index_and_status_tell_skipped_documents(
    env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    src = _src(
        tmp_path,
        # a document about a password topic (password-reset.md) is indexed; a file named only as
        # a password list stays out
        {"general.md": "# General\n\ntext\n", "passwords.md": "# Passwords\n\nSMS\n"},
    )
    monkeypatch.setenv("MEMLAYER_EXTRA_SOURCES", str(src))
    monkeypatch.setenv("MEMLAYER_EMBED", "off")
    assert memory.main(["index", "--seconds", "0"]) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert sum(out["skipped_documents"].values()) == 1
    memory.main(["status"])
    assert "Skipped documents" in capsys.readouterr().out


# ---------------------------------------------------------------- the name of a background job
def test_a_background_session_in_another_project_does_not_take_the_env_name(
    env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "memlayer.json"
    cfg.write_text(json.dumps({"version": 2, "session_names": False}), encoding="utf-8")
    monkeypatch.setenv("MEMLAYER_CONFIG", str(cfg))
    monkeypatch.setenv("MEMLAYER_SESSION", "QA")
    monkeypatch.setenv("CLAUDE_JOB_DIR", str(tmp_path / "job"))
    assert common.session_name({"session_id": "12345678-aaaa"}) == "s-12345678"
    monkeypatch.delenv("CLAUDE_JOB_DIR")
    assert common.session_name({"session_id": "12345678-aaaa"}) == "QA"


# ---------------------------------------------------------------- a hook deleted by hand
def test_a_hook_deleted_by_hand_then_reinstalled_leaves_no_dead_hook(tmp_path: Path) -> None:
    p = _project(tmp_path)
    installer.install(p)
    sp = p / ".claude" / "settings.json"
    s = json.loads(sp.read_text())
    s["hooks"].pop("Stop")
    sp.write_text(json.dumps(s, indent=2))
    installer.install(p)
    rep = installer.uninstall(p)
    assert not sp.exists() or _memory_hooks(json.loads(sp.read_text())) == []
    assert not any("not found" in w for w in rep.warnings)


# ---------------------------------------------------------------- byte for byte
def test_uninstall_leaves_settings_and_gitignore_byte_for_byte(
    tmp_path: Path, clean_git: None
) -> None:
    p = _project(tmp_path)
    settings = '{\n    "model": "x",\n    "hooks": {\n        "Stop": []\n    }\n}'
    (p / ".claude" / "settings.json").write_text(settings)
    (p / ".gitignore").write_bytes(b"node_modules/\r\ndist/")
    installer.install(p)
    assert (p / ".claude" / "settings.json").read_text().startswith('{\n    "model"')
    installer.uninstall(p)
    assert (p / ".claude" / "settings.json").read_text() == settings
    assert (p / ".gitignore").read_bytes() == b"node_modules/\r\ndist/"


# ---------------------------------------------------------------- one switch, one answer
def test_only_one_switch_name_is_read(
    env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A profile that names another switch variable: the name is not taken, the hooks' shell
    guard and ``enabled`` both read ``MEMLAYER_ENABLED``."""
    cfg = tmp_path / "p.json"
    cfg.write_text(json.dumps({"enable_var": "OTHER_SWITCH"}))
    monkeypatch.setenv("MEMLAYER_CONFIG", str(cfg))
    assert profile.enable_var() == "MEMLAYER_ENABLED"
    monkeypatch.setenv("OTHER_SWITCH", "0")
    assert common.enabled()  # MEMLAYER_ENABLED=1 (conftest)
    monkeypatch.setenv("OTHER_SWITCH", "1")
    monkeypatch.setenv("MEMLAYER_ENABLED", "0")
    assert not common.enabled()


# ---------------------------------------------------------------- settings and names are read
def test_the_team_file_and_claude_bin_settings_are_read(
    env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_TEAM_FILE", str(tmp_path / "ekip.md"))
    assert common.team_file() == tmp_path / "ekip.md"
    monkeypatch.setenv("MEMLAYER_CLAUDE_BIN", "/x/other-claude")
    assert profile.setting("CLAUDE_BIN") == "/x/other-claude"


def test_an_env_named_document_stays_out(env: Path, tmp_path: Path) -> None:
    src = _src(tmp_path, {"prod.env.md": "API=1\n", "rule.md": "# R\n\ntext\n"})
    assert [f.name for f in memory.doc_files(src)] == ["rule.md"]


def test_status_line_labels_are_english_terms(env: Path) -> None:
    from memlayer import statusline

    full = statusline.line(
        {
            "session_id": "abc",
            "context_window": {"total_input_tokens": 182_000, "used_percentage": 18},
        }
    )
    assert "memory on" in full and "context 182K (18%)" in full and "observation 0" in full
    assert {ch for ch in full if not ch.isascii()} <= {"·"}


def test_search_hint_points_to_memory_search(env: Path) -> None:
    out = context.session_start({"session_id": "abc", "source": "resume"})
    ctx = out["hookSpecificOutput"]["additionalContext"] if out else ""
    assert "memory.py search" in ctx and "memory-search" in ctx


# ---------------------------------------------------------------- what is ours, what is theirs
def test_an_update_prunes_what_it_emptied(tmp_path: Path) -> None:
    """Files of ours that go take their bytecode and their emptied, recorded folders along;
    a folder holding anything else stays."""
    p = _project(tmp_path)
    a = p / "tools" / "memlayer" / "instructions"
    b = p / "tools" / "memlayer" / "templates"
    for d in (a, b, a.parent / "__pycache__"):
        d.mkdir(parents=True)
    gone = [a.parent / "dropped.py", a / "dropped.md", b / "x.md"]
    for f in gone:
        f.write_text("x\n")
    (a.parent / "__pycache__" / "dropped.cpython-39.pyc").write_bytes(b"\0")
    (a.parent / "__pycache__" / "other.cpython-39.pyc").write_bytes(b"\0")
    (b / "their-note.md").write_text("mine\n")
    recorded = {
        "tools",
        "tools/memlayer",
        "tools/memlayer/instructions",
        "tools/memlayer/templates",
    }
    installer._prune_after(p, [f for f in gone if not f.unlink()], recorded)
    assert not a.exists()  # emptied and ours: gone
    assert (b / "their-note.md").is_file()  # holds a person's file: stays
    pyc = sorted(f.name for f in (a.parent / "__pycache__").iterdir())
    assert pyc == ["other.cpython-39.pyc"]  # only the bytecode of what we removed went


def test_a_persons_hook_that_only_mentions_our_path_is_theirs(tmp_path: Path) -> None:
    """A command that merely names the hook script (a note, a file test) is not a memory
    hook: install leaves it in place beside ours, uninstall leaves it behind."""
    p = _project(tmp_path)
    note = "echo 'reminder: tools/memlayer/hooks.py Stop was checked' >> notes.txt"
    probe = "test -f tools/memlayer/hooks.py PreCompact_marker || true"
    settings = {
        "hooks": {
            "Stop": [{"hooks": [{"type": "command", "command": note}]}],
            "PreCompact": [{"hooks": [{"type": "command", "command": probe}]}],
        }
    }
    sp = p / ".claude" / "settings.json"
    sp.write_text(json.dumps(settings))

    def commands(event: str) -> list[str]:
        entries = json.loads(sp.read_text()).get("hooks", {}).get(event, [])
        return [h["command"] for e in entries for h in e["hooks"]]

    assert not installer.install(p).errors
    assert note in commands("Stop") and probe in commands("PreCompact")
    assert any(installer.own_command(c, "Stop") for c in commands("Stop"))  # ours is beside it
    installer.uninstall(p)
    assert commands("Stop") == [note] and commands("PreCompact") == [probe]
