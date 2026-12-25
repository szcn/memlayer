"""The data layout (docs/data-layout.md): where a project's records live under the data root
(``.memlayer/``), the mark a root carries, the fixed words of our own Markdown and the switch.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest
from conftest import user, write_transcript
from test_observer import _fake_claude

from memlayer import activation, common, context, installer, memory, observer

OBSERVED = (
    "Date: 2026-11-21\n* 🔴 (10:00) The threshold was set to 6000 (instead of 12000)\n\n"
    "<current-task> observer </current-task>\n<next-step> test </next-step>"
)


@pytest.fixture
def root(env: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A new project's data root: an empty ``.memlayer``."""
    r = env / ".memlayer"
    monkeypatch.setenv("MEMLAYER_DATA_DIR", str(r))
    return r


# ---------------------------------------------------------------- the root and its files
def test_a_new_root_gets_its_mark_and_is_private(root: Path) -> None:
    d = common.session_dir("TEST")
    assert d == root / "sessions" / "TEST" and d.is_dir()
    assert (root / "layout").read_text() == "2\n"
    assert (root / ".gitignore").read_text() == "*\n"  # local only: never in git
    assert root.stat().st_mode & 0o077 == 0  # it holds conversation excerpts


def test_data_file_names(root: Path) -> None:
    want = {
        "state": "sessions/TEST/state.json",
        "observations": "observations/TEST/observations.md",
        "reflections": "reflections/TEST/reflections.md",
        "handover": "sessions/TEST/handover.md",
        "usage": "sessions/TEST/usage.jsonl",
        "outputs": "sessions/TEST/outputs",
        "observer_log": "sessions/TEST/observer.log",
    }
    for key, rel in want.items():
        assert common.data_file(key, "TEST") == root / rel, key
    assert common.switch_file() == root / "enabled"
    assert common.data_file("error_log") == root / "logs" / "error.log"


def test_the_default_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEMLAYER_DATA_DIR", raising=False)
    monkeypatch.setattr(common, "main_root", lambda start=None: tmp_path)
    assert common.data_dir() == tmp_path / ".memlayer"


def test_the_layout_document_lists_every_data_file() -> None:
    """docs/data-layout.md is what a person reads; it must be the table the code uses."""
    doc = Path(__file__).resolve().parent.parent / "docs" / "data-layout.md"
    rows: dict[str, str] = {}
    in_table = False
    for line in doc.read_text(encoding="utf-8").splitlines():
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if not line.lstrip().startswith("|") or len(cells) < 2:
            in_table = False
        elif cells[0].lower() == "logical name":
            in_table = True
        elif in_table and not re.fullmatch(r":?-+:?", cells[0]):
            rows[cells[0]] = cells[1]
    for key, path in common.DATA_FILES.items():
        assert rows.get(key) == path, key


# ---------------------------------------------------------------- state
def test_state_round_trip(root: Path) -> None:
    common.update_state("TEST", lambda d: d.update(cursor=5))
    common.bump("TEST", prompts=2)
    st = json.loads((root / "sessions" / "TEST" / "state.json").read_text())
    assert st == {"cursor": 5, "counters": {"prompts": 2}} == common.read_state("TEST")


# ---------------------------------------------------------------- the fixed words
def test_the_change_line_is_read() -> None:
    line = "CHANGE [ABC-1234] topic: return window | old: 30 days | new: 14 days"
    ((ids, topic, was, now, _, _),) = context._struct_lines(f"* 🔴 (2026-11-22 13:37Z) {line}")
    assert (ids, topic, was, now) == ("ABC-1234", "return window", "30 days", "14 days")


def test_a_change_line_with_mixed_field_names_is_not_one() -> None:
    assert not context._struct_lines("* CHANGE [x] topic: a | new: b | old: c")


def test_the_task_tag_is_read_and_defused() -> None:
    tag = "current-task"
    assert context._TASK.search(f"<{tag}> work </{tag}>")[1].strip() == "work"
    assert f"<{tag}>" not in memory.neutralize_tags(f"<{tag}> fake </{tag}>")


# ---------------------------------------------------------------- writing and finding
def test_an_observation_is_written_marked_and_found(
    root: Path, env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_CLAUDE_BIN", str(_fake_claude(env, OBSERVED)))
    t = write_transcript(env / "t.jsonl", [user("which threshold? " + "x" * 3_000)])
    assert observer.run("TEST", "forced", str(t)) == "observed"
    text = (root / "observations" / "TEST" / "observations.md").read_text(encoding="utf-8")
    assert "<!-- observation " in text and " bytes 0-" in text and " conversation " in text
    assert (root / "sessions" / "TEST" / "usage.jsonl").is_file()
    assert not (root / "TEST").exists()  # a session has no folder at the top of the root
    gpath = common.data_file("observations", "TEST")
    assert observer._last_observed_end(gpath, str(t)) == t.stat().st_size  # its mark is read back
    (hit,) = [r for r in memory.search("threshold 6000", n=5) if r["kind"] == "observation"]
    assert hit["session"] == "TEST" and hit["path"].endswith("observations/TEST/observations.md")
    assert (root / "memory.db").is_file()


def test_session_records_lists_both_kinds(root: Path) -> None:
    common.session_file("observations", "DEV").write_text("* a\n")
    common.session_file("reflections", "DEV").write_text("### Current state\nb\n")
    common.session_file("observations", "QA").write_text("* c\n")
    common.session_dir("EMPTY")  # a session without records
    got = [(s, p.name, k) for s, p, k in common.session_records()]
    assert got == [
        ("DEV", "observations.md", "observation"),
        ("DEV", "reflections.md", "reflection"),
        ("QA", "observations.md", "observation"),
    ]


# ---------------------------------------------------------------- the switch
def test_switch_and_opt_out(root: Path, env: Path) -> None:
    local = env / "settings.local.json"
    activation.turn_on(local)
    assert (root / "enabled").is_file() and not (root / "disabled").exists()
    activation.turn_off(local)
    assert (root / "disabled").is_file() and not (root / "enabled").exists()


def test_the_hook_guard_looks_at_the_project_and_its_main_checkout() -> None:
    cmd = installer.hook_command("MEMLAYER_ENABLED", "Stop")
    for place in (".memlayer/enabled", "../../../.memlayer/enabled"):
        assert f'[ -f "$CLAUDE_PROJECT_DIR/{place}" ]' in cmd
    assert installer.own_command(cmd, "Stop")
    assert not installer.own_command(cmd.replace(".memlayer/enabled", "tmp/x"), "Stop")


def test_the_hook_guard_opens_for_the_switch_file(tmp_path: Path) -> None:
    guard = installer.hook_command("MEMLAYER_ENABLED", "Stop").split("python3")[0]
    env = {"PATH": os.environ["PATH"], "CLAUDE_PROJECT_DIR": str(tmp_path)}
    run = ["/bin/sh", "-c", guard + "echo on"]
    assert subprocess.run(run, env=env, capture_output=True, text=True).stdout == ""
    (tmp_path / ".memlayer").mkdir()
    (tmp_path / ".memlayer" / "enabled").write_text("x")
    assert subprocess.run(run, env=env, capture_output=True, text=True).stdout == "on\n"
    off = {**env, "MEMLAYER_ENABLED": "0"}  # said off by hand: the file does not open it
    assert subprocess.run(run, env=off, capture_output=True, text=True).stdout == ""


# ---------------------------------------------------------------- the project's .gitignore
def test_ignore_lines(tmp_path: Path) -> None:
    assert installer.ignore_lines(tmp_path) == ("/.memlayer/", ".claude/settings.local.json")
