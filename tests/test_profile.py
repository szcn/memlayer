"""The project profile (``.claude/memlayer.json``) and the setting names.

* Settings are read under their ``MEMLAYER_*`` names only.
* The board, session names, progress notes and the session log follow the profile: on by
  default, off where the file says ``false``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import FULL_PROFILE

from memlayer import common, context, profile

RECORDING_OFF = {
    "version": 2,
    "board": False,
    "session_names": False,
    "progress_notes": False,
    "session_log": False,
}


def _without_recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **over: object) -> Path:
    """A project whose profile turns the four recording parts off, plus ``over``."""
    cfg = tmp_path / "memlayer.json"
    cfg.write_text(json.dumps({**RECORDING_OFF, **over}), encoding="utf-8")
    monkeypatch.setenv("MEMLAYER_CONFIG", str(cfg))
    return cfg


# ---------------------------------------------------------------- setting names
def test_data_dir_follows_the_setting(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert common.data_dir() == env / "data"  # MEMLAYER_DATA_DIR (conftest)
    monkeypatch.setenv("MEMLAYER_DATA_DIR", str(env / "other"))
    assert common.data_dir() == env / "other"


@pytest.mark.parametrize(
    "key",
    [
        "ENABLED",
        "DATA_DIR",
        "DECISIONS_DIR",
        "TEAM_FILE",
        "EMBED",
        "CLAUDE_BIN",
        "OBSERVER_PROCESS",
    ],
)
def test_a_setting_is_read_under_its_memlayer_name_only(
    key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only ``MEMLAYER_<KEY>`` is read: the same key under another prefix says nothing."""
    assert key in profile.SETTINGS
    monkeypatch.delenv("MEMLAYER_" + key, raising=False)
    monkeypatch.setenv("OTHER_" + key, "x")
    monkeypatch.setenv(key, "x")
    assert profile.setting(key) == ""
    monkeypatch.setenv("MEMLAYER_" + key, " y ")
    assert profile.setting(key) == "y"


def test_observer_mark_is_seen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEMLAYER_OBSERVER_PROCESS", raising=False)
    assert not common.is_observer()
    monkeypatch.setenv("MEMLAYER_OBSERVER_PROCESS", "1")
    assert common.is_observer()
    assert common.OBSERVER_VARS == ("MEMLAYER_OBSERVER_PROCESS",)


def test_enabled_by_the_variable_and_an_explicit_zero_beats_the_file(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MEMLAYER_ENABLED")
    assert not common.enabled()
    monkeypatch.setenv("MEMLAYER_ENABLED", "1")
    assert common.enabled()
    common.switch_file().parent.mkdir(parents=True, exist_ok=True)
    common.switch_file().write_text("")
    monkeypatch.setenv("MEMLAYER_ENABLED", "0")
    assert not common.enabled()


def test_embed_off_tries_no_request(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from memlayer import memory

    monkeypatch.setattr(common, "open_local", lambda *a, **k: pytest.fail("a request was tried"))
    monkeypatch.setenv("MEMLAYER_EMBED", "off")
    assert memory.embed_http(["x"], "p", timeout=0.01) is None
    assert not common.data_file("embed_down").exists()


# ---------------------------------------------------------------- the profile
def test_what_the_profile_file_says_is_used() -> None:
    cfg = profile.config()
    assert cfg == {**profile.DEFAULTS, **FULL_PROFILE}
    assert cfg["enable_var"] == "MEMLAYER_ENABLED"
    assert cfg["board"] and cfg["session_names"] and cfg["progress_notes"]
    assert cfg["decisions_dir"] == "docs/decisions"
    assert cfg["team_file"] == "docs/memlayer/knowledge.md"


def test_paths_named_by_settings_are_used(env: Path) -> None:
    assert common.board_path() == env / "board.md"
    assert common.progress_dir() == env / "progress"
    assert common.identity_dir() == env / "names"
    assert common.decision_dir() == env / "decisions"
    assert common.team_file() == env / "knowledge.md"


def test_without_a_profile_file_the_features_live_under_the_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No file means the defaults: the features are on and need nothing set up."""
    monkeypatch.setenv("MEMLAYER_CONFIG", str(tmp_path / "missing.json"))
    for k in ("MEMLAYER_BOARD_FILE", "MEMLAYER_PROGRESS_DIR", "MEMLAYER_NAMES_DIR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("MEMLAYER_DECISIONS_DIR", raising=False)
    root = tmp_path / ".memlayer"
    monkeypatch.setenv("MEMLAYER_DATA_DIR", str(root))
    assert common.board_path() == root / "sessions" / "board.md"
    assert common.progress_dir() == root / "progress"
    assert common.identity_dir() == root / "sessions" / "names"
    assert common.decision_dir() is None  # a decision folder is the project's to name
    assert common.is_board_path("/x/board.md") and not common.is_board_path("/x/notes.md")
    assert profile.enable_var() == "MEMLAYER_ENABLED"


def test_path_settings_do_not_switch_parts_on_elsewhere(
    env: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A profile that has the board, session names and progress notes off: an inherited
    MEMLAYER_BOARD_FILE does not turn them on. A decision folder can be given there on purpose."""
    _without_recording(tmp_path, monkeypatch)
    assert common.board_path() is None and common.identity_dir() is None
    assert common.progress_dir() is None
    monkeypatch.delenv("MEMLAYER_DECISIONS_DIR")
    assert common.decision_dir() is None
    monkeypatch.setenv("MEMLAYER_DECISIONS_DIR", str(tmp_path / "adr"))
    assert common.decision_dir() == tmp_path / "adr"


def test_config_paths_are_relative_to_the_main_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _without_recording(tmp_path, monkeypatch, decisions_dir="docs/adr", team_file="docs/team.md")
    for k in ("MEMLAYER_DECISIONS_DIR", "MEMLAYER_TEAM_FILE"):
        monkeypatch.delenv(k, raising=False)
    assert common.decision_dir() == common.main_root() / "docs" / "adr"
    assert common.team_file() == common.main_root() / "docs" / "team.md"


def test_broken_profile_file_falls_back_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "memlayer.json"
    cfg.write_text("{ broken", encoding="utf-8")
    monkeypatch.setenv("MEMLAYER_CONFIG", str(cfg))
    assert profile.config() == profile.DEFAULTS  # nothing of the broken file is used
    assert "memlayer.json" in profile.config_error()


# ---------------------------------------------------------------- without the recording parts
def test_start_context_without_a_board_has_no_board_or_decision_wording(
    env: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _without_recording(tmp_path, monkeypatch)
    monkeypatch.delenv("MEMLAYER_DECISIONS_DIR")  # this project names no decision folder
    monkeypatch.setenv("MEMLAYER_SESSION", "QA")
    (env / "board.md").write_text(
        "\n## 2026-11-24T08:00Z · Session DEV → QA\nhello\nStatus: info\n"
    )
    out = context.session_start({"session_id": "abc", "source": "startup"})
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert "board" not in ctx.lower() and "decision file" not in ctx
    assert "memory-search" in ctx and "memory.py search" in ctx
    # no first-prompt window: the session-name mapping is off
    assert not (common.data_file("first_prompt") / "abc").exists()


def test_post_compact_without_a_board_writes_handover_but_no_message(
    env: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _without_recording(tmp_path, monkeypatch)
    monkeypatch.setenv("MEMLAYER_SESSION", "QA")
    board = env / "board.md"
    board.write_text("")
    monkeypatch.setattr(context.observer, "wait_forced", lambda *_a, **_k: True)
    for _ in range(2):
        context.post_compact({"session_id": "abc", "trigger": "auto"})
    assert (common.session_dir("QA") / "handover.md").is_file()
    assert board.read_text() == ""


def test_start_context_with_a_board_gives_its_messages(env: Path) -> None:
    (env / "board.md").write_text(
        "\n## 2026-11-24T08:00Z · Session DEV → TEST\nhello\nStatus: info\n"
    )
    out = context.session_start({"session_id": "abc", "source": "resume"})
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert "New board messages for you" in ctx and "decision file" in ctx
