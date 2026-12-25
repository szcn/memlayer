from __future__ import annotations

import json
from pathlib import Path

import pytest

from memlayer import activation, common


def test_mask_known_secret_shapes() -> None:
    raw = (
        "key sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123 and AIzaSyA1234567890abcdefghijklmn\n"
        "password=hunter2 parola: hidden123 token = abc.def\n"
        "APP_SLOT_SHOP_PASSWORD=s3cr3t\n"
        "ghp_abcdefghijklmnopqrstuvwxyz0123456789 Authorization: Bearer eyJhbGciOi.xyz.abc\n"
        "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBg\n-----END PRIVATE KEY-----\n"
    )
    out = common.mask(raw)
    for leaked in (
        "sk-ant-api03",
        "AIzaSy",
        "hunter2",
        "hidden123",
        "abc.def",
        "s3cr3t",
        "ghp_abc",
        "eyJhbGciOi",
        "MIIEvQIBADANBg",
    ):
        assert leaked not in out, leaked
    assert "password=" in out and "[redacted" in out


def test_mask_leaves_plain_text() -> None:
    text = "The password field was left blank; parola alanı boş; the token count is 182K."
    assert common.mask(text) == text


@pytest.mark.parametrize(
    "text",
    [
        # a hyphen inside a name is not a command-line flag (card ids, URL paths)
        "id: step.registration-session.20-token-generated\ntype: step",
        "POST /api/v1/members/{id}/send-password-sms · POST /api/v1/x",
        "term: session-token\ntype: term",
    ],
)
def test_mask_flag_pattern_needs_a_real_flag(text: str) -> None:
    assert common.mask(text) == text


@pytest.mark.parametrize(
    ("text", "leaked"),
    [("psql --password Zq9x12345 -h db", "Zq9x12345"), ("run -token abcd1234", "abcd1234")],
)
def test_mask_flag_pattern_still_masks_flags(text: str, leaked: str) -> None:
    out = common.mask(text)
    assert leaked not in out and "[redacted]" in out


def test_mask_flag_value_does_not_cross_a_line() -> None:
    out = common.mask("--token\nnext line")
    assert out == "--token\nnext line"


def test_enabled_switch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # its own data root: the switch file of the real checkout must not leak in
    monkeypatch.setenv("MEMLAYER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("MEMLAYER_ENABLED", raising=False)
    monkeypatch.delenv("MEMLAYER_OBSERVER_PROCESS", raising=False)
    assert not common.enabled()
    monkeypatch.setenv("MEMLAYER_ENABLED", "1")
    assert common.enabled()
    monkeypatch.setenv("MEMLAYER_ENABLED", "0")
    assert not common.enabled()


def test_observer_process_disables_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMLAYER_ENABLED", "1")
    monkeypatch.setenv("MEMLAYER_OBSERVER_PROCESS", "1")
    assert not common.enabled()


def test_session_name_mapping_beats_inherited_env(env: Path) -> None:
    sid = "aaaabbbb-cccc-dddd-eeee-ffff00001111"
    assert common.session_name({"session_id": sid}) == "TEST"
    names = env / "names"
    names.mkdir()
    (names / sid).write_text("LEAD\n")
    assert common.session_name({"session_id": sid}) == "LEAD"


def test_session_name_fallback_and_sanitising(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEMLAYER_SESSION", raising=False)
    assert common.session_name({"session_id": "0123456789abcdef"}) == "s-01234567"
    monkeypatch.setenv("MEMLAYER_SESSION", "../../etc")
    assert "/" not in common.session_name({}) and ".." not in common.session_name({})


def test_main_root_follows_worktree_git_file(tmp_path: Path) -> None:
    main = tmp_path / "repo"
    (main / ".git" / "worktrees" / "x").mkdir(parents=True)
    wt = main / ".claude" / "worktrees" / "x"
    wt.mkdir(parents=True)
    (wt / ".git").write_text(f"gitdir: {main / '.git' / 'worktrees' / 'x'}\n")
    assert common.main_root(wt) == main
    assert common.main_root(main) == main


def test_update_state_is_read_modify_write(env: Path) -> None:
    common.update_state("TEST", lambda d: d.update(a=1))
    common.update_state("TEST", lambda d: d.update(b=d.get("a", 0) + 1))
    assert common.read_state("TEST") == {"a": 1, "b": 2}


# ---------------------------------------------------------------- memory.py on / off
def test_on_adds_env_and_statusline_keeps_other_keys(tmp_path: Path) -> None:
    p = tmp_path / ".claude" / "settings.local.json"
    p.parent.mkdir()
    p.write_text(json.dumps({"permissions": {"allow": ["Bash(ls:*)"]}, "env": {"X": "y"}}))
    activation.turn_on(p, tmp_path / "enabled")
    d = json.loads(p.read_text())
    assert d["env"] == {"X": "y", "MEMLAYER_ENABLED": "1"}
    assert d["permissions"] == {"allow": ["Bash(ls:*)"]}
    assert "statusline.py" in d["statusLine"]["command"]
    activation.turn_off(p, tmp_path / "enabled")
    d = json.loads(p.read_text())
    assert d["env"] == {"X": "y"}
    assert "statusLine" in d  # stays and shows "memory off"


def test_on_creates_missing_file_and_respects_foreign_statusline(tmp_path: Path) -> None:
    p = tmp_path / ".claude" / "settings.local.json"
    activation.turn_on(p, tmp_path / "enabled")
    assert json.loads(p.read_text())["env"]["MEMLAYER_ENABLED"] == "1"
    d = json.loads(p.read_text())
    d["statusLine"] = {"type": "command", "command": "my-own-line"}
    p.write_text(json.dumps(d))
    activation.turn_on(p, tmp_path / "enabled")
    assert json.loads(p.read_text())["statusLine"]["command"] == "my-own-line"


def test_off_on_empty_env_removes_key(tmp_path: Path) -> None:
    p = tmp_path / "settings.local.json"
    p.write_text(json.dumps({"env": {"MEMLAYER_ENABLED": "1"}}))
    activation.turn_off(p, tmp_path / "enabled")
    assert "env" not in json.loads(p.read_text())


def test_switch_file_turns_memory_on_without_env(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second switch, ``.memlayer/enabled``: a Desktop session may not inherit the shell env."""
    monkeypatch.delenv("MEMLAYER_ENABLED", raising=False)
    assert not common.enabled()
    common.switch_file().parent.mkdir(parents=True, exist_ok=True)
    common.switch_file().write_text("")
    assert common.enabled()
    monkeypatch.setenv("MEMLAYER_ENABLED", "0")  # an explicit 0 beats the file
    assert not common.enabled()
    monkeypatch.setenv("MEMLAYER_OBSERVER_PROCESS", "1")
    monkeypatch.delenv("MEMLAYER_ENABLED")
    assert not common.enabled()


def test_on_and_off_also_write_and_remove_the_switch_file(tmp_path: Path) -> None:
    p, sw = tmp_path / "settings.local.json", tmp_path / "data" / "enabled"
    activation.turn_on(p, sw)
    assert sw.exists()
    activation.turn_off(p, sw)
    assert not sw.exists()
    activation.turn_off(p, sw)  # idempotent


def test_off_leaves_an_opt_out_marker_that_on_removes(tmp_path: Path) -> None:
    """A setup hook never sets up again a layer closed with ``memory.py off``."""
    p, sw = tmp_path / "settings.local.json", tmp_path / "data" / "enabled"
    marker = sw.parent / "disabled"
    activation.turn_off(p, sw)  # closing a never-opened layer still records the choice
    assert marker.is_file() and not sw.exists()
    assert sw.parent.stat().st_mode & 0o077 == 0  # the data directory is the owner's only
    activation.turn_on(p, sw)
    assert sw.is_file() and not marker.exists()
    activation.turn_off(p, sw)
    assert marker.is_file() and not sw.exists()
    assert "disabled" in common._RESERVED  # never taken for a session directory
    fresh = tmp_path / "data2" / "enabled"
    activation.turn_on(p, fresh)
    assert fresh.parent.stat().st_mode & 0o077 == 0


def test_a_masked_value_is_not_masked_again() -> None:
    for text in ("password=[redacted]", "token: [redacted]", "--password [redacted] -h db"):
        assert common.mask(text) == text


def test_a_declaration_names_the_session() -> None:
    assert common.declared_name("You are session QA.") == "QA"
    assert common.declared_name("MEMLAYER_SESSION=LEAD") == "LEAD"
    assert common.declared_name("you are session leader of the team") is None
