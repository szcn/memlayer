"""The shared ``.claude/settings.json`` hooks: every event wired, cheap shell guard."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from conftest import FULL_PROFILE, bare_environ

EVENTS = ["SessionStart", "UserPromptSubmit", "PostToolUse", "Stop", "PreCompact", "PostCompact"]
_cache: dict[str, dict] = {}


def _settings() -> dict:
    """The settings ``install`` writes into a fresh project with the full profile."""
    if "s" not in _cache:
        import atexit
        import shutil
        import tempfile

        from memlayer import installer

        proj = Path(tempfile.mkdtemp(prefix="memlayer-settings-"))
        atexit.register(shutil.rmtree, proj, True)
        subprocess.run(["git", "init", "-q", str(proj)], check=True)
        (proj / ".claude").mkdir()
        (proj / ".claude" / "memlayer.json").write_text(json.dumps(FULL_PROFILE))
        rep = installer.install(proj)
        assert not rep.errors, rep.errors
        path = proj / ".claude" / "settings.json"
        _cache["s"] = json.loads(path.read_text(encoding="utf-8"))
    return _cache["s"]


def _commands() -> dict[str, str]:
    hooks = _settings()["hooks"]
    return {ev: hooks[ev][0]["hooks"][0]["command"] for ev in EVENTS}


def test_every_event_is_wired_to_the_single_entry_point() -> None:
    hooks = _settings()["hooks"]
    for ev, cmd in _commands().items():
        assert cmd.endswith(f'tools/memlayer/hooks.py" {ev}'), ev
    assert hooks["PostToolUse"][0]["matcher"] == "Bash|Grep|mcp__.*"  # Read never shortened
    assert set(hooks["SessionStart"][0]["matcher"].split("|")) == {
        "startup",
        "resume",
        "clear",
        "compact",
    }


def _run(cmd: str, project: Path, switch: str | None) -> subprocess.CompletedProcess:
    e = bare_environ()
    e["CLAUDE_PROJECT_DIR"] = str(project)
    if switch is not None:
        e["MEMLAYER_ENABLED"] = switch
    return subprocess.run(["sh", "-c", cmd], capture_output=True, text=True, env=e, timeout=30)


@pytest.mark.parametrize("worktree", [False, True])
def test_shell_guard(tmp_path: Path, worktree: bool) -> None:
    """Off → exits before python starts; on (env or switch file) → reaches python."""
    main = tmp_path / "main"
    project = main / ".claude" / "worktrees" / "x" if worktree else main
    project.mkdir(parents=True)
    cmd = _commands()["Stop"]
    off = _run(cmd, project, None)
    assert off.returncode == 0 and off.stderr == ""
    # python is reached: hooks.py does not exist under the fake project → python complains
    assert "hooks.py" in _run(cmd, project, "1").stderr
    (main / ".memlayer").mkdir()
    (main / ".memlayer" / "enabled").write_text("")
    assert "hooks.py" in _run(cmd, project, None).stderr
    zero = _run(cmd, project, "0")  # explicit 0 beats the file
    assert zero.returncode == 0 and zero.stderr == ""


def test_session_log_is_wired_without_the_memory_switch() -> None:
    hooks = _settings()["hooks"]
    (start,) = [e for e in hooks["SessionStart"] if "session_log.py" in e["hooks"][0]["command"]]
    assert start["matcher"] == "startup|resume"
    end = hooks["SessionEnd"][0]["hooks"][0]["command"]
    for cmd, ev in ((start["hooks"][0]["command"], "open"), (end, "close")):
        assert f'session_log.py" {ev}' in cmd and "MEMLAYER_ENABLED" not in cmd
        assert cmd.rstrip().endswith("exit 0")


def test_session_title_is_logged_on_stop_without_the_memory_switch() -> None:
    hooks = _settings()["hooks"]
    assert "hooks.py" in hooks["Stop"][0]["hooks"][0]["command"]  # memory entry stays first
    (title,) = [e for e in hooks["Stop"] if "session_log.py" in e["hooks"][0]["command"]]
    cmd = title["hooks"][0]["command"]
    assert 'session_log.py" title' in cmd and "MEMLAYER_ENABLED" not in cmd
    assert cmd.rstrip().endswith("exit 0")


def test_board_reads_by_read_are_wired_apart_with_the_same_guard() -> None:
    """Read is never shortened (entry 0 stays Bash|Grep|mcp); its own entry only feeds the
    board-message recall, behind the same memory switch."""
    hooks = _settings()["hooks"]
    (read,) = [e for e in hooks["PostToolUse"] if e.get("matcher") == "Read"]
    cmd = read["hooks"][0]["command"]
    assert cmd == _commands()["PostToolUse"]
    assert read["hooks"][0]["timeout"] <= 10


def test_auto_compact_window_is_shared_and_pinned_to_300k() -> None:
    """The 300K compaction window lives in the shared settings so every account and
    every worktree gets it (``settings.local.json`` is not in git and so not in worktrees)."""
    assert _settings()["autoCompactWindow"] == 300_000
