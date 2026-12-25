"""Session log: one line per session event, independent of the memory switch."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import bare_environ

from memlayer import session_log

SCRIPT = Path(session_log.__file__).resolve()


def _repo(tmp_path: Path) -> tuple[Path, Path]:
    """A fake main checkout with a worktree under .claude/worktrees/x on branch feature/x."""
    main = tmp_path / "main"
    (main / ".git" / "worktrees" / "x").mkdir(parents=True)
    (main / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    wt = main / ".claude" / "worktrees" / "x"
    wt.mkdir(parents=True)
    (wt / ".git").write_text(f"gitdir: {main}/.git/worktrees/x\n")
    (main / ".git" / "worktrees" / "x" / "HEAD").write_text("ref: refs/heads/feature/x\n")
    return main, wt


def _run(event: str, payload: dict, env_extra: dict[str, str]) -> subprocess.CompletedProcess:
    e = {k: v for k, v in bare_environ().items() if not k.startswith("CLAUDE")}
    e.update(env_extra)
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), event],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=e,
        timeout=30,
    )


def _lines(main: Path) -> list[dict]:
    p = main / ".memlayer" / "logs" / "sessions.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()]


def test_open_and_close_from_a_worktree_land_in_the_main_checkout(tmp_path: Path) -> None:
    main, wt = _repo(tmp_path)
    env = {
        "CLAUDE_PROJECT_DIR": str(wt),
        "CLAUDE_CONFIG_DIR": "/Users/x/.claude-second",
        "CLAUDE_CODE_ENTRYPOINT": "cli",
        "CLAUDE_JOB_DIR": "/tmp/job",
        "MEMLAYER_SESSION": "DEV",
        "MEMLAYER_ENABLED": "",  # memory off: the log is written anyway
    }
    base = {"session_id": "abcdef01-2345", "cwd": str(wt)}
    r = _run("open", {**base, "source": "startup", "hook_event_name": "SessionStart"}, env)
    assert r.returncode == 0 and r.stdout == ""
    _run("close", {**base, "reason": "prompt_input_exit", "hook_event_name": "SessionEnd"}, env)
    a, k = _lines(main)
    assert a["event"] == "open" and k["event"] == "close"
    assert a["sid"] == "abcdef01-2345" and a["name"] == "DEV"
    assert a["account"] == "/Users/x/.claude-second" and a["surface"] == "cli-bg"
    assert a["branch"] == "feature/x" and a["cwd"] == str(wt) and a["source"] == "startup"
    assert k["reason"] == "prompt_input_exit"
    assert a["time"].endswith("Z")


def test_identity_mapping_beats_env_and_a_session_without_a_name_is_unnamed(tmp_path: Path) -> None:
    main, _ = _repo(tmp_path)
    names = main / ".memlayer" / "sessions" / "names"
    names.mkdir(parents=True)
    (names / "s-map").write_text("LEAD\n")
    env = {"CLAUDE_PROJECT_DIR": str(main), "MEMLAYER_SESSION": "DEV"}
    _run("open", {"session_id": "s-map", "cwd": str(main)}, env)
    _run("open", {"session_id": "s-none", "cwd": str(main)}, {"CLAUDE_PROJECT_DIR": str(main)})
    a, b = _lines(main)
    assert a["name"] == "LEAD" and b["name"] == "unnamed"
    assert b["account"].endswith("/.claude") and b["surface"] == "unknown"
    assert b["branch"] == "main"


def test_never_fails_never_prints(tmp_path: Path) -> None:
    r = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "open"],
        input="not json",
        capture_output=True,
        text=True,
        env={"CLAUDE_PROJECT_DIR": str(tmp_path / "missing")},
        timeout=30,
    )
    assert r.returncode == 0 and r.stdout == "" and r.stderr == ""


def test_no_secret_or_prompt_fields(tmp_path: Path) -> None:
    main, _ = _repo(tmp_path)
    _run(
        "open",
        {
            "session_id": "s1",
            "cwd": str(main),
            "transcript_path": "/x/t.jsonl",
            "prompt": "private",
        },
        {"CLAUDE_PROJECT_DIR": str(main)},
    )
    (rec,) = _lines(main)
    allowed = {
        "time",
        "event",
        "sid",
        "name",
        "account",
        "surface",
        "cwd",
        "branch",
        "source",
        "reason",
        "title",
    }
    assert set(rec) <= allowed


@pytest.mark.parametrize("event", ["open", "close"])
def test_fast(tmp_path: Path, event: str) -> None:
    main, _ = _repo(tmp_path)
    t0 = time.monotonic()
    for _ in range(5):
        _run(event, {"session_id": "s1", "cwd": str(main)}, {"CLAUDE_PROJECT_DIR": str(main)})
    assert (time.monotonic() - t0) / 5 < 0.25  # generous: a loaded CI machine


def _transcript(path: Path, *titles: tuple[str, str]) -> Path:
    lines = [json.dumps({"type": "user", "message": {"role": "user", "content": "hello"}})]
    for kind, value in titles:
        key = "customTitle" if kind == "custom-title" else "agentName"
        lines.append(json.dumps({"type": kind, key: value, "sessionId": "s1"}))
    path.write_text("\n".join(lines) + "\n")
    return path


def test_title_line_once_per_change_custom_title_wins(tmp_path: Path) -> None:
    """Unnamed (desktop) sessions get their auto title in the log."""
    main, _ = _repo(tmp_path)
    t = _transcript(tmp_path / "t.jsonl", ("agent-name", "session-dev heartbeat"))
    env = {"CLAUDE_PROJECT_DIR": str(main)}
    inp = {"session_id": "s1", "cwd": str(main), "transcript_path": str(t)}
    _run("title", inp, env)
    _run("title", inp, env)  # unchanged → no second line
    _transcript(
        t, ("agent-name", "session-dev heartbeat"), ("custom-title", "A message about memory")
    )
    _run("title", inp, env)
    _run("close", inp, env)
    recs = _lines(main)
    assert [r["event"] for r in recs] == ["title", "title", "close"]
    assert recs[0]["title"] == "session-dev heartbeat" and recs[0]["name"] == "unnamed"
    assert recs[1]["title"] == "A message about memory"
    assert recs[2]["title"] == "A message about memory"


def test_title_found_earlier_is_remembered_when_out_of_the_tail(tmp_path: Path) -> None:
    main, _ = _repo(tmp_path)
    t = _transcript(tmp_path / "t.jsonl", ("custom-title", "Early title"))
    env = {"CLAUDE_PROJECT_DIR": str(main)}
    inp = {"session_id": "s1", "cwd": str(main), "transcript_path": str(t)}
    _run("title", inp, env)
    with t.open("a") as fh:  # 200 KB of conversation pushes the title out of the read tail
        for _ in range(200):
            fh.write(json.dumps({"type": "assistant", "x": "y" * 1000}) + "\n")
    _run("title", inp, env)
    _run("close", inp, env)
    recs = _lines(main)
    assert [r["event"] for r in recs] == ["title", "close"]
    assert recs[1]["title"] == "Early title"


def test_title_is_one_clipped_line_and_named_sessions_keep_their_name(tmp_path: Path) -> None:
    main, _ = _repo(tmp_path)
    t = _transcript(tmp_path / "t.jsonl", ("custom-title", "several\nlines " + "u" * 500))
    _run(
        "title",
        {"session_id": "s1", "cwd": str(main), "transcript_path": str(t)},
        {"CLAUDE_PROJECT_DIR": str(main), "MEMLAYER_SESSION": "DEV"},
    )
    (r,) = _lines(main)
    assert r["name"] == "DEV" and "\n" not in r["title"] and len(r["title"]) <= 120


def test_no_title_no_line(tmp_path: Path) -> None:
    main, _ = _repo(tmp_path)
    t = _transcript(tmp_path / "t.jsonl")
    _run(
        "title",
        {"session_id": "s1", "cwd": str(main), "transcript_path": str(t)},
        {"CLAUDE_PROJECT_DIR": str(main)},
    )
    assert not (main / ".memlayer" / "logs" / "sessions.jsonl").exists()
