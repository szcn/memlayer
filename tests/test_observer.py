"""Observer: Stop trigger, background observation/reflection, loop guard, lock."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import assistant, bare_environ, user, write_transcript

from memlayer import common, observer

GOOD = (
    "Date: 2026-11-21\n* 🔴 (10:00) User chose the threshold 6.000 (instead of 12.000)\n"
    "* ✅ (10:05) compression.py written password=hunter2\n\n"
    "<current-task> observer </current-task>\n<next-step> test </next-step>"
)


def _fake_claude(env: Path, result: str) -> Path:
    """A stand-in for `claude -p --output-format json` that records how it was called."""
    p = env / "fake_claude.py"
    p.write_text(
        "import json, os, sys\n"
        f"log = {str(env / 'calls.jsonl')!r}\n"
        "prompt = sys.stdin.read()\n"
        "with open(log, 'a') as fh:\n"
        "    fh.write(json.dumps({'argv': sys.argv[1:], 'cwd': os.getcwd(), 'prompt': prompt,\n"
        "        'guard': os.environ.get('MEMLAYER_OBSERVER_PROCESS')}) + '\\n')\n"
        f"res = {result!r}\n"
        "print(json.dumps({'result': res, 'duration_ms': 1234, 'total_cost_usd': 0.01,\n"
        "    'usage': {'input_tokens': 100, 'output_tokens': 50}}))\n"
    )
    wrapper = env / "fake_claude.sh"
    wrapper.write_text(f'#!/bin/sh\nexec {sys.executable} {p} "$@"\n')
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    return wrapper


def _calls(env: Path) -> list[dict]:
    f = env / "calls.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


@pytest.fixture
def transcript(env: Path) -> Path:
    return write_transcript(
        env / "t.jsonl", [user("which threshold?"), assistant("I suggest 6.000.")]
    )


# ---------------------------------------------------------------- Stop trigger
def test_stop_spawns_threshold_observation_when_enough_new_text(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(observer, "spawn", lambda *a, **k: calls.append((a, k)))
    t = write_transcript(env / "t.jsonl", [user("x" * 5_000) for _ in range(26)])
    observer.on_stop({"session_id": "s1", "transcript_path": str(t), "stop_hook_active": False})
    assert calls and calls[0][0][1] == "threshold"


def test_stop_schedules_idle_check_otherwise(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(observer, "spawn", lambda *a, **k: calls.append((a, k)))
    t = write_transcript(env / "t.jsonl", [user("y" * 5_000)])
    observer.on_stop({"session_id": "s1", "transcript_path": str(t)})
    assert calls and calls[0][0][1] == "idle"
    assert common.read_state("TEST")["last_stop"] == calls[0][1]["stamp"]


def test_stop_ignores_a_couple_of_short_lines(
    env: Path, transcript: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(observer, "spawn", lambda *a, **k: calls.append((a, k)))
    observer.on_stop({"session_id": "s1", "transcript_path": str(transcript)})
    assert not calls


def test_stop_inside_stop_hook_loop_does_nothing(
    env: Path, transcript: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(observer, "spawn", lambda *a, **k: calls.append((a, k)))
    observer.on_stop(
        {"session_id": "s1", "transcript_path": str(transcript), "stop_hook_active": True}
    )
    assert not calls


def test_idle_worker_gives_up_when_a_newer_turn_happened(env: Path, transcript: Path) -> None:
    claude = _fake_claude(env, GOOD)
    os.environ["MEMLAYER_CLAUDE_BIN"] = str(claude)
    try:
        common.update_state("TEST", lambda d: d.update(last_stop="second"))
        r = observer.run("TEST", "idle", str(transcript), stamp="first", idle_seconds=0)
        assert r == "new-turn"
        assert not _calls(env)
    finally:
        del os.environ["MEMLAYER_CLAUDE_BIN"]


# ---------------------------------------------------------------- observation
def test_observe_appends_masked_observations_and_advances(
    env: Path, transcript: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_CLAUDE_BIN", str(_fake_claude(env, GOOD)))
    assert observer.run("TEST", "forced", str(transcript)) == "observed"
    g = (env / "data" / "observations" / "TEST" / "observations.md").read_text(encoding="utf-8")
    assert "User chose the threshold 6.000" in g and "hunter2" not in g
    st = common.read_state("TEST")
    assert st["observations"] == 1 and st["cursor"] > 0
    (call,) = _calls(env)
    assert call["guard"] == "1", "observer must run with the loop guard"
    assert "--model" in call["argv"] and "claude-sonnet-5-5" in call["argv"]
    assert "--tools" in call["argv"] and "--no-session-persistence" in call["argv"]
    assert not Path(call["cwd"]).resolve().is_relative_to(common.repo_root().resolve())
    assert "which threshold?" in call["prompt"]
    usage = (env / "data" / "sessions" / "TEST" / "usage.jsonl").read_text().splitlines()
    first = json.loads(usage[0])
    assert first["kind"] == "observation" and first["duration_ms"] == 1234
    counters = common.read_state("TEST")["counters"]
    assert counters["observation_calls"] == 1 and counters["model_ms"] == 1234
    assert "observation_errors" not in counters
    # nothing new → no second call
    assert observer.run("TEST", "forced", str(transcript)) == "nothing-new"
    assert len(_calls(env)) == 1


def test_observe_rejects_garbage_and_keeps_cursor(
    env: Path, transcript: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "MEMLAYER_CLAUDE_BIN", str(_fake_claude(env, "Sorry, I cannot help with that."))
    )
    assert observer.run("TEST", "forced", str(transcript)) == "invalid"
    assert not (env / "data" / "observations" / "TEST" / "observations.md").exists()
    assert common.read_state("TEST").get("cursor", 0) == 0


def test_observe_is_skipped_while_locked(
    env: Path, transcript: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_CLAUDE_BIN", str(_fake_claude(env, GOOD)))
    with common.session_lock("TEST", blocking=False) as got:
        assert got
        assert observer.run("TEST", "threshold", str(transcript)) == "locked"
    assert not _calls(env)


def test_reflection_after_enough_conversation(
    env: Path, transcript: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refl = (
        "### Current state\nThe observer is being written.\n### Key decisions\n- 6.000\n"
        "### Technical changes\n- compression.py\n### Timeline\n- 10:00 threshold\n"
        "### Durable knowledge candidates\n* **Pitfall**: keep the shape of a Bash output.\n"
    )
    monkeypatch.setenv("MEMLAYER_CLAUDE_BIN", str(_fake_claude(env, GOOD + "\n" + refl)))
    common.update_state("TEST", lambda d: d.update(tokens_since_reflection=126_000))
    assert observer.run("TEST", "threshold", str(transcript)) == "observed"
    y = (env / "data" / "reflections" / "TEST" / "reflections.md").read_text(encoding="utf-8")
    assert "### Current state" in y
    knowledge = env / "data" / "sessions" / "TEST" / "knowledge-suggestions.md"
    assert "the shape of a Bash output" in knowledge.read_text()
    assert common.read_state("TEST")["tokens_since_reflection"] == 0
    assert common.read_state("TEST")["reflections"] == 1


def test_reflection_at_natural_boundary_between_75k_and_125k(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = write_transcript(
        env / "t.jsonl", [user("commit it"), assistant("git commit -m x done; 12 passed")]
    )
    monkeypatch.setenv("MEMLAYER_CLAUDE_BIN", str(_fake_claude(env, GOOD)))
    common.update_state("TEST", lambda d: d.update(tokens_since_reflection=80_000))
    observer.run("TEST", "threshold", str(t))
    assert any(
        "reflector" in c["prompt"].lower() or "Previous reflection" in c["prompt"]
        for c in _calls(env)[1:]
    )


def test_no_reflection_below_75k_even_at_boundary(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = write_transcript(env / "t.jsonl", [assistant("git commit -m x; 3 passed")])
    monkeypatch.setenv("MEMLAYER_CLAUDE_BIN", str(_fake_claude(env, GOOD)))
    observer.run("TEST", "threshold", str(t))
    assert len(_calls(env)) == 1


# ---------------------------------------------------------------- the hook entry point
HOOK = Path(common.__file__).resolve().parent / "hooks.py"


def _hook(event: str, payload: object, extra_env: dict[str, str]) -> subprocess.CompletedProcess:
    e = bare_environ()
    e.update(extra_env)
    return subprocess.run(
        [sys.executable, str(HOOK), event],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=e,
        timeout=30,
    )


@pytest.mark.parametrize(
    "event",
    ["SessionStart", "UserPromptSubmit", "PreCompact", "PostCompact", "Stop", "PostToolUse"],
)
def test_hook_does_nothing_without_the_switch(tmp_path: Path, event: str) -> None:
    data = tmp_path / "data"
    r = _hook(
        event,
        {
            "session_id": "s1",
            "prompt": "x",
            "tool_name": "Bash",
            "tool_response": {"stdout": "y" * 9000},
        },
        {"MEMLAYER_DATA_DIR": str(data)},
    )
    assert r.returncode == 0 and r.stdout == "" and not data.exists()


@pytest.mark.parametrize("event", ["SessionStart", "Stop", "PostToolUse", "UserPromptSubmit"])
def test_hook_does_nothing_inside_the_observer(tmp_path: Path, event: str) -> None:
    data = tmp_path / "data"
    r = _hook(
        event,
        {"session_id": "s1", "tool_name": "Bash", "tool_response": {"stdout": "y" * 9000}},
        {"MEMLAYER_ENABLED": "1", "MEMLAYER_OBSERVER_PROCESS": "1", "MEMLAYER_DATA_DIR": str(data)},
    )
    assert r.returncode == 0 and r.stdout == "" and not data.exists()


def test_hook_survives_bad_input(tmp_path: Path) -> None:
    r = _hook(
        "SessionStart",
        "not json",
        {"MEMLAYER_ENABLED": "1", "MEMLAYER_DATA_DIR": str(tmp_path / "v")},
    )
    assert r.returncode == 0 and r.stdout == ""


def test_hook_post_tool_use_end_to_end(tmp_path: Path) -> None:
    r = _hook(
        "PostToolUse",
        {
            "session_id": "s1",
            "tool_name": "Bash",
            "tool_use_id": "toolu_x",
            "tool_response": {
                "stdout": "a\n" * 5000,
                "stderr": "",
                "interrupted": False,
                "isImage": False,
            },
        },
        {
            "MEMLAYER_ENABLED": "1",
            "MEMLAYER_DATA_DIR": str(tmp_path / "v"),
            "MEMLAYER_EMBED": "off",
        },
    )
    out = json.loads(r.stdout)
    assert len(out["hookSpecificOutput"]["updatedToolOutput"]["stdout"]) <= 6000


def test_big_backlog_is_observed_in_chunks_nothing_dropped(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slice over MAX_SLICE_CHARS is not cut: oldest chunk first, cursor at each chunk end."""
    monkeypatch.setattr(observer, "MAX_SLICE_CHARS", 5_000)
    monkeypatch.setenv("MEMLAYER_CLAUDE_BIN", str(_fake_claude(env, GOOD)))
    t = write_transcript(env / "t.jsonl", [user(f"part {i} " + "z" * 1900) for i in range(9)])
    assert observer.run("TEST", "forced", str(t)) == "observed"
    prompts = [c["prompt"] for c in _calls(env)]
    assert len(prompts) >= 3
    seen = "".join(prompts)
    assert all(f"part {i} " in seen for i in range(9)), "no record may be dropped"
    assert "part 0 " in prompts[0] and "part 8 " in prompts[-1]
    st = common.read_state("TEST")
    assert st["cursor"] == t.stat().st_size and st["observations"] == len(prompts)


# ---------------------------------------------------------------- prompts and settings
def test_observer_and_reflector_prompts_have_the_english_skeleton(
    env: Path, transcript: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_CLAUDE_BIN", str(_fake_claude(env, GOOD)))
    assert observer.run("TEST", "forced", str(transcript)) == "observed"
    (call,) = _calls(env)
    p = call["prompt"]
    assert p.startswith("Today: ") and "(times are UTC). Session: TEST." in p
    assert "## Previous observations, the last part" in p and "\n(none)\n" in p
    assert "## New conversation slice\n" in p
    observer.reflect("TEST")
    p = _calls(env)[-1]["prompt"]
    assert "## Previous reflection\n(none)" in p
    assert "## New observations (since the previous reflection)\n" in p


def test_reflection_with_no_knowledge_candidates_writes_no_suggestion(
    env: Path, transcript: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    common.session_file("observations", "TEST").write_text("Date: 2026-11-21\n* 🔴 (10:00) x\n")
    refl = "### Current state\nwork goes on\n### Durable knowledge candidates\nnone\n"
    monkeypatch.setenv("MEMLAYER_CLAUDE_BIN", str(_fake_claude(env, refl)))
    assert observer.reflect("TEST") == "reflected"
    assert not common.session_file("knowledge", "TEST").exists()


def test_the_observer_model_is_the_persons_to_choose(monkeypatch: pytest.MonkeyPatch) -> None:
    assert observer.model() == observer.MODEL == "claude-sonnet-5-5"
    monkeypatch.setenv("MEMLAYER_OBSERVER_MODEL", "claude-haiku-5-5")
    assert observer.model() == "claude-haiku-5-5"
