"""The defaults: ten features on, each one switchable, with no profile file needed.

Covered: no profile file, an empty one, the installer's, a literal ``false``, the environment's
word, the main switch, and a profile the person wrote that an install leaves as it is.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import user, write_transcript

from memlayer import common, compression, context, installer, memory, observer, profile

RECORDING = ("board", "session_names", "progress_notes", "session_log")


def _profile(root: Path, data: object) -> None:
    text = data if isinstance(data, str) else json.dumps(data)
    (root / ".claude" / "memlayer.json").write_text(text, encoding="utf-8")


# ---------------------------------------------------------------- what is on
def test_no_profile_file_means_every_feature_on(fresh: Path) -> None:
    assert len(profile.FEATURES) == 10
    assert all(profile.feature(f) for f in profile.FEATURES)
    assert profile.chosen() == {}  # nothing was chosen: all of it is the default
    assert {profile.feature_source(f) for f in profile.FEATURES} == {"default"}


@pytest.mark.parametrize("text", ["{}", '{"version": 2}', '{"board": "yes", "reflection": 1}'])
def test_an_empty_profile_and_non_choices_mean_the_defaults(fresh: Path, text: str) -> None:
    _profile(fresh, text)
    assert all(profile.feature(f) for f in profile.FEATURES)
    assert not profile.config_error()


def test_a_literal_false_turns_one_feature_off_and_only_that(fresh: Path) -> None:
    for off in profile.FEATURES:
        _profile(fresh, {"version": 2, off: False})
        assert [f for f in profile.FEATURES if not profile.feature(f)] == [off]
        assert profile.feature_source(off) == "profile"


def test_the_environment_speaks_before_the_profile(
    fresh: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A person's own word for their sessions wins over the project's file, both ways."""
    _profile(fresh, {"version": 2, "board": False, "reflection": True})
    monkeypatch.setenv("MEMLAYER_FEATURE_BOARD", "on")
    monkeypatch.setenv("MEMLAYER_FEATURE_REFLECTION", "off")
    assert profile.feature("board") and not profile.feature("reflection")
    assert profile.feature_source("board") == "environment"
    monkeypatch.setenv("MEMLAYER_FEATURE_BOARD", "maybe")  # not a word for on or off: ignored
    assert not profile.feature("board") and profile.feature_source("board") == "profile"
    monkeypatch.setenv("MEMLAYER_FEATURE_INSTALL_TESTS", "on")  # not a feature: no such switch
    assert profile.feature("install_tests") is False


def test_nothing_turns_masking_or_isolation_off(
    fresh: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _profile(fresh, {"version": 2, "secret_masking": False, "project_isolation": False})
    monkeypatch.setenv("MEMLAYER_FEATURE_SECRET_MASKING", "off")
    assert "secret_masking" not in profile.config() and "secret_masking" not in profile.FEATURES
    assert "hunter2hunter2" not in common.mask("password: hunter2hunter2")
    assert common.data_dir() == fresh / ".memlayer"  # this project's own root, whatever is said


def test_the_main_switch_beats_every_feature(fresh: Path) -> None:
    """Off at the main switch: no hook starts python, whatever the features say."""
    guard = installer.hook_command("MEMLAYER_ENABLED", "Stop").split("python3")[0]
    env = {"PATH": "/usr/bin:/bin", "CLAUDE_PROJECT_DIR": str(fresh), "MEMLAYER_ENABLED": "0"}
    env["MEMLAYER_FEATURE_OBSERVATION"] = "on"
    run = subprocess.run(["/bin/sh", "-c", guard + "echo ran"], env=env, capture_output=True)
    assert run.stdout == b""


# ---------------------------------------------------------------- the four recording features
def test_the_four_recording_features_work_with_nothing_set_up(fresh: Path) -> None:
    root = fresh / ".memlayer"
    assert common.board_path() == root / "sessions" / "board.md"
    assert common.progress_note("QA") == root / "progress" / "QA.md"
    assert common.identity_dir() == root / "sessions" / "names"
    # a session takes a name; another one asking for it is told, and keeps its own id-name
    assert common.claim_name("11111111-aaaa", "QA") == ("written", "QA")
    assert common.claim_name("22222222-bbbb", "QA")[0] in ("written", "taken")
    assert (root / "sessions" / "names" / "11111111-aaaa").read_text().strip() == "QA"
    assert common.session_name({"session_id": "11111111-aaaa"}) == "QA"
    assert common.session_name({"session_id": "33333333-cccc"}) == "s-33333333"  # unique by id
    # the progress note reaches the next start of that session
    common.progress_note("QA").parent.mkdir(parents=True, exist_ok=True)
    common.progress_note("QA").write_text("- tests are green, README is next\n", encoding="utf-8")
    out = context.session_start({"session_id": "11111111-aaaa", "source": "resume"})
    assert "README is next" in out["hookSpecificOutput"]["additionalContext"]
    # everything written is under the data root
    assert {p.name for p in fresh.iterdir()} == {".claude", ".memlayer"}


def test_the_session_log_writes_one_line_per_event_under_the_data_root(fresh: Path) -> None:
    subprocess.run(["git", "init", "-q", str(fresh)], check=True)
    script = Path(installer.HERE) / "session_log.py"
    for event, extra in (("open", {"source": "startup"}), ("close", {"reason": "exit"})):
        inp = {"session_id": "44444444-dddd", "cwd": str(fresh), **extra}
        run = subprocess.run(
            [sys.executable, "-I", str(script), event],
            input=json.dumps(inp),
            text=True,
            capture_output=True,
            cwd=fresh,
            env={"PATH": "/usr/bin:/bin"},
        )
        assert run.returncode == 0, run.stderr
    lines = (fresh / ".memlayer" / "logs" / "sessions.jsonl").read_text().splitlines()
    recs = [json.loads(ln) for ln in lines]
    assert [r["event"] for r in recs] == ["open", "close"]  # one each, nothing of the talk
    assert all(set(r) <= SESSION_LOG_KEYS for r in recs)
    assert {p.name for p in fresh.iterdir()} == {".claude", ".git", ".memlayer"}


SESSION_LOG_KEYS = {
    "time", "event", "sid", "name", "account", "surface", "cwd", "branch", "source", "reason",
    "title",
}  # fmt: skip


# ---------------------------------------------------------------- the other six, one by one
def test_observation_off_starts_no_observer(fresh: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: calls.append(a))
    t = write_transcript(fresh / "t.jsonl", [user("x" * 5_000) for _ in range(26)])
    monkeypatch.setenv("MEMLAYER_FEATURE_OBSERVATION", "off")
    observer.on_stop({"session_id": "s1", "transcript_path": str(t)})
    observer.spawn("TEST", "forced", str(t))
    assert observer.run("TEST", "forced", str(t)) == "off" and not calls
    monkeypatch.delenv("MEMLAYER_FEATURE_OBSERVATION")
    observer.spawn("TEST", "forced", str(t))
    assert len(calls) == 1  # and on again: the observer starts


def test_reflection_off_calls_no_model(fresh: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(observer, "call_model", lambda *a, **k: pytest.fail("a model call"))
    common.session_file("observations", "TEST").write_text("* (2026-12-24 09:00Z) a\n" * 400)
    _profile(fresh, {"reflection": False})
    assert observer.reflect("TEST") == "off"
    assert not common.data_file("reflections", "TEST").exists()


def test_context_recovery_off_hands_nothing_back_and_deletes_nothing(fresh: Path) -> None:
    obs = common.session_file("observations", "s-55555555")
    obs.write_text("Date: 2026-12-24\n* 🔴 (2026-12-24 09:00Z) the threshold is 6000\n")
    inp = {"session_id": "55555555-eeee", "source": "resume"}
    assert (
        "the threshold is 6000"
        in context.session_start(inp)["hookSpecificOutput"]["additionalContext"]
    )
    _profile(fresh, {"context_recovery": False})
    assert context.session_start(inp) is None
    assert context.start_context(inp, "compact") == ""
    assert "the threshold is 6000" in obs.read_text()  # turning a feature off deletes no record


def test_output_compression_off_leaves_the_output_alone(
    fresh: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict] = []
    monkeypatch.setattr(compression, "on_post_tool_use", lambda inp: seen.append(inp) or None)
    inp = {"session_id": "s1", "tool_name": "Bash", "tool_response": {"stdout": "x" * 50_000}}
    context.on_post_tool_use(inp)
    assert len(seen) == 1
    _profile(fresh, {"output_compression": False})
    assert context.on_post_tool_use(inp) is None and len(seen) == 1


def test_change_notification_off_pushes_nothing(
    fresh: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(context, "push_changes", lambda inp, throttle: ("push", "note"))
    assert context._safe_push({}, throttle=False) == ("push", "note")
    monkeypatch.setenv("MEMLAYER_FEATURE_CHANGE_NOTIFICATION", "0")
    assert context._safe_push({}, throttle=False) == ("", "")


def test_shared_memory_off_recalls_only_this_sessions_records(
    fresh: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from conftest import fake_embed

    monkeypatch.setenv("MEMLAYER_EMBED", "on")
    monkeypatch.setattr(memory, "embed", fake_embed)
    line = "* 🔴 (2026-12-24 09:00Z) the billing service timeout was raised to 30 seconds\n"
    for name in ("MINE", "OTHER"):
        common.session_file("observations", name).write_text(f"Date: 2026-12-24\n{line}")
    c = memory.connect()
    memory.index_update(c, vector_budget_s=5)
    q = "the billing service timeout was raised to 30 seconds"
    found = {r["session"] for r in context._find(c, q, "MINE", False, None)[0]}
    assert found == {"MINE", "OTHER"}
    _profile(fresh, {"shared_memory": False})
    assert {r["session"] for r in context._find(c, q, "MINE", False, None)[0]} == {"MINE"}


# ---------------------------------------------------------------- the installer and the profile
def _project(tmp_path: Path) -> Path:
    p = tmp_path / "project"
    (p / ".claude").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(p)], check=True)
    return p


def test_the_installer_writes_no_choice_nobody_made(tmp_path: Path) -> None:
    p = _project(tmp_path)
    assert not installer.install(p).errors
    assert json.loads((p / ".claude" / "memlayer.json").read_text()) == {"version": 2}
    hooks = json.dumps(json.loads((p / ".claude" / "settings.json").read_text())["hooks"])
    assert hooks.count("session_log.py") == 3  # open, title, close


def test_an_install_leaves_the_persons_own_profile(tmp_path: Path) -> None:
    p = _project(tmp_path)
    cfg = p / ".claude" / "memlayer.json"
    mine = {"version": 2, **dict.fromkeys(RECORDING, False), "team_file": "docs/team.md"}
    cfg.write_text(json.dumps(mine), encoding="utf-8")
    rep = installer.install(p)
    assert not rep.errors and json.loads(cfg.read_text()) == mine  # an explicit false is kept
    assert not (p / "tools" / "memlayer" / "session_log.py").exists()
