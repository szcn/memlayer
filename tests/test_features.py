"""The commands a person steers the project features with: settings, board, progress notes,
sessions, and the note shown once at first use."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from memlayer import common, features, installer, memory, profile


def _json(capsys: pytest.CaptureFixture[str]) -> object:
    return json.loads(capsys.readouterr().out)


# ---------------------------------------------------------------- settings
def test_settings_lists_ten_features_and_the_two_that_stay_on(fresh: Path) -> None:
    rows = features.feature_rows()
    assert [r["name"] for r in rows if r["can_turn_off"]] == list(profile.FEATURES)
    assert [r["name"] for r in rows if not r["can_turn_off"]] == [
        "secret_masking",
        "project_isolation",
    ]
    assert all(r["on"] for r in rows)
    rep = features.settings_report()
    assert rep["extra_sources"] == []  # nothing is indexed unasked


def test_turning_one_feature_off_writes_only_that_key(fresh: Path) -> None:
    cfg = fresh / ".claude" / "memlayer.json"
    cfg.write_text(json.dumps({"version": 2, "extra_sources": ["docs"], "someone_elses": 1}))
    row = features.set_feature("reflection", False)
    assert row["on"] is False and row["source"] == "profile"
    assert json.loads(cfg.read_text()) == {
        "version": 2,
        "extra_sources": ["docs"],
        "someone_elses": 1,  # a key that is not ours stays
        "reflection": False,
    }
    assert [f for f in profile.FEATURES if not profile.feature(f)] == ["reflection"]
    features.set_feature("reflection", None)  # back to the default: the key goes
    assert "reflection" not in json.loads(cfg.read_text()) and profile.feature("reflection")


def test_an_explicit_true_is_written_and_kept(fresh: Path) -> None:
    cfg = fresh / ".claude" / "memlayer.json"
    cfg.write_text(json.dumps({"version": 2, "board": False, "session_log": False}))
    features.set_feature("board", True)
    data = json.loads(cfg.read_text())
    assert data == {"version": 2, "board": True, "session_log": False}  # the rest as it was


def test_what_cannot_be_turned_off_is_refused(fresh: Path) -> None:
    for name in ("secret_masking", "project_isolation"):
        with pytest.raises(features.Refused, match="cannot be turned off"):
            features.set_feature(name, False)
    with pytest.raises(features.Refused, match="unknown feature"):
        features.set_feature("no_such_feature", False)
    assert not (fresh / ".claude" / "memlayer.json").exists()  # a refusal writes nothing


def test_a_broken_profile_is_not_written_over(fresh: Path) -> None:
    cfg = fresh / ".claude" / "memlayer.json"
    cfg.write_text("{ broken")
    with pytest.raises(features.Refused, match="nothing was changed"):
        features.set_feature("board", False)
    assert cfg.read_text() == "{ broken"
    assert memory.main(["settings"]) == 2


def test_the_environment_is_named_when_it_speaks(
    fresh: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MEMLAYER_FEATURE_BOARD", "off")
    assert memory.main(["settings", "board", "on"]) == 0
    assert "environment speaks here" in capsys.readouterr().out  # written, and said why it is off
    assert not profile.feature("board") and profile.chosen()["board"] is True


def test_settings_json_and_text(fresh: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert memory.main(["settings", "--json"]) == 0
    rep = _json(capsys)
    assert len(rep["features"]) == 12 and rep["enabled"] is True
    assert memory.main(["settings"]) == 0
    text = capsys.readouterr().out
    assert "always on" in text and "Turning a feature off deletes nothing" in text


def test_a_bad_value_is_refused_by_the_parser(fresh: Path) -> None:
    with pytest.raises(SystemExit):
        memory.main(["settings", "reflection", "maybe"])


# ---------------------------------------------------------------- board
def test_the_board_shows_sessions_tasks_and_messages(fresh: Path) -> None:
    common.session_file("observations", "QA").write_text(
        "<!-- observation 2026-12-24T09:00Z forced bytes 0-10 conversation a -->\n"
        "* 🔴 (2026-12-24 09:00Z) threshold 6.000\n\n"
        "<current-task> the threshold setting </current-task>\n"
    )
    common.session_file("observations", "s-12345678").write_text("* (2026-12-24 09:00Z) x\n")
    msg = features.board_post("LEAD, is the report ready?\nsecond line", "QA", to="LEAD")
    assert msg["from"] == "QA" and msg["to"] == "LEAD"
    features.board_post("ready", "LEAD")
    b = features.board()
    assert b["file"] == str(fresh / ".memlayer" / "sessions" / "board.md")
    assert [(s["name"], s["task"]) for s in b["sessions"]] == [("QA", "the threshold setting")]
    assert b["unnamed_sessions"] == 1
    assert [(m["from"], m["to"]) for m in b["messages"]] == [
        ("QA", "LEAD"),
        ("LEAD", "everyone"),
    ]  # no addressee: for everyone
    assert b["messages"][0]["text"] == "LEAD, is the report ready?\nsecond line"


def test_a_board_message_is_masked_and_bounded(fresh: Path) -> None:
    features.board_post("signed in with password: hunter2hunter2", "QA")
    text = (fresh / ".memlayer" / "sessions" / "board.md").read_text()
    assert "hunter2hunter2" not in text
    with pytest.raises(features.Refused):
        features.board_post("   ", "QA")
    with pytest.raises(features.Refused, match="4 000"):
        features.board_post("x" * 4001, "QA")


def test_the_board_is_refused_while_the_feature_is_off(fresh: Path) -> None:
    features.board_post("first", "QA")
    features.set_feature("board", False)
    with pytest.raises(features.Refused, match="settings board on"):
        features.board()
    with pytest.raises(features.Refused):
        features.board_post("second", "QA")
    board = fresh / ".memlayer" / "sessions" / "board.md"
    assert "first" in board.read_text() and "second" not in board.read_text()  # nothing deleted
    assert memory.main(["board"]) == 1


def test_a_posted_message_is_read_by_the_recall_parser(fresh: Path) -> None:
    """The board file the commands write is the one the hooks read (one format)."""
    from memlayer import context

    features.board_post("the billing timeout is 30 seconds", "QA", to="LEAD")
    text = common.board_path().read_text()
    head = text.strip().splitlines()[0]
    assert context._BOARD_TIME.match(head) and head.endswith("· QA → LEAD")


# ---------------------------------------------------------------- progress notes
def test_progress_notes_add_show_and_list(fresh: Path) -> None:
    assert features.progress("QA") == {
        "session": "QA",
        "file": str(fresh / ".memlayer" / "progress" / "QA.md"),
        "exists": False,
        "text": "",
    }
    note = features.progress_add("QA", "the tests are green;\n  README is next")
    assert note["exists"] and note["text"].startswith("# Progress — QA\n\n- (")
    assert "the tests are green; README is next" in note["text"]  # one line per addition
    features.progress_add("QA", "token: sk-abcdefghijklmnopqrstuvwx was used")
    assert "sk-abcdefghijklmnopqrstuvwx" not in features.progress("QA")["text"]
    features.progress_add("LEAD", "started")
    assert [r["session"] for r in features.progress_list()] == ["LEAD", "QA"]
    assert {r["name"] for r in features.sessions()} == {"QA", "LEAD"}
    with pytest.raises(features.Refused):
        features.progress_add("QA", " ")


def test_progress_notes_off_is_refused_and_keeps_the_notes(fresh: Path) -> None:
    features.progress_add("QA", "it stays")
    features.set_feature("progress_notes", False)
    with pytest.raises(features.Refused):
        features.progress("QA")
    assert "it stays" in (fresh / ".memlayer" / "progress" / "QA.md").read_text()


# ---------------------------------------------------------------- sessions
def test_sessions_lists_what_each_left(fresh: Path) -> None:
    assert features.sessions() == []
    assert common.claim_name("11111111-aaaa", "QA") == ("written", "QA")
    common.update_state("QA", lambda d: d.update(observations=4, reflections=1))
    common.session_file("observations", "QA").write_text("<next-step> x </next-step>\n")
    common.update_state("s-22222222", lambda d: d.update(cursor=1))
    rows = {r["name"]: r for r in features.sessions()}
    assert set(rows) == {"QA", "s-22222222"}
    assert rows["QA"]["session_ids"] == ["11111111-aaaa"] and rows["QA"]["observations"] == 4
    assert rows["QA"]["named"] and not rows["s-22222222"]["named"]
    assert rows["QA"]["last_activity"].endswith("Z")


def test_commands_print_json(fresh: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert memory.main(["board", "post", "hello", "--session", "QA", "--json"]) == 0
    assert _json(capsys)["from"] == "QA"
    assert memory.main(["--json", "progress", "add", "one", "--session", "QA"]) == 0
    assert _json(capsys)["session"] == "QA"
    assert memory.main(["sessions", "--json"]) == 0
    assert [r["name"] for r in _json(capsys)] == ["QA"]
    assert memory.main(["board", "post", "x", "--session", "../escape"]) == 1


# ---------------------------------------------------------------- the first-use note
def test_the_notice_says_what_where_who_pays_and_how_to_stop(fresh: Path) -> None:
    text = features.notice()
    assert str(fresh / ".memlayer") in text and "not in git" in text
    assert "observation and reflection call a Claude model" in text
    assert "count against that account's usage" in text
    assert "does not mean everything runs offline" in text
    assert "memory.py settings <name> off" in text and "memory.py off" in text
    assert "delete the records" in text and "session log" in text


def test_the_notice_follows_the_features(fresh: Path) -> None:
    features.set_feature("observation", False)
    features.set_feature("reflection", False)
    features.set_feature("session_log", False)
    text = features.notice()
    assert "makes no model call" in text and "session log" not in text


def test_the_notice_is_given_once_per_data_root(fresh: Path) -> None:
    assert features.notice_once().startswith("[Memory layer · first use")
    assert features.notice_once() == ""
    assert (fresh / ".memlayer" / features.NOTICE_MARK).is_file()


def test_the_commands_are_installed(fresh: Path) -> None:
    assert "features.py" in installer.CODE_FILES


def test_session_start_gives_the_notice_to_the_person_once(
    fresh: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from memlayer import context

    monkeypatch.setenv("MEMLAYER_SESSION", "QA")
    inp = {"session_id": "11111111-aaaa", "source": "startup"}
    sub = {**inp, "agent_id": "a1", "agent_type": "general-purpose"}
    assert "systemMessage" not in (context.session_start(sub) or {})  # not spent on a subagent
    first = context.session_start(inp)
    assert first["systemMessage"].startswith("[Memory layer · first use")
    ctx = first.get("hookSpecificOutput", {}).get("additionalContext", "")
    assert "first use" not in ctx  # for the person, not put into the agent's context
    assert "systemMessage" not in (context.session_start(inp) or {})
    assert memory.main(["notice"]) == 0  # … and it can be read again when wanted
    assert "delete the records" in capsys.readouterr().out
