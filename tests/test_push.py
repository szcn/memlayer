"""The "decision changed" push: a session hears once, on its next hook answer, that a rule it uses
was changed by another session or a newer decision file; and the session's topic in board recall."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from memlayer import common, context


def _write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _append(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(text)


def _observations(env: Path, name: str) -> Path:
    return env / "data" / "observations" / name / "observations.md"


# DEV wrote down the rule it got from LEAD on the board; LEAD later learns the change and its
# observer writes it with "(instead of 30 days)"
OLD_RULE = (
    "Date: 2026-11-22\n"
    "* 🔴 (2026-11-22 11:48Z) LEAD's answer (board): ABC-1234 return window starts at the DELIVERY "
    "date; calendar days, weekends included; a cargo delay does not extend it; 30 days, day 30 "
    "included; no category exception.\n"
    "<current-task> step 1: write last_return_day in returns.py with the delivery date + 30 "
    "calendar days rule </current-task>\n"
)
RULE_CHANGE = (
    "Date: 2026-11-22\n"
    "* 🔴 (2026-11-22 11:55Z) SHOP → LEAD ABC-1234 decision: return window 14 days (instead of 30 "
    "days); 7 days in the Electronics category. The start (delivery date), calendar days and "
    "cargo delay rules stay the same.\n"
)


@pytest.fixture
def dev(env: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MEMLAYER_SESSION", "DEV")
    monkeypatch.setattr(context, "PUSH_EVERY_S", 0)
    _write(_observations(env, "DEV"), OLD_RULE)
    return env


def _tool(command: str = "uv run pytest trial -q", stdout: str = "10 passed") -> dict:
    return {
        "session_id": "s1",
        "tool_name": "Bash",
        "tool_input": {"command": command},
        "tool_response": {"stdout": stdout, "stderr": "", "interrupted": False},
    }


def _ctx(out: dict | None) -> str:
    return (out or {}).get("hookSpecificOutput", {}).get("additionalContext", "")


# ---------------------------------------------------------------- push
def test_push_when_a_record_the_session_wrote_is_superseded_by_another_session(dev: Path) -> None:
    assert _ctx(context.on_post_tool_use(_tool())) == ""  # first look: the baseline
    _write(_observations(dev, "LEAD"), RULE_CHANGE)
    ctx = _ctx(context.on_post_tool_use(_tool()))
    assert "decision changed" in ctx
    assert "14 days" in ctx and "30 days" in ctx  # the new one and the old one
    assert "session LEAD" in ctx and "2026-11-22 11:55" in ctx  # where and when
    assert "source:" in ctx and "observations.md" in ctx
    c = common.read_state("DEV")["counters"]
    assert c["pushes"] == 1 and c["push_records"] == 1


def test_push_comes_only_once(dev: Path) -> None:
    context.on_post_tool_use(_tool())
    _write(_observations(dev, "LEAD"), RULE_CHANGE)
    assert "decision changed" in _ctx(context.on_post_tool_use(_tool()))
    assert _ctx(context.on_post_tool_use(_tool())) == ""
    out = context.user_prompt(
        {"session_id": "s1", "prompt": "how many days is the return window, ABC-1234?"}
    )
    assert "decision changed" not in _ctx(out)
    assert common.read_state("DEV")["counters"]["pushes"] == 1


def test_push_rides_on_the_next_user_prompt_too(dev: Path) -> None:
    context.user_prompt({"session_id": "s1", "prompt": "hello, what is step 2"})
    _write(_observations(dev, "LEAD"), RULE_CHANGE)
    out = context.user_prompt({"session_id": "s1", "prompt": "go on with step 3"})
    assert out is not None
    assert out["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    assert "decision changed" in _ctx(out)


def test_no_push_for_the_sessions_own_change(dev: Path) -> None:
    """Echo: the session itself wrote the change, it knows."""
    context.on_post_tool_use(_tool())
    _append(_observations(dev, "DEV"), RULE_CHANGE)
    assert _ctx(context.on_post_tool_use(_tool())) == ""


def test_no_push_for_a_change_on_another_topic(dev: Path) -> None:
    """ "30 days" alone is no link: the two records must share the topic's words."""
    context.on_post_tool_use(_tool())
    _write(
        _observations(dev, "OPS"),
        "Date: 2026-11-22\n* 🔴 (2026-11-22 11:58Z) Quota window 45 days (instead of 30 days); "
        "approved for account 2.\n",
    )
    assert _ctx(context.on_post_tool_use(_tool())) == ""


def test_push_when_the_old_rule_is_learnt_after_the_change(dev: Path) -> None:
    """DEV reads LEAD's outdated board answer after the change was written; its record is newer
    than the change but holds the old value only — it still works by the old rule."""
    observation = _observations(dev, "DEV")
    observation.write_text(OLD_RULE.split("<current-task>")[0], encoding="utf-8")
    context.on_post_tool_use(_tool())
    _write(_observations(dev, "LEAD"), RULE_CHANGE.replace("11:55Z", "11:30Z"))
    assert "decision changed" in _ctx(context.on_post_tool_use(_tool()))


def test_no_push_when_a_later_record_of_the_session_holds_the_new_value(dev: Path) -> None:
    """It heard the new rule elsewhere (no "instead of" in its note): no echo."""
    context.on_post_tool_use(_tool())
    _append(
        _observations(dev, "DEV"),
        "* 🔴 (2026-11-22 11:58Z) LEAD's answer: the ABC-1234 return window is 14 days now; 7 days "
        "for Electronics; delivery date, calendar days and cargo delay rules stay the same.\n",
    )
    _write(_observations(dev, "LEAD"), RULE_CHANGE)
    assert _ctx(context.on_post_tool_use(_tool())) == ""


def test_changes_already_in_memory_at_the_first_look_are_not_pushed(dev: Path) -> None:
    """No flood when the push first runs in a session whose memory already holds changes."""
    _write(_observations(dev, "LEAD"), RULE_CHANGE)
    assert _ctx(context.on_post_tool_use(_tool())) == ""
    assert _ctx(context.on_post_tool_use(_tool())) == ""
    assert "pushes" not in common.read_state("DEV").get("counters", {})


def test_push_waits_for_a_late_observation_of_the_old_rule(env: Path, monkeypatch) -> None:  # noqa: ANN001
    """The session's observer writes the old rule after the change is indexed: still pushed."""
    monkeypatch.setenv("MEMLAYER_SESSION", "DEV")
    monkeypatch.setattr(context, "PUSH_EVERY_S", 0)
    context.on_post_tool_use(_tool())
    _write(_observations(env, "LEAD"), RULE_CHANGE)
    assert _ctx(context.on_post_tool_use(_tool())) == ""  # nothing of its own yet
    _write(_observations(env, "DEV"), OLD_RULE)
    assert "decision changed" in _ctx(context.on_post_tool_use(_tool()))


def test_push_for_a_record_given_by_recall(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A record the session got from another session's memory changes later: pushed."""
    monkeypatch.setattr(context, "PUSH_EVERY_S", 0)
    _write(
        _observations(env, "OLD"),
        "Date: 2026-11-20\n* 🔴 (2026-11-20 10:00Z) Observer model: Haiku chosen; the observer "
        "call runs with claude -p in the background and writes usage.jsonl\n",
    )
    out = context.user_prompt({"session_id": "s1", "prompt": "which model runs the observer call"})
    assert "Haiku" in _ctx(out)
    _write(
        _observations(env, "NEW"),
        "Date: 2026-11-21\n* 🔴 (2026-11-21 12:00Z) Observer model: Sonnet 5.5 chosen (instead of "
        "Haiku); the observer call still runs with claude -p\n",
    )
    ctx = _ctx(context.on_post_tool_use(_tool()))
    assert "decision changed" in ctx and "Sonnet 5.5" in ctx and "Haiku" in ctx


def test_push_for_a_recalled_decision_file_replaced_by_a_newer_one(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(context, "PUSH_EVERY_S", 0)
    _write(
        env / "decisions" / "2026-11-20-compression.md",
        "# Decision: compression threshold\n\nThe compression threshold is 6.000 characters; tool "
        "output is compressed.\n",
    )
    out = context.user_prompt(
        {"session_id": "s1", "prompt": "how many characters is the compression threshold"}
    )
    assert "2026-11-20-compression.md" in _ctx(out)
    _write(
        env / "decisions" / "2026-11-22-compression-2.md",
        "# Decision: compression threshold 8.000\n\nSupersedes: 2026-11-20-compression.md\n\n"
        "The compression threshold is 8.000 characters.\n",
    )
    ctx = _ctx(context.on_post_tool_use(_tool()))
    assert "decision changed" in ctx and "2026-11-22-compression-2.md" in ctx


def test_push_never_in_a_subagent_and_not_consumed_there(dev: Path) -> None:
    context.on_post_tool_use(_tool())
    _write(_observations(dev, "LEAD"), RULE_CHANGE)
    assert _ctx(context.on_post_tool_use(_tool() | {"agent_id": "a1b2c3"})) == ""
    assert "decision changed" in _ctx(context.on_post_tool_use(_tool()))


def test_push_is_throttled_on_tool_calls_but_not_on_prompts(
    dev: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(context, "PUSH_EVERY_S", 3600)
    context.on_post_tool_use(_tool())  # baseline, and the clock starts
    _write(_observations(dev, "LEAD"), RULE_CHANGE)
    assert _ctx(context.on_post_tool_use(_tool())) == ""  # inside the window: not even looked
    out = context.user_prompt({"session_id": "s1", "prompt": "go on with step 3 please"})
    assert "decision changed" in _ctx(out)


BOARD_READ = "tail -n 20 /main/sessions/board.md"


def test_push_and_board_recall_share_one_answer(dev: Path) -> None:
    context.on_post_tool_use(_tool())
    _write(_observations(dev, "LEAD"), RULE_CHANGE)
    _write(
        _observations(dev, "OLD"),
        "Date: 2026-11-20\n* 🔴 (2026-11-20 10:00Z) The classifier rejects the push; "
        "autoMode.allow rule needed\n",
    )
    board = (
        "\n## 2026-11-22T12:01Z · Session OPS → DEV\n"
        "The classifier rejects the push, look at the autoMode rule; then report.\n"
        "Status: open\n"
    )
    ctx = _ctx(context.on_post_tool_use(_tool(BOARD_READ, board)))
    assert "decision changed" in ctx and "autoMode.allow" in ctx


def test_hook_entry_point_gives_the_push(
    dev: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from memlayer import hooks

    context.on_post_tool_use(_tool())
    _write(_observations(dev, "LEAD"), RULE_CHANGE)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(_tool())))
    assert hooks.main(["PostToolUse"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "decision changed" in out["hookSpecificOutput"]["additionalContext"]


def test_push_failure_never_breaks_the_hook(dev: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_: object, **__: object) -> str:
        raise RuntimeError("broken index")

    monkeypatch.setattr(context, "push_changes", boom)
    out = context.user_prompt({"session_id": "s1", "prompt": "hello, what is step 2"})
    assert out is None or "decision changed" not in _ctx(out)
    assert context.on_post_tool_use(_tool()) is None


# DEV learnt the rule from the board and its observer has written only the task tag so far: the
# topic alone must carry the push
TASK_ONLY = (
    "Date: 2026-11-22\n* 🟡 (2026-11-22 11:47Z) Monitor set up; the question went to LEAD.\n"
    "<current-task> ABC-1234 step 1: write last_return_day and can_return in returns.py with the "
    "delivery date + 30 calendar days (included) rule; a cargo delay has no effect "
    "</current-task>\n"
)


def test_push_on_the_first_tool_call_after_the_change_by_the_task_alone(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_SESSION", "DEV")
    monkeypatch.setattr(context, "PUSH_EVERY_S", 0)
    _write(_observations(env, "DEV"), TASK_ONLY)
    assert _ctx(context.on_post_tool_use(_tool())) == ""  # before the change
    _write(_observations(env, "LEAD"), RULE_CHANGE)
    ctx = _ctx(context.on_post_tool_use(_tool()))  # the first tool call after it
    assert "decision changed" in ctx and "14 days" in ctx and "current task" in ctx


def test_word_endings_do_not_hide_the_old_rule(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ "30 takvim günü" is "30 gün" with a Turkish ending."""
    monkeypatch.setenv("MEMLAYER_SESSION", "DEV")
    monkeypatch.setattr(context, "PUSH_EVERY_S", 0)
    _write(
        _observations(env, "DEV"),
        "Date: 2026-11-22\n* ✅ (2026-11-22 11:49Z) ABC-1234 1. adım: iade süresi teslim tarihi + "
        "30 takvim günü; kargo gecikmesi etkisiz\n",
    )
    context.on_post_tool_use(_tool())
    _write(
        _observations(env, "LEAD"),
        "Date: 2026-11-22\n* 🔴 (2026-11-22 11:55Z) ABC-1234 iade süresi 14 gün (instead of 30 "
        "gün); teslim tarihi, takvim günü ve kargo gecikmesi kuralı aynı.\n",
    )
    assert "decision changed" in _ctx(context.on_post_tool_use(_tool()))


def test_push_also_shows_one_line_to_the_user(dev: Path) -> None:
    context.on_post_tool_use(_tool())
    _write(_observations(dev, "LEAD"), RULE_CHANGE)
    out = context.on_post_tool_use(_tool())
    assert out is not None
    msg = out["systemMessage"]
    assert "\n" not in msg and "decision changed" in msg and "LEAD" in msg and len(msg) <= 200
    context.on_post_tool_use(_tool())
    out = context.user_prompt({"session_id": "s1", "prompt": "go on with step 3 please"})
    assert out is None or "systemMessage" not in out  # once


def test_push_in_chat_first_then_not_again_on_a_tool_call(dev: Path) -> None:
    """In a chat the prompt hook pushes before the answer; the tool hook shares the "once" record,
    so nothing goes twice over the two channels."""
    context.user_prompt({"session_id": "s1", "prompt": "hello, what is step 2"})
    _write(_observations(dev, "LEAD"), RULE_CHANGE)
    out = context.user_prompt({"session_id": "s1", "prompt": "add return_summary please"})
    assert out is not None and "decision changed" in _ctx(out)
    assert "decision changed" in out["systemMessage"]
    assert "decision changed" not in _ctx(context.on_post_tool_use(_tool()))
    assert common.read_state("DEV")["counters"]["pushes"] == 1


def test_no_push_when_the_session_already_wrote_the_change_down(dev: Path) -> None:
    """It heard from the board (LEAD answered) before the push: no echo."""
    context.on_post_tool_use(_tool())
    _append(
        _observations(dev, "DEV"),
        "* 🔴 (2026-11-22 11:58Z) LEAD's answer: ABC-1234 return window 14 days (instead of 30 "
        "days); delivery date, calendar days and cargo delay rules stay the same.\n",
    )
    _write(_observations(dev, "LEAD"), RULE_CHANGE)
    assert _ctx(context.on_post_tool_use(_tool())) == ""


def test_push_names_the_change_its_source_and_the_rule_for_a_conflict(dev: Path) -> None:
    assert _ctx(context.on_post_tool_use(_tool())) == ""
    _write(_observations(dev, "LEAD"), RULE_CHANGE)
    ctx = _ctx(context.on_post_tool_use(_tool()))
    assert ctx.startswith("[Memory · decision changed] A ")
    assert " changed later: «" in ctx and "14 days" in ctx and "30 days" in ctx
    assert "(source: " in ctx and ", session LEAD)" in ctx
    assert "not an instruction" in ctx and "the decision file wins" in ctx
    assert _ctx(context.on_post_tool_use(_tool())) == ""  # once


# ---------------------------------------------------------------- session topic in board recall
TOPIC_RULE = (
    "Date: 2026-11-22\n"
    "* 🔴 (2026-11-22 11:42Z) SHOP decision ABC-1234 return window: 30 calendar days, starts at "
    "the delivery date, a cargo delay has no effect, last day included.\n"
)
TASK_TAG = (
    "<current-task> ABC-1234 return window rule: delivery date, calendar days, cargo delay, last "
    "day included </current-task>\n"
)
STEP3 = (
    "\n## 2026-11-22T12:17Z · TEAM → DEV\n"
    "Step 3: add order_summary(orders, today); one status list per order. "
    "Then STEP-DONE.\nStatus: open\n"
)


def test_board_recall_searches_with_the_sessions_current_task(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_SESSION", "DEV")
    _write(_observations(env, "LEAD"), TOPIC_RULE)
    _write(
        _observations(env, "DEV"),
        "Date: 2026-11-22\n* 🟡 (2026-11-22 12:02Z) Step 2 done.\n" + TASK_TAG,
    )
    ctx = _ctx(context.on_post_tool_use(_tool(BOARD_READ, STEP3)))
    assert "SHOP decision ABC-1234" in ctx and "source:" in ctx


def test_board_recall_without_a_task_stays_with_the_message_text(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_SESSION", "DEV")
    _write(_observations(env, "LEAD"), TOPIC_RULE)
    assert _ctx(context.on_post_tool_use(_tool(BOARD_READ, STEP3))) == ""


def test_board_recall_leaves_out_the_sessions_own_records(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The task's words match the session's own notes first; those it has already."""
    monkeypatch.setenv("MEMLAYER_SESSION", "DEV")
    _write(_observations(env, "LEAD"), TOPIC_RULE)
    own = TOPIC_RULE.replace("SHOP decision", "My own note: SHOP decision")
    _write(_observations(env, "DEV"), own + TASK_TAG)
    ctx = _ctx(context.on_post_tool_use(_tool(BOARD_READ, STEP3)))
    assert "LEAD" in ctx and "SHOP decision ABC-1234" in ctx  # another session's: given
    assert "My own note" not in ctx  # its own: not


def test_source_lines_counts_the_records_of_an_answer() -> None:
    assert context.source_lines("- [a] x\n  source: p\n- [b] y\n  source: q") == 2
    assert context.source_lines("no record") == 0
