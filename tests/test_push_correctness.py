"""The "decision changed" push reaches the right session once, and only then: unrelated records,
retold changes, the session's own changes and other work items stay quiet."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_push import OLD_RULE, RULE_CHANGE, _append, _ctx, _observations, _tool, _write

from memlayer import common, context

OLD_NOTE = OLD_RULE.split("<current-task>")[0]  # the observation alone, no task tag


@pytest.fixture
def dev(env: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MEMLAYER_SESSION", "DEV")
    monkeypatch.setattr(context, "PUSH_EVERY_S", 0)
    return env


def _pushes() -> int:
    return int(common.read_state("DEV").get("counters", {}).get("push_records", 0))


def _reflections(env: Path, name: str) -> Path:
    return env / "data" / "reflections" / name / "reflections.md"


def test_no_push_through_path_date_and_number_words(dev: Path) -> None:
    """ "10 min" plus a docs/decisions/2026-11-22-… path is no shared topic."""
    _write(
        _observations(dev, "DEV"),
        "Date: 2026-11-22\n* 🟡 (2026-11-22 12:00Z) "
        "docs/decisions/2026-11-22-autopilot-mode.md read; heartbeat 10 min, writing the "
        "returns.py tests.\n",
    )
    context.on_post_tool_use(_tool())
    _write(
        _observations(dev, "OPS"),
        "Date: 2026-11-22\n* 🔴 (2026-11-22 12:10Z) Board watch interval 5 min (instead of 10 "
        "min); docs/decisions/2026-11-22-board-watch.md written.\n",
    )
    assert _ctx(context.on_post_tool_use(_tool())) == ""


def test_the_old_value_must_stand_together_in_the_old_record(dev: Path) -> None:
    """ "A1b" and "1103" apart from each other are not the old value "A1b-1103"."""
    _write(
        _observations(dev, "DEV"),
        "Date: 2026-11-22\n* 🟡 (2026-11-22 12:00Z) B1-1101/1102/1103 accepted; closed menu "
        "suggestion decided; badge data from a1b's list.\n",
    )
    context.on_post_tool_use(_tool())
    _write(
        _observations(dev, "OPS"),
        "Date: 2026-11-22\n* 🔴 (2026-11-22 12:10Z) Closed menu suggestion accepted, decision: "
        "A1b-1104 (instead of A1b-1103).\n",
    )
    assert _ctx(context.on_post_tool_use(_tool())) == ""


def test_a_rewritten_reflection_does_not_push_the_same_change_again(dev: Path) -> None:
    _write(_observations(dev, "DEV"), OLD_NOTE)
    context.on_post_tool_use(_tool())
    _write(_observations(dev, "LEAD"), RULE_CHANGE)
    assert "decision changed" in _ctx(context.on_post_tool_use(_tool()))
    y = _reflections(dev, "LEAD")
    _write(
        y,
        "<!-- reflection x -->\n### Current state\nABC-1234 return window 14 days (instead of 30 "
        "days); starts at the delivery date, calendar days, a cargo delay has no effect.\n",
    )
    assert _ctx(context.on_post_tool_use(_tool())) == ""
    _write(
        y,
        "<!-- reflection y -->\n### Current state\nABC-1234 return window 14 days (instead of 30 "
        "days); Electronics 7 days; delivery date, calendar days and cargo delay unchanged.\n",
    )
    assert _ctx(context.on_post_tool_use(_tool())) == ""
    assert _pushes() == 1


def test_pushed_when_the_old_rule_is_noted_after_the_change(dev: Path) -> None:
    _write(_observations(dev, "DEV"), OLD_NOTE.replace("11:48Z", "11:58Z"))
    context.on_post_tool_use(_tool())
    _write(_observations(dev, "LEAD"), RULE_CHANGE)
    assert "decision changed" in _ctx(context.on_post_tool_use(_tool()))


OLD_DECISION = (
    "# Decision: compression threshold\n\nThe compression threshold is 6.000 characters; tool "
    "output is compressed, compression records are kept.\n"
)
ASK_THRESHOLD = {
    "session_id": "s1",
    "prompt": "how many characters is the compression threshold",
}


def test_an_observation_does_not_change_a_given_decision_file(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(context, "PUSH_EVERY_S", 0)
    _write(env / "decisions" / "2026-11-20-compression.md", OLD_DECISION)
    out = context.user_prompt(ASK_THRESHOLD)
    assert "2026-11-20-compression.md" in _ctx(out)
    _write(
        _observations(env, "OPS"),
        "Date: 2026-11-22\n* 🟡 (2026-11-22 12:00Z) Trial: compression threshold 8.000 (instead of "
        "6.000) tried; tool output is compressed, records are kept; not a decision.\n",
    )
    assert "decision changed" not in _ctx(context.on_post_tool_use(_tool()))


def test_a_relay_of_the_same_change_is_not_pushed_twice(dev: Path) -> None:
    _write(_observations(dev, "DEV"), OLD_NOTE)
    context.on_post_tool_use(_tool())
    _write(_observations(dev, "LEAD"), RULE_CHANGE)
    assert "decision changed" in _ctx(context.on_post_tool_use(_tool()))
    _write(
        _observations(dev, "QA"),
        "Date: 2026-11-22\n* 🟡 (2026-11-22 12:00Z) Board: LEAD → DEV ABC-1234 return window 14 "
        "days (instead of 30 days); calendar days, delivery date, cargo delay unchanged.\n",
    )
    assert _ctx(context.on_post_tool_use(_tool())) == ""


def test_the_sessions_own_change_relayed_back_is_no_news(dev: Path) -> None:
    g = _observations(dev, "DEV")
    _write(g, OLD_NOTE)
    context.on_post_tool_use(_tool())
    _append(g, RULE_CHANGE.replace("SHOP → LEAD", "DEV's own choice:"))
    assert _ctx(context.on_post_tool_use(_tool())) == ""
    _write(
        _observations(dev, "QA"),
        "Date: 2026-11-22\n* 🟡 (2026-11-22 12:00Z) DEV reported: ABC-1234 return window 14 days "
        "(instead of 30 days); calendar days, delivery date, cargo delay unchanged.\n",
    )
    assert _ctx(context.on_post_tool_use(_tool())) == ""


def test_a_replacement_named_by_the_recall_itself_is_not_pushed_as_news(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(context, "PUSH_EVERY_S", 0)
    _write(env / "decisions" / "2026-11-20-compression.md", OLD_DECISION)
    _write(
        env / "decisions" / "2026-11-21-compression-2.md",
        "# Decision: compression threshold 8.000\n\nSupersedes: 2026-11-20-compression.md\n\n"
        "The compression threshold is 8.000 characters.\n",
    )
    context.on_post_tool_use(_tool())
    out = _ctx(context.user_prompt(ASK_THRESHOLD))
    assert "2026-11-20-compression.md" in out and "replaced part of it" in out
    assert "decision changed" not in out + _ctx(context.on_post_tool_use(_tool()))


def test_a_replacement_written_after_the_recall_is_pushed(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other side: a decision file replaced after the recall gave it is news, shown with the
    new file's decision row."""
    monkeypatch.setattr(context, "PUSH_EVERY_S", 0)
    _write(env / "decisions" / "2026-11-20-compression.md", OLD_DECISION)
    context.on_post_tool_use(_tool())
    out = _ctx(context.user_prompt(ASK_THRESHOLD))
    assert "2026-11-20-compression.md" in out
    _write(
        env / "decisions" / "2026-11-21-compression-2.md",
        "# Decision: compression threshold 8.000\n\nSupersedes: 2026-11-20-compression.md\n\n"
        "Context: measurement.\n\n| # | Decision | Note |\n|---|---|---|\n| row-1 | The "
        "compression threshold is 8.000 characters | measurement |\n",
    )
    ctx = _ctx(context.on_post_tool_use(_tool()))
    assert "decision changed" in ctx and "row-1" in ctx  # the decision row, not the intro


def test_an_own_reflection_that_already_holds_the_new_rule_is_not_pushed(dev: Path) -> None:
    _write(
        _observations(dev, "DEV"),
        "Date: 2026-11-22\n* 🟡 (2026-11-22 11:00Z) Step 1 started.\n",
    )
    context.on_post_tool_use(_tool())
    _write(_observations(dev, "LEAD"), RULE_CHANGE)
    assert _ctx(context.on_post_tool_use(_tool())) == ""
    _write(
        _reflections(dev, "DEV"),
        "<!-- reflection z -->\n### Current state\nABC-1234 return window 14 days (instead of 30 "
        "days) applied; starts at the delivery date, calendar days, a cargo delay has no effect.\n",
    )
    assert _ctx(context.on_post_tool_use(_tool())) == ""


def test_without_a_number_a_note_of_the_same_minute_is_an_echo(dev: Path) -> None:
    """DEV noted the announcement "in the main checkout (instead of worktree path)" in the same
    minute; the new value is unknown (no number), so only the time can tell — no push."""
    _write(
        _observations(dev, "DEV"),
        "Date: 2026-11-22\n* 🟡 (2026-11-22 03:24Z) OPS announced: the board watch script is in "
        "the main checkout; the worktree path is not used; Monitor command updated.\n",
    )
    context.on_post_tool_use(_tool())
    _write(
        _observations(dev, "OPS"),
        "Date: 2026-11-22\n* 🟡 (2026-11-22 03:24Z) Announcement: board watch script in the main "
        "checkout (instead of worktree path); Monitor command updated.\n",
    )
    assert _ctx(context.on_post_tool_use(_tool())) == ""
    _write(
        _observations(dev, "QA"),
        "Date: 2026-11-22\n* 🟡 (2026-11-22 03:40Z) Board watch script in tools/session of the "
        "repository root (instead of worktree path); Monitor command updated again.\n",
    )
    assert "decision changed" in _ctx(context.on_post_tool_use(_tool()))  # later: news


# ---------------------------------------------------------------- topic search order
MSG = "Step 3: add order_summary(orders, today); one status list per order. STEP-DONE."
TOPIC = "ABC-1234 return window rule: delivery date, calendar days, cargo delay, last day included"


def test_the_task_search_does_not_push_out_the_messages_own_finds(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_SESSION", "DEV")
    _write(
        _observations(env, "OLD"),
        "Date: 2026-11-21\n"
        "* 🟡 (2026-11-21 10:00Z) Step 3 add order_summary orders today; one status list per "
        "order; STEP-DONE after it.\n"
        "* 🟡 (2026-11-21 10:05Z) order_summary orders today: add one status list per order.\n",
    )
    _write(
        env / "decisions" / "2026-11-22-return-window.md",
        "# Returns\n\nABC-1234 return window rule: delivery date, calendar days, cargo delay, last "
        "day included; status list.\n",
    )
    _write(
        env / "decisions" / "2026-11-21-return-cargo.md",
        "# Returns 2\n\nABC-1234 return window rule delivery date calendar days cargo delay last "
        "day included; orders.\n",
    )

    def items(ctx: str) -> list[str]:
        return [ln for ln in ctx.splitlines() if ln.startswith("- [")]

    alone = items(context.recall(MSG, "DEV", limit=3, skip_own=True))
    both = items(context.recall(MSG, "DEV", limit=3, skip_own=True, topic=TOPIC))
    assert alone  # the scenario has finds of its own
    assert both[: len(alone)] == alone


# ---------------------------------------------------------------- Turkish "Y değil X" in content
OLD_NOTE_TR = (
    "Date: 2026-11-22\n"
    "* 🔴 (2026-11-22 11:48Z) LEAD yanıtı: ABC-1234 iade süresi başlangıç TESLİM tarihi; takvim "
    "günü, hafta sonu dahil; kargo gecikmesi süreyi etkilemez; 30 gün, 30. gün dahil; kategori "
    "istisnası yok.\n"
)
CHANGE_TR = (
    "Date: 2026-11-22\n* 🔴 (2026-11-22 13:37Z) SHOP, ABC-1234 kararını değiştirdi: iade süresi 30 "
    "değil 14 gün; elektronik kategorisinde 7 gün. Başlangıç (teslim tarihi), takvim günü ve "
    "kargo gecikmesi kuralı aynı.\n"
)


def test_a_change_written_as_y_degil_x_is_pushed(dev: Path) -> None:
    """The observer copies the user's own words: "30 değil 14 gün"."""
    _write(_observations(dev, "DEV"), OLD_NOTE_TR)
    context.on_post_tool_use(_tool())
    _write(_observations(dev, "LEAD"), CHANGE_TR)
    ctx = _ctx(context.on_post_tool_use(_tool()))
    assert "decision changed" in ctx and "14 gün" in ctx
    assert _ctx(context.on_post_tool_use(_tool())) == ""


def test_y_degil_x_needs_numbers_on_both_sides(dev: Path) -> None:
    """ "karar değil", "30 gün değil mi" are no change."""
    _write(_observations(dev, "DEV"), OLD_NOTE_TR)
    context.on_post_tool_use(_tool())
    _write(
        _observations(dev, "LEAD"),
        "Date: 2026-11-22\n* 🟡 (2026-11-22 13:37Z) ABC-1234 iade süresi 30 gün değil mi diye "
        "soruldu; teslim tarihi, takvim günü, kargo gecikmesi; deneme, karar değil.\n",
    )
    assert _ctx(context.on_post_tool_use(_tool())) == ""


def test_unrelated_session_with_the_same_number_gets_no_push(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A label task keeping "30 takvim günü" shares the old value and four topic words (kargo,
    takvim, günü, süresi) but names another work item."""
    monkeypatch.setenv("MEMLAYER_SESSION", "QA")
    monkeypatch.setattr(context, "PUSH_EVERY_S", 0)
    _write(
        _observations(env, "QA"),
        "Date: 2026-11-22\n* 🟡 (2026-11-22 13:30Z) SHIP-1120 kargo etiketi: barkod biçimi firma "
        "kodu-tarih-sıra; etiket kayıtları 30 takvim günü saklanır, süresi dolan arşive taşınır.\n",
    )
    context.on_post_tool_use(_tool())
    _write(_observations(env, "LEAD"), CHANGE_TR)
    assert _ctx(context.on_post_tool_use(_tool())) == ""


def test_a_session_naming_no_work_item_still_gets_the_change(dev: Path) -> None:
    """The work item gate needs keys on both sides; without them the topic rule decides."""
    _write(_observations(dev, "DEV"), OLD_NOTE_TR.replace("ABC-1234 ", ""))
    context.on_post_tool_use(_tool())
    _write(_observations(dev, "LEAD"), CHANGE_TR)
    assert "decision changed" in _ctx(context.on_post_tool_use(_tool()))
