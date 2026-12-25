"""Correctness of recall, decision files, the board, handover, shortening and the observer call."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

import pytest
from conftest import assistant, user, write_transcript
from test_observer import GOOD

from memlayer import common, compression, context, memory, observer


def _write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _fresh_index() -> None:
    common.data_dir().joinpath("memory.db").unlink(missing_ok=True)


# ---------------------------------------------------------------- recall on a real-size memory
def _big_memory(env: Path) -> None:
    """250 everyday records sharing common words, plus one specific decision."""
    body = "Date: 2026-11-20\n" + "".join(
        f"* 🟢 (10:{i % 60:02d}) record {i}: the report page layout looks good, variant v{i}\n"
        for i in range(250)
    )
    _write(common.data_file("observations", "OLD"), body)
    _write(
        env / "decisions" / "2026-11-21-measurement.md",
        "# Decision: measurement\n\n| No | Decision |\n|---|---|\n"
        "| D8 | The LongMemEval subset will have 20 questions |\n",
    )
    _fresh_index()


def test_recall_silent_for_everyday_prompt_on_big_memory(env: Path) -> None:
    _big_memory(env)
    # matches hundreds of records on common words: no record is specific to it
    assert context.recall("does the report page layout look good", "TEST") == ""


def test_recall_finds_specific_decision_on_big_memory(env: Path) -> None:
    _big_memory(env)
    ctx = context.recall("How many questions will the LongMemEval subset have?", "TEST")
    assert "D8" in ctx and "2026-11-21-measurement.md" in ctx


# ------------------------------------------------------------ supersede: one word is not enough
def test_one_shared_number_does_not_supersede(env: Path) -> None:
    _write(
        common.data_file("observations", "OLD"),
        "Date: 2026-11-20\n"
        "* 🔴 (10:00) The report page shows 12.000 lines at once\n"
        "Date: 2026-11-21\n"
        "* 🟡 (12:00) The quota ceiling is 6.000 tokens (instead of 12.000)\n",
    )
    ctx = context.recall("how many lines does the report page show at once", "TEST")
    assert "12.000 lines" in ctx


def test_words_keep_numbers_whole() -> None:
    assert "12.000" in context._words("the threshold became 12.000")
    assert "000" not in context._words("the threshold became 12.000")


# ---------------------------------------------------------------- full date in the slice
def test_slice_lines_carry_the_date(env: Path) -> None:
    t = write_transcript(
        env / "t.jsonl",
        [
            user("before midnight", ts="2026-11-21T23:59:00Z"),
            assistant("after", ts="2026-11-22T00:01:00Z"),
        ],
    )
    m = memory.transcript_slice("TEST", str(t), advance=False)["text"]
    assert "(2026-11-21 23:59) USER" in m and "(2026-11-22 00:01) ASSISTANT" in m


# ---------------------------------------------------------------- decision files
DECISION = (
    "# Decision: memory\n\n"
    "Decided by: Alex · Recorded by: DEV\n"
    "Supersedes: —\n\n"
    "## Decisions\n\n"
    "| No | Decision |\n|---|---|\n"
    "| D1 | The observer model is Sonnet 5.5 |\n"
    "| D12 | compression.py shortens at a threshold of 6.000 characters; Read is not shortened |\n"
)


def test_table_rows_are_separate_records(env: Path) -> None:
    p = _write(env / "decisions" / "2026-11-21-memory.md", DECISION)
    recs = memory.parse_markdown(p)
    texts = [r.text for r in recs]
    assert any(t.startswith("| D1 |") for t in texts)
    assert any(t.startswith("| D12 |") and "D1 |" not in t for t in texts)
    assert not any("| No |" in t for t in texts)  # header row
    assert not any(t.startswith(("Decided by", "Supersedes")) for t in texts)
    assert all(r.title == "Decisions" for r in recs if r.text.startswith("| D"))


@pytest.mark.parametrize("word", ["Supersedes", "Yerine geçtiği"])  # English and Turkish files
def test_replaced_decision_is_marked_and_newer_first(env: Path, word: str) -> None:
    _write(env / "decisions" / "2026-11-21-memory.md", DECISION)
    _write(
        env / "decisions" / "2026-11-25-shortening.md",
        "# Decision: shortening\n\n"
        f"{word}: [2026-11-21-memory.md](2026-11-21-memory.md) D12\n\n"
        "| No | Decision |\n|---|---|\n"
        "| D1 | compression.py shortens at a threshold of 8.000 characters;"
        " Read is not shortened |\n",
    )
    _fresh_index()
    ctx = context.recall(
        "at which threshold of characters does compression.py shorten, is Read shortened", "TEST"
    )
    assert ctx.index("2026-11-25-shortening.md") < ctx.index("2026-11-21-memory.md")
    assert "replaced part of it: 2026-11-25-shortening.md" in ctx


def test_vectors_survive_an_unrelated_edit(env: Path) -> None:
    p = _write(env / "decisions" / "2026-11-21-memory.md", DECISION)
    c = memory.connect()
    memory.index_update(c, vector_budget_s=5)
    calls: list[int] = []
    real = memory.embed

    def counting(texts: list[str], prefix: str, **kw: object) -> list[list[float]] | None:
        calls.append(len(texts))
        return real(texts, prefix, **kw)

    memory.embed = counting  # type: ignore[assignment]
    try:
        p.write_text(DECISION + "| D13 | Noisy work runs in a subagent |\n", encoding="utf-8")
        memory.index_update(c, vector_budget_s=5)
    finally:
        memory.embed = real  # type: ignore[assignment]
    assert sum(calls) == 1  # only the new row is embedded again


# ---------------------------------------------------------------- board
def _board(env: Path, blocks: list[tuple[str, str]]) -> None:
    _write(
        env / "board.md",
        "".join(
            f"## 2026-11-21T10:{i:02d}Z · Session {s} → {t}\nmessage {i}\nStatus: open\n\n"
            for i, (s, t) in enumerate(blocks)
        ),
    )


def test_board_sender_matches_whole_name(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMLAYER_SESSION", "LEAD")
    _board(env, [("LEAD-B", "LEAD")])
    msgs, _ = context.board_messages("LEAD", 0)
    assert len(msgs) == 1 and "message 0" in msgs[0]


def test_board_says_how_many_were_not_shown(env: Path) -> None:
    _board(env, [("LEAD", "TEST")] * 7)
    msgs, _ = context.board_messages("TEST", 0)
    assert "+3 older messages" in msgs[0] and len(msgs) == 5


def test_board_position_kept_when_section_did_not_fit(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _board(env, [("LEAD", "TEST")])
    monkeypatch.setattr(context, "CAP", 900)  # the sections before the board fill the budget
    _write(common.data_file("reflections", "TEST"), "* reflection " + "x" * 5000 + "\n")
    _write(
        common.data_file("observations", "TEST"),
        "Date: 2026-11-21\n" + "* a rather long observation line\n" * 200,
    )
    common.update_state("TEST", lambda s: s.update(board_position=0))
    out = context.session_start({"session_id": "s1", "source": "startup"})
    assert "message 0" not in out["hookSpecificOutput"]["additionalContext"]
    assert common.read_state("TEST")["board_position"] == 0


# ---------------------------------------------------------------- task from the newest block
def test_task_from_older_block_is_labelled() -> None:
    g = (
        "<!-- observation 2026-11-21T10:00Z threshold bytes 0-10 conversation a -->\n"
        "Date: 2026-11-21\n* a line\n<current-task> first work </current-task>\n"
        "<!-- observation 2026-11-21T12:00Z threshold bytes 10-20 conversation a -->\n"
        "Date: 2026-11-21\n* another line\n"
    )
    t = context.current_task(g)
    assert "first work" in t and "from an earlier observation, 2026-11-21T10:00Z" in t


def test_task_from_newest_block_is_plain() -> None:
    g = (
        "<!-- observation 2026-11-21T10:00Z threshold bytes 0-10 conversation a -->\n"
        "<current-task> first </current-task>\n"
        "<!-- observation 2026-11-21T12:00Z threshold bytes 10-20 conversation a -->\n"
        "<current-task> second </current-task>\n"
    )
    assert context.current_task(g) == "Current task: second"


def test_unclosed_task_tag_is_dropped() -> None:
    out = observer.clean_observation(
        "Date: 2026-11-21\n* 🔴 (10:00) something\n<current-task> half\n"
    )
    assert out is not None and "current-task" not in out and "something" in out


# ---------------------------------------------------------------- handover
def test_handover_note_names_the_real_count(env: Path) -> None:
    assert "at compaction 4" in context.handover_note("TEST", 4)


def test_post_compact_waits_for_forced_observation(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    waited: list[float] = []
    monkeypatch.setattr(observer, "wait_forced", lambda name, t: waited.append(t) or True)
    for _ in range(2):
        context.post_compact({"session_id": "s1", "trigger": "auto"})
    assert waited and 0 < waited[0] <= 12


# ---------------------------------------------------------------- boundary flag
def test_early_boundary_does_not_trigger_reflection(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(observer, "call_model", lambda *a, **k: GOOD)
    t = write_transcript(
        env / "t.jsonl", [user("let us commit"), assistant("git commit done, 12 passed")]
    )
    observer.observe("TEST", str(t), "threshold")
    assert common.read_state("TEST").get("boundary") is False


# ---------------------------------------------------------------- MCP total budget
def test_mcp_many_blocks_stay_within_one_budget(env: Path) -> None:
    resp = [{"type": "text", "text": f"block {i}\n" + "y" * 1000} for i in range(20)]
    out = compression.shorten("mcp__srv__tool", resp, "TEST", "t")
    blocks = out["hookSpecificOutput"]["updatedMCPToolOutput"]
    assert sum(len(b["text"]) for b in blocks) <= compression.LIMIT
    assert len(blocks) == 20


def test_mcp_short_blocks_stay_whole(env: Path) -> None:
    resp = [{"type": "text", "text": "short"}, {"type": "text", "text": "z" * 9000}]
    blocks = compression.shorten("mcp__srv__tool", resp, "TEST", "t")["hookSpecificOutput"][
        "updatedMCPToolOutput"
    ]
    assert blocks[0]["text"] == "short" and len(blocks[1]["text"]) <= compression.LIMIT - 5


# ------------------------------------------------- no paid key for the observer
def test_observer_env_has_no_paid_api_settings(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = env / "env_claude.py"
    p.write_text(
        "import json, os, sys\n"
        f"open({str(env / 'env.json')!r}, 'w').write(json.dumps(sorted(os.environ)))\n"
        "sys.stdin.read()\n"
        f"print(json.dumps({{'result': {GOOD!r}, 'total_cost_usd': 0.02, 'usage': {{}}}}))\n"
    )
    w = env / "env_claude.sh"
    w.write_text(f'#!/bin/sh\nexec {sys.executable} {p} "$@"\n')
    w.chmod(w.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("MEMLAYER_CLAUDE_BIN", str(w))
    for k in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
    ):
        monkeypatch.setenv(k, "not-a-real-value-1234567890")
    assert observer.call_model("s", "p", "observation", "TEST")
    seen = set(json.loads((env / "env.json").read_text()))
    assert not seen & set(observer._PAID_ENV)
    assert "PATH" in seen
    rows = [json.loads(x) for x in common.data_file("usage", "TEST").read_text().splitlines()]
    assert rows[-1]["cost_usd"] == 0.02


def test_recall_needs_two_words_of_the_message(env: Path) -> None:
    _big_memory(env)
    assert context.recall("what do you think about LongMemEval", "TEST") == ""


def test_recall_long_message_keeps_the_question_words(env: Path) -> None:
    """A long message is searched with its rarest words, so a question after a preamble counts."""
    _big_memory(env)
    preamble = (
        "Answer the question below only from the context you were given in this session. "
        "If you do not know, write just that; never guess. Keep it short, and do not check "
        "whether the report page layout looks good either.\n\nQuestion: "
    )
    ctx = context.recall(preamble + "How many questions will the LongMemEval subset have?", "TEST")
    assert "D8" in ctx


# ---------------------------------------------------------------- the fixed words
def test_the_supersede_form_names_the_replaced_value() -> None:
    text = "Sonnet 5.5 is chosen (instead of Haiku)"
    (m,) = context._SUPERSEDES.finditer(text)
    assert context._replaced(m) == "Haiku"
    assert context._SUPERSEDES.sub("", text) == "Sonnet 5.5 is chosen "


def test_task_and_next_step_are_labelled() -> None:
    g = (
        "<!-- observation 2026-12-24T10:00Z forced bytes 0-1 conversation c -->\n"
        "<current-task> work </current-task>\n<next-step> step </next-step>\n"
    )
    assert context.current_task(g) == "Current task: work\nNext step: step"
