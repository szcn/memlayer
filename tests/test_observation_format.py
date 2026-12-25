"""Observation line format: full UTC stamp on every line, exact identifiers.

A stored line reads ``* 🟡 (2026-11-22 08:46Z) …``. The short form ``* 🟡 (08:46) …`` under a
``Date:`` heading is read too: indexing, the observer's validation and giving memory back.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from conftest import assistant, user, write_transcript

from memlayer import common, context, memory, observer

SHORT = (
    "Date: 2026-11-21\n"
    "* 🔴 (14:41) The decisions are on main: 74c7140a (fast-forward).\n"
    "  * -> 9 decision files docs/decisions/\n"
    "* 🟡 (17:22) The status line sensor is set up; context 724K\n"
)
FULL = (
    "Date: 2026-11-21\n"
    "* 🔴 (2026-11-21 23:58Z) User approved ABC-1234; branch feature/observer\n"
    "* 🟡 (2026-11-22 00:03Z) tools/memlayer/observer.py changed; 165 passed, sha 2089358c\n"
)


def _write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


# ---------------------------------------------------------------- indexing (memory.py)
def test_parse_short_stamp_takes_date_from_heading(env: Path) -> None:
    recs = memory.parse_markdown(_write(common.data_file("observations", "T"), SHORT))
    assert [(r.date, r.time) for r in recs] == [("2026-11-21", "14:41"), ("2026-11-21", "17:22")]


def test_parse_full_stamp_takes_date_and_time_from_the_line(env: Path) -> None:
    recs = memory.parse_markdown(_write(common.data_file("observations", "T"), FULL))
    # the second line is past midnight: its own date wins over the Date: heading
    assert [(r.date, r.time) for r in recs] == [("2026-11-21", "23:58"), ("2026-11-22", "00:03")]
    assert recs[1].text.startswith("* 🟡 (2026-11-22 00:03Z) tools/memlayer/observer.py")


def test_parse_mixed_file_short_stamps_then_full_ones(env: Path) -> None:
    text = (
        SHORT + "<!-- observation 2026-11-22T00:10Z threshold bytes 0-9 conversation a -->\n" + FULL
    )
    recs = memory.parse_markdown(_write(common.data_file("observations", "T"), text))
    assert [(r.date, r.time) for r in recs] == [
        ("2026-11-21", "14:41"),
        ("2026-11-21", "17:22"),
        ("2026-11-21", "23:58"),
        ("2026-11-22", "00:03"),
    ]


def test_parse_reflection_timeline_lines_carry_their_stamp(env: Path) -> None:
    refl = (
        "### Timeline\n"
        "- (2026-11-20 09:15Z) The observer is written\n"
        "- (2026-11-22 08:46Z) The format changed\n"
    )
    recs = memory.parse_markdown(_write(common.data_file("reflections", "T"), refl))
    assert [(r.date, r.time) for r in recs] == [("2026-11-20", "09:15"), ("2026-11-22", "08:46")]


def test_stamp_in_the_middle_of_a_decision_line_does_not_change_its_date(env: Path) -> None:
    p = _write(
        env / "decisions" / "2026-11-22-measurement.md",
        "# X\n\n- The measurement (2026-10-01 10:00Z) was repeated\n",
    )
    (r,) = memory.parse_markdown(p)
    assert r.date == "2026-11-22"


def test_search_reports_the_lines_own_date(env: Path) -> None:
    _write(common.data_file("observations", "T"), FULL)
    hits = memory.search("2089358c", n=3)
    assert hits and hits[0]["date"] == "2026-11-22" and hits[0]["time"] == "00:03"


# ---------------------------------------------------------------- observer (observer.py)
def test_observer_accepts_full_stamps() -> None:
    out = observer.clean_observation(FULL)
    assert out is not None and "(2026-11-22 00:03Z)" in out


def test_observer_accepts_short_stamps_and_stamps_each_line_fully() -> None:
    out = observer.clean_observation(SHORT)
    assert out is not None
    assert "* 🔴 (2026-11-21 14:41Z) The decisions are on main: 74c7140a" in out
    assert "* 🟡 (2026-11-21 17:22Z) The status line" in out
    assert "  * -> 9 decision files docs/decisions/" in out  # sub-items stay as they are


@pytest.mark.parametrize(
    ("line", "want"),
    [
        ("* 🟡 (2026-11-22T08:46) x", "* 🟡 (2026-11-22 08:46Z) x"),
        ("* 🟡 (2026-11-22 08:46) x", "* 🟡 (2026-11-22 08:46Z) x"),
        ("* 🟡 (2026-11-22 08:46Z) x", "* 🟡 (2026-11-22 08:46Z) x"),
    ],
)
def test_observer_normalises_stamp_variants(line: str, want: str) -> None:
    out = observer.clean_observation(f"Date: 2026-11-22\n{line}\n")
    assert out is not None and want in out


def test_observer_follows_date_headings_when_stamping_short_lines() -> None:
    out = observer.clean_observation(
        "Date: 2026-11-21\n* 🟡 (23:59) a\nDate: 2026-11-22\n* 🟡 (00:01) b\n"
    )
    assert out is not None
    assert "* 🟡 (2026-11-21 23:59Z) a" in out and "* 🟡 (2026-11-22 00:01Z) b" in out


def test_observation_written_by_the_observer_has_full_stamps(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = write_transcript(
        env / "t.jsonl",
        [user("what is the sha?", ts="2026-11-22T08:46:00Z"), assistant("2089358c")],
    )
    raw = "Date: 2026-11-22\n* 🟡 (08:46) Last commit 2089358c\n"
    monkeypatch.setattr(observer, "call_model", lambda *a, **k: raw)
    assert observer.run("TEST", "forced", str(t)) == "observed"
    g = (common.data_file("observations", "TEST")).read_text(encoding="utf-8")
    assert "* 🟡 (2026-11-22 08:46Z) Last commit 2089358c" in g


# ---------------------------------------------------------------- instructions
def _instr(name: str) -> str:
    return (common.instruction_dir() / name).read_text(encoding="utf-8")


def test_observer_instruction_asks_for_full_utc_stamp_on_every_line() -> None:
    txt = _instr("observer.md")
    assert "(YYYY-MM-DD HH:MMZ)" in txt
    assert "(HH:MM) <observation>" not in txt


def test_observer_instruction_keeps_identifiers_verbatim_with_an_example() -> None:
    txt = _instr("observer.md")
    for kind in ("commit sha", "file path", "number", "branch", "date", "decision id"):
        assert kind in txt, kind
    assert re.search(r"decision ids? \(e\.g\. [^)]+\)", txt) and "2089358c" in txt  # shown as is
    assert "Good: " in txt and "Bad: " in txt
    assert "never round" in txt.lower()


def test_reflector_instruction_keeps_identifiers_and_orders_timeline() -> None:
    txt = _instr("reflection.md")
    assert "(YYYY-MM-DD HH:MMZ)" in txt
    assert "oldest first" in txt.lower()
    assert "never round" in txt.lower()
    assert re.search(r"decision ids? \(e\.g\. [^)]+\)", txt) and "2089358c" in txt


# ---------------------------------------------------------------- giving back (context.py)
@pytest.mark.parametrize(
    ("line", "words"),
    [
        ("* 🟡 (08:46) threshold chosen", {"threshold", "chosen"}),
        ("* 🟡 (2026-11-22 08:46Z) threshold chosen", {"threshold", "chosen"}),
        ("* 🟡 (2026-11-22 08:46Z) eşik seçildi", {"esik", "secildi"}),  # Turkish letters folded
    ],
)
def test_record_stamp_is_not_a_content_word(line: str, words: set[str]) -> None:
    assert context._words(line) == words


def test_session_start_gives_back_lines_with_either_stamp(env: Path) -> None:
    text = (
        SHORT
        + "<!-- observation 2026-11-22T00:10Z threshold bytes 0-9 conversation a -->\n"
        + FULL
        + "\n<current-task> The format work </current-task>\n"
    )
    _write(common.data_file("observations", "TEST"), text)
    out = context.session_start({"session_id": "s1", "source": "compact"})
    assert out is not None
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert "(17:22) The status line" in ctx
    assert "(2026-11-22 00:03Z) tools/memlayer/observer.py" in ctx
    assert "Current task: The format work" in ctx


def _recall_memory(env: Path) -> None:
    _write(
        common.data_file("observations", "OLD"),
        "Date: 2026-11-20\n"
        "* 🔴 (10:00) Push is rejected by the classifier; it needs an autoMode.allow rule\n"
        "* 🟡 (11:00) The observer model Haiku is chosen\n",
    )
    _write(
        common.data_file("observations", "NEW"),
        "Date: 2026-11-22\n"
        "* 🔴 (2026-11-22 12:00Z) The observer model Sonnet 5.5 is chosen (instead of Haiku)\n",
    )


def test_recall_full_stamp_record_supersedes_a_short_stamp_one(env: Path) -> None:
    _recall_memory(env)
    ctx = context.recall("which observer model is chosen", "TEST")
    assert "Sonnet 5.5" in ctx and "2026-11-22 12:00" in ctx
    assert "model Haiku is chosen" not in ctx


def test_shared_stamp_digits_do_not_make_a_record_superseded(env: Path) -> None:
    # same day, one shared word: the date/time digits must not count as the second shared word
    _write(
        common.data_file("observations", "A"),
        "Date: 2026-11-22\n* 🟡 (2026-11-22 08:46Z) The shortening threshold is 6000 characters\n"
        "* 🟢 (2026-11-22 09:00Z) Ollama restarted (instead of 6000)\n",
    )
    c = memory.connect()
    memory.index_update(c)
    (i,) = c.execute("SELECT id FROM records WHERE text LIKE '%shortening%'").fetchone()
    assert not context._superseded(c, memory.fetch(c, i))


def test_observer_prompt_slice_lines_carry_the_date(env: Path) -> None:
    t = write_transcript(env / "t.jsonl", [user("hello", ts="2026-11-22T08:46:00Z")])
    k = memory.transcript_slice("TEST", str(t))
    assert "(2026-11-22 08:46) USER: hello" in k["text"]


# ---------------------------------------------------------------- the fixed words
def test_instructions_ask_for_the_fixed_words_and_the_conversations_language() -> None:
    obs, refl, summ = (_instr(f"{n}.md") for n in ("observer", "reflection", "summarization"))
    for tag in common.TASK_TAGS:
        assert f"<{tag}>" in obs and f"</{tag}>" in obs
    for heading in common.REFLECTION_HEADINGS:
        assert f"### {heading}\n" in refl
    for label in common.KNOWLEDGE_LABELS:
        assert f"* **{label}**" in refl
    word, (topic, old, new) = common.CHANGE_WORD, common.CHANGE_FIELDS
    assert f"`{word} [<work id>] {topic}: <topic> | {old}: <old value> | {new}: <new value>`" in obs
    assert '"X (instead of Y)"' in obs and '"[redacted]"' in obs and '"[redacted]"' in refl
    for txt in (obs, refl, summ):
        assert "language" in txt
    assert '"[tool result]"' in obs and "USER:" in obs  # the slice's words (memory.py)
