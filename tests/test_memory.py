"""Core: transcript slice, Markdown → SQLite index synchronisation, search and RRF."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest
from conftest import assistant, tool_result, tool_use, user, write_transcript

from memlayer import common, memory


def test_slice_reads_conversation_and_skips_noise(env: Path) -> None:
    t = write_transcript(
        env / "t.jsonl",
        [
            user("why is pytest red?"),
            assistant("Looking into it."),
            tool_use("Bash", "uv run pytest"),
            tool_result("x" * 10_000, error=True),
            user("side agent text", isSidechain=True),
            user("<local-command>meta</local-command>", isMeta=True),
            user("Summary: the earlier conversation …", isCompactSummary=True),
            json.dumps(
                {
                    "type": "attachment",
                    "timestamp": "2026-11-21T10:05:00Z",
                    "attachment": {"type": "queued_command", "prompt": "a queued message"},
                }
            ),
            json.dumps({"type": "api-request-blob", "message": "too-large"}),
            "broken line {",
        ],
    )
    r = memory.transcript_slice("TEST", str(t), advance=False)
    m = r["text"]
    assert "USER: why is pytest red?" in m
    assert "ASSISTANT: Looking into it." in m
    assert "[tool Bash] uv run pytest" in m
    assert "[tool result (ERROR)]" in m and "output shortened" in m
    assert len(m) < 6000
    assert "side agent" not in m and "meta" not in m and "Summary: the earlier" not in m
    assert "a queued message" in m
    assert "(2026-11-21 10:00)" in m


def test_slice_masks_secrets(env: Path) -> None:
    t = write_transcript(env / "t.jsonl", [user("log in with password=hunter2")])
    assert "hunter2" not in memory.transcript_slice("TEST", str(t), advance=False)["text"]


def test_slice_cursor_advances_and_resets(env: Path) -> None:
    t = write_transcript(env / "t.jsonl", [user("first")])
    r1 = memory.transcript_slice("TEST", str(t), advance=True)
    assert "first" in r1["text"]
    assert memory.transcript_slice("TEST", str(t), advance=True)["text"] == ""
    write_transcript(t, [user("second")], append=True)
    r3 = memory.transcript_slice("TEST", str(t), advance=True)
    assert "second" in r3["text"] and "first" not in r3["text"]
    # a half-written last line is left for the next round
    with t.open("a") as fh:
        fh.write('{"type": "user", "message": {"role": "us')
    assert memory.transcript_slice("TEST", str(t), advance=True)["text"] == ""
    # transcript replaced by a shorter file → start over
    write_transcript(t, [user("third")])
    assert "third" in memory.transcript_slice("TEST", str(t), advance=True)["text"]


def test_slice_new_transcript_starts_from_zero(env: Path) -> None:
    a = write_transcript(env / "a.jsonl", [user("session one")])
    memory.transcript_slice("TEST", str(a), advance=True)
    b = write_transcript(env / "b.jsonl", [user("session two")])
    assert "session two" in memory.transcript_slice("TEST", str(b), advance=True)["text"]


def test_measure_new_is_incremental(env: Path) -> None:
    t = write_transcript(env / "t.jsonl", [user("a" * 400)])
    n1 = memory.measure_new("TEST", str(t))
    assert n1 >= 400
    write_transcript(t, [user("b" * 800)], append=True)
    n2 = memory.measure_new("TEST", str(t))
    assert n2 >= n1 + 800
    memory.transcript_slice("TEST", str(t), advance=True)  # observation consumed it
    assert memory.measure_new("TEST", str(t)) == 0


# ---------------------------------------------------------------- index
def _observations(name: str, body: str) -> Path:
    p = common.session_file("observations", name)
    p.write_text(body, encoding="utf-8")
    return p


OBSERVATIONS = """Date: 2026-11-21
* 🔴 (14:41) Decisions merged into main: 74c7140a (fast-forward).
  * -> 9 decision files in docs/decisions/
* 🟡 (17:22) Status line sensor installed; context 724K
<!-- observation 2026-11-21T17:30Z -->

<current-task> Memory analysis </current-task>
<next-step> Read the answers </next-step>
"""


def test_parse_markdown_records(env: Path) -> None:
    p = _observations("TEST", OBSERVATIONS)
    recs = memory.parse_markdown(p)
    assert len(recs) == 2
    assert recs[0].date == "2026-11-21" and recs[0].time == "14:41"
    assert "9 decision files" in recs[0].text
    assert all("current-task" not in r.text and "<!--" not in r.text for r in recs)


def test_index_follows_changes_and_deletions(env: Path) -> None:
    p = _observations("TEST", OBSERVATIONS)
    c = memory.connect()
    memory.index_update(c)
    assert c.execute("SELECT count(*) FROM records").fetchone()[0] == 2
    p.write_text(OBSERVATIONS + "* 🟢 (18:00) New item: reflector instruction\n", encoding="utf-8")
    os.utime(p, (p.stat().st_atime, p.stat().st_mtime + 5))
    memory.index_update(c)
    assert c.execute("SELECT count(*) FROM records").fetchone()[0] == 3
    assert [r["title"] for r in memory.search("reflector instruction", n=5)]
    p.unlink()
    memory.index_update(c)
    assert c.execute("SELECT count(*) FROM records").fetchone()[0] == 0
    assert memory.search("reflector", n=5) == []
    assert c.execute("SELECT count(*) FROM words WHERE words MATCH 'reflector'").fetchone()[0] == 0


def test_index_rebuilds_from_markdown_when_db_deleted(env: Path) -> None:
    _observations("TEST", OBSERVATIONS)
    memory.index_update(memory.connect())
    common.data_dir().joinpath("memory.db").unlink()
    memory.index_update(memory.connect())
    assert memory.search("74c7140a", n=3)[0]["text"].startswith("* 🔴 (14:41)")


def test_search_diacritics_and_partial_words(env: Path) -> None:
    _observations("TEST", "Date: 2026-11-21\n* 🔴 (10:00) Kararlar şemaya işlendi\n")
    assert memory.search("semaya", n=3)  # ş ↔ s
    assert memory.search("karar", n=3)  # trigram: karar ⊂ kararlar


def test_index_covers_decision_and_team_files(env: Path) -> None:
    k = env / "decisions"
    k.mkdir()
    (k / "2026-11-21-observer-model.md").write_text(
        "# Decision: observer model\n\nThe observer runs on Sonnet 5.5.\n"
    )
    (env / "knowledge.md").write_text(
        "### Pitfall\n* **Push refused**: autoMode.allow is needed.\n"
    )
    res = memory.search("observer Sonnet", n=5)
    assert res and res[0]["kind"] == "decision"
    assert memory.search("autoMode", n=5)[0]["kind"] == "team"


def test_rrf_prefers_items_high_in_several_lists() -> None:
    scores = memory.rrf([[1, 2, 3], [3, 2, 9], [2]])
    assert max(scores, key=scores.__getitem__) == 2
    assert scores[3] > scores[1]
    assert abs(scores[9] - 1 / 63) < 1e-9  # third place: 1/(60 + 3)


def test_search_reports_list_membership(env: Path) -> None:
    _observations("TEST", OBSERVATIONS)
    r = memory.search("status line sensor", n=3)
    assert r[0]["lists"] >= {"words", "meaning"}


def test_an_index_of_another_schema_is_rebuilt(env: Path) -> None:
    _observations("TEST", OBSERVATIONS)
    db = common.data_dir() / "memory.db"
    other = sqlite3.connect(db)
    other.executescript(
        "CREATE TABLE records(id INTEGER PRIMARY KEY, path TEXT, title TEXT, text TEXT);"
        "CREATE VIRTUAL TABLE words USING fts5"
        "(heading, body, content='records', content_rowid='id');"
    )
    other.close()
    assert memory.search("74c7140a", n=3)


def test_slice_with_limit_stops_at_a_whole_record(env: Path) -> None:
    t = write_transcript(env / "t.jsonl", [user(f"record {i} " + "x" * 1000) for i in range(10)])
    r = memory.transcript_slice("TEST", str(t), max_chars=3500)
    assert "record 0" in r["text"] and "record 3" not in r["text"]
    assert r["more"] and 0 < r["end"] < t.stat().st_size
    rest = memory.transcript_slice("TEST", str(t))
    assert not rest["more"] and rest["end"] == t.stat().st_size
    one = memory.transcript_slice("TEST", str(t), max_chars=10)  # at least one record, never zero
    assert "record 0" in one["text"] and one["end"] > 0


# ---------------------------------------------------------------- the command line
SID = "0f3c2a1b-aaaa-bbbb-cccc-000000000001"


def _help(args: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    with pytest.raises(SystemExit) as e:
        memory.main([*args, "--help"])
    assert e.value.code == 0
    return capsys.readouterr().out


def test_cli_help_shows_the_commands_and_their_options(capsys: pytest.CaptureFixture[str]) -> None:
    top = _help([], capsys)
    for name in ("search", "index", "slice", "session", "on", "off", "status", "install"):
        assert name in top
    subs = _help(["search"], capsys) + _help(["index"], capsys) + _help(["session"], capsys)
    for option in ("--docs", "--own", "--seconds", "--overwrite", "--list"):
        assert option in subs


def test_cli_commands(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert memory.main(["search", "74c7140a", "--own"]) == 0  # nothing is indexed yet
    assert "No matching record in memory." in capsys.readouterr().out
    _observations("TEST", OBSERVATIONS)
    assert memory.main(["index", "--seconds", "0"]) == 0
    assert json.loads(capsys.readouterr().out)["total"] > 0
    assert memory.main(["search", "74c7140a", "--own"]) == 0
    out = capsys.readouterr().out
    assert "(score " in out and "lists: " in out and "\n  source: " in out
    assert memory.main(["search", "74c7140a", "--own", "--json"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res and {"path", "kind", "title", "text", "date", "time", "session", "position"} <= set(
        res[0]
    )
    assert {"score", "cosine", "lists"} <= set(res[0])
    assert memory.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "Memory layer: on" in out and "Data root: " in out and "Search index: " in out
    assert memory.main(["slice", "TEST"]) == 0
    assert "no transcript file" in capsys.readouterr().out


def test_cli_session_mapping(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", SID)
    assert memory.main(["session", "QA"]) == 0
    assert "(written: " in capsys.readouterr().out
    assert memory.main(["session", "QA"]) == 0
    assert "(already so: " in capsys.readouterr().out
    assert memory.main(["session", "DEV"]) == 1
    assert "is already mapped to QA" in capsys.readouterr().out
    assert memory.main(["session", "DEV", "--overwrite"]) == 0
    assert "(written: " in capsys.readouterr().out
    assert memory.main(["session"]) == 0
    assert f"{SID}  DEV  (mapping)" in capsys.readouterr().out
    assert memory.main(["session", "--list"]) == 0
    assert f"{SID}  DEV" in capsys.readouterr().out
    assert memory.main(["session", "QA", "--list"]) == 2
    assert "--list cannot be used" in capsys.readouterr().out


def test_slow_mark_is_kept_per_model(env: Path) -> None:
    runtime = common.data_dir() / "runtime"
    assert memory.slow_mark("nomic-embed-text:latest") == (
        runtime / "embed-slow.nomic-embed-text_latest"
    )
    assert memory.slow_mark(memory.embed_model()) == runtime / "embed-slow"
