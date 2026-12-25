"""Giving memory back: session start, compaction instructions, per-message recall."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from memlayer import common, context, memory, observer


def _write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _session_files(env: Path, name: str = "TEST") -> None:
    _write(
        env / "data" / "reflections" / name / "reflections.md",
        "### Current state\nThe shortener is written.\n### Key decisions\n- threshold 6.000\n",
    )
    _write(
        env / "data" / "observations" / name / "observations.md",
        "Date: 2026-11-21\n* 🔴 (19:30) User: threshold 6.000 characters\n"
        "* ✅ (19:40) compression.py finished\n\n"
        "<current-task> Writing the observer </current-task>\n"
        "<next-step> Test the Stop trigger </next-step>\n",
    )


# ---------------------------------------------------------------- SessionStart
def test_session_start_gives_reflection_observations_task_and_board(env: Path) -> None:
    _session_files(env)
    _write(env / "progress" / "TEST.md", "# Progress\n- step 3 is under way\n")
    _write(
        env / "board.md",
        "## 2026-11-21T19:00Z · Session LEAD → TEST\nSTART work\nStatus: open\n\n"
        "## 2026-11-21T19:01Z · Session LEAD → OTHER\nfor someone else\nStatus: open\n",
    )
    out = context.session_start({"session_id": "s1", "source": "compact"})
    assert out is not None
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert out["hookSpecificOutput"]["hookEventName"] == "SessionStart"
    assert "The shortener is written" in ctx
    assert "compression.py finished" in ctx
    assert "Writing the observer" in ctx and "Test the Stop trigger" in ctx
    assert "step 3 is under way" in ctx
    assert "START work" in ctx and "for someone else" not in ctx
    assert "for details read" in ctx.lower()
    assert str(common.data_file("observations", "TEST")) in ctx


def test_subagent_session_start_gives_nothing_and_leaves_the_board_unread(env: Path) -> None:
    # Claude Code fires SessionStart(compact) inside a subagent with the parent's session_id plus
    # agent_id: the parent's memory and board messages are not for the subagent, and the board
    # position must not move, or the session itself would never see them
    _session_files(env)
    _write(
        env / "board.md", "## 2026-11-21T19:00Z · Session LEAD → TEST\nSTART work\nStatus: open\n"
    )
    sub = context.session_start({"session_id": "s1", "source": "compact", "agent_id": "a575c6b9"})
    assert sub is None
    st = common.read_state("TEST")
    assert "board_position" not in st
    assert st["counters"]["subagent_starts"] == 1
    assert "start_contexts" not in st["counters"]
    out = context.session_start({"session_id": "s1", "source": "compact"})
    assert out is not None
    assert "START work" in out["hookSpecificOutput"]["additionalContext"]


def test_session_start_respects_the_10k_cap(env: Path) -> None:
    _write(common.data_file("reflections", "TEST"), "### Current state\n" + "y" * 20_000)
    _write(
        common.data_file("observations", "TEST"),
        "Date: 2026-11-21\n" + "".join(f"* 🟡 (10:{i % 60:02d}) {'g' * 300}\n" for i in range(200)),
    )
    _write(env / "progress" / "TEST.md", "i" * 20_000)
    _write(
        env / "board.md",
        "".join(
            f"## 2026-11-21T10:{i:02d}Z · Session LEAD → TEST\n{'p' * 1400}\nStatus: open\n\n"
            for i in range(30)
        ),
    )
    out = context.session_start({"session_id": "s1", "source": "startup"})
    assert out is not None
    assert len(out["hookSpecificOutput"]["additionalContext"]) <= 10_000


def test_session_start_without_memory_still_answers(env: Path) -> None:
    out = context.session_start({"session_id": "s1", "source": "startup"})
    assert out is not None and "memory" in out["hookSpecificOutput"]["additionalContext"].lower()


def test_session_start_after_compaction_waits_for_forced_observation(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    waited: list[float] = []
    monkeypatch.setattr(observer, "wait_forced", lambda name, timeout: waited.append(timeout))
    context.session_start({"session_id": "s1", "source": "compact"})
    assert waited and waited[0] > 0
    waited.clear()
    context.session_start({"session_id": "s1", "source": "startup"})
    assert not waited


# ---------------------------------------------------------------- PreCompact / PostCompact
def test_pre_compact_forces_observation_and_prints_instructions(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(observer, "spawn", lambda *a, **k: calls.append((a, k)))
    text = context.pre_compact(
        {"session_id": "s1", "transcript_path": "/t.jsonl", "trigger": "auto"}
    )
    assert calls and "forced" in json.dumps(calls)
    assert "short" in text.lower() and "next step" in text.lower()
    assert len(text) < 10_000


def test_post_compact_counts_and_second_one_hands_over(env: Path) -> None:
    _session_files(env)
    _write(env / "board.md", "")
    context.post_compact({"session_id": "s1", "trigger": "auto", "compact_summary": "summary"})
    assert common.read_state("TEST")["compactions"] == 1
    assert not (env / "data" / "sessions" / "TEST" / "handover.md").exists()
    context.post_compact({"session_id": "s1", "trigger": "auto", "compact_summary": "summary"})
    assert common.read_state("TEST")["compactions"] == 2
    note = (env / "data" / "sessions" / "TEST" / "handover.md").read_text(encoding="utf-8")
    assert "The shortener is written" in note and "Test the Stop trigger" in note
    board = (env / "board.md").read_text(encoding="utf-8")
    assert "· Session TEST → " in board and "NEW-SESSION TEST" in board and "main context" in board
    assert '"You are Session TEST."' in board  # the line that opens the next session by name
    # the orchestrator decides; the message asks no work of anyone
    assert board.rstrip("\n").splitlines()[-1] == "Status: info"
    assert "Status: open" not in board
    assert board.startswith("\n## ") or board.startswith("## ")


# A compaction inside a subagent (Agent tool) reaches the same hooks with the parent's session_id;
# Claude Code adds ``agent_id`` to the hook input then. It is not the session's own compaction and
# must not lead to a NEW-SESSION message.
_SUB = {"agent_id": "a575c6b9bb581686e", "agent_type": "builder"}


def test_subagent_post_compact_counts_apart_and_hands_nothing_over(env: Path) -> None:
    _session_files(env)
    _write(env / "board.md", "")
    for _ in range(4):
        context.post_compact(
            {"session_id": "s1", "trigger": "auto", "compact_summary": "s", **_SUB}
        )
    st = common.read_state("TEST")
    assert int(st.get("compactions", 0)) == 0 and "last_compaction" not in st
    assert st["counters"]["subagent_compactions"] == 4
    assert not (env / "data" / "sessions" / "TEST" / "handover.md").exists()
    assert (env / "board.md").read_text(encoding="utf-8") == ""


def test_subagent_marked_only_by_its_transcript_path_counts_apart(env: Path) -> None:
    _write(env / "board.md", "")
    tp = "/p/-x/fcf1b58b-58c6-42a9-8830-ad995ea90fbf/subagents/agent-a575c6b9bb581686e.jsonl"
    for _ in range(2):
        context.post_compact({"session_id": "s1", "trigger": "auto", "transcript_path": tp})
    st = common.read_state("TEST")
    assert int(st.get("compactions", 0)) == 0 and st["counters"]["subagent_compactions"] == 2
    assert (env / "board.md").read_text(encoding="utf-8") == ""


def test_main_agent_type_alone_is_not_a_subagent() -> None:
    """``agent_type`` is also set for a main session started with ``claude --agent``."""
    assert not common.subagent({"session_id": "s1", "agent_type": "builder"})
    assert not common.subagent(
        {"session_id": "s1", "agent_id": "", "transcript_path": "/p/s1.jsonl"}
    )
    assert common.subagent({"session_id": "s1", **_SUB})


def test_subagent_pre_compact_leaves_the_session_alone(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(observer, "spawn", lambda *a, **k: calls.append((a, k)))
    text = context.pre_compact(
        {"session_id": "s1", "transcript_path": "/t.jsonl", "trigger": "auto", **_SUB}
    )
    assert text == "" and not calls
    st = common.read_state("TEST")
    assert "last_pre_compaction" not in st and "forced_pending" not in st
    # the main session's own compaction right after still forces an observation
    text = context.pre_compact(
        {"session_id": "s1", "transcript_path": "/t.jsonl", "trigger": "auto"}
    )
    assert calls and "forced" in json.dumps(calls) and "next step" in text.lower()
    st = common.read_state("TEST")
    assert st["last_pre_compaction"] and st["forced_pending"]


def test_main_compactions_between_subagent_ones_still_hand_over(env: Path) -> None:
    _session_files(env)
    _write(env / "board.md", "")
    main = {"session_id": "s1", "trigger": "auto", "compact_summary": "summary"}
    sub = {**main, **_SUB}
    for inp in (sub, sub, main, sub):  # the 2nd compaction overall is a subagent's
        context.post_compact(inp)
    assert (env / "board.md").read_text(encoding="utf-8") == ""
    assert not (env / "data" / "sessions" / "TEST" / "handover.md").exists()
    context.post_compact(main)  # the main context's 2nd compaction
    st = common.read_state("TEST")
    assert st["compactions"] == 2 and st["counters"]["subagent_compactions"] == 3
    note = (env / "data" / "sessions" / "TEST" / "handover.md").read_text(encoding="utf-8")
    assert "at compaction 2" in note
    board = (env / "board.md").read_text(encoding="utf-8")
    assert board.count("NEW-SESSION TEST") == 1 and "compaction 2" in board


def test_handover_addressee_from_file_when_env_is_missing(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`claude --bg` does not pass the command line env: the orchestrator name comes from a file
    of the data root; no file and no env means "everyone"."""
    monkeypatch.delenv("MEMLAYER_ORCHESTRATOR", raising=False)
    _session_files(env)
    _write(env / "board.md", "")
    _write(env / "data" / "sessions" / "orchestrator", "LEAD\n")
    for _ in range(2):
        context.post_compact({"session_id": "s1", "trigger": "auto", "compact_summary": "summary"})
    assert "Session TEST → LEAD\n" in (env / "board.md").read_text(encoding="utf-8")
    monkeypatch.setenv("MEMLAYER_ORCHESTRATOR", "LEAD3")  # the env wins
    assert common.orchestrator() == "LEAD3"
    monkeypatch.delenv("MEMLAYER_ORCHESTRATOR")
    (env / "data" / "sessions" / "orchestrator").unlink()
    assert common.orchestrator() == "everyone"
    assert "orchestrator" in common._RESERVED  # never taken for a session directory


def test_handover_not_written_to_board_for_unnamed_sessions(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MEMLAYER_SESSION", raising=False)
    _write(env / "board.md", "")
    for _ in range(2):
        context.post_compact({"session_id": "abcdef0123", "trigger": "auto"})
    assert (env / "board.md").read_text() == ""
    assert (env / "data" / "sessions" / "s-abcdef01" / "handover.md").is_file()


# ---------------------------------------------------------------- per-message recall
def _memory(env: Path) -> None:
    _write(
        common.data_file("observations", "OLD"),
        "Date: 2026-11-20\n"
        "* 🔴 (10:00) Push is rejected by the classifier; it needs an autoMode.allow rule\n"
        "* 🟡 (11:00) The observer model Haiku is chosen\n"
        "Date: 2026-11-21\n"
        "* 🔴 (12:00) The observer model Sonnet 5.5 is chosen (instead of Haiku)\n",
    )


def test_recall_gives_sourced_records_with_warning(env: Path) -> None:
    _memory(env)
    ctx = context.recall("why is push rejected autoMode", "TEST")
    assert "autoMode.allow" in ctx
    assert "observations.md" in ctx and "2026-11-20" in ctx
    assert "check them against" in ctx


def test_recall_drops_superseded_record(env: Path) -> None:
    _memory(env)
    ctx = context.recall("which observer model is chosen", "TEST")
    assert "Sonnet 5.5" in ctx and "\n  source: " in ctx
    assert "model Haiku is chosen" not in ctx


def test_recall_needs_both_keyword_and_meaning(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _memory(env)

    def orthogonal(texts: list[str], prefix: str, **_: object) -> list[list[float]]:
        return [[1.0, 0.0] if prefix.startswith("search_query") else [0.0, 1.0] for _ in texts]

    monkeypatch.setattr(memory, "embed", orthogonal)
    common.data_dir().joinpath("memory.db").unlink(missing_ok=True)
    assert context.recall("why is push rejected autoMode", "TEST") == ""


def test_recall_off_when_meaning_search_unavailable(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _memory(env)
    monkeypatch.setattr(memory, "embed", lambda texts, prefix, **_: None)
    assert context.recall("why is push rejected autoMode", "TEST") == ""


def test_recall_nothing_for_unrelated_message(env: Path) -> None:
    _memory(env)
    assert context.recall("the coffee machine broke down", "TEST") == ""


@pytest.mark.parametrize(
    "prompt",
    [
        "DEV heartbeat: set the Monitor up again if it is not running; push autoMode",
        "<task-notification><task-id>x</task-id> push autoMode</task-notification>",
        "<<autonomous-loop-dynamic>>",
        "continue",
    ],
)
def test_recall_skips_heartbeat_and_system_messages(env: Path, prompt: str) -> None:
    _memory(env)
    assert context.recall(prompt, "TEST") == ""


def test_recall_is_capped(env: Path) -> None:
    body = "Date: 2026-11-21\n" + "".join(
        f"* 🟡 (10:{i:02d}) record {i}: {'push autoMode rejected ' * 40}\n" for i in range(30)
    )
    _write(common.data_file("observations", "OLD"), body)
    ctx = context.recall("push autoMode rejected", "TEST")
    assert 0 < ctx.count("source:") <= 5
    assert len(ctx) <= context.RECALL_TOTAL_CHARS == 6_000


def test_recall_decision_file_wins(env: Path) -> None:
    _memory(env)
    _write(
        env / "decisions" / "2026-11-21-push.md",
        "# Decision: push rule\n\nWhy push is rejected: the autoMode.allow rule is missing.\n",
    )
    ctx = context.recall("why is push rejected autoMode", "TEST")
    assert ctx.index("2026-11-21-push.md") < ctx.index("observations.md")
    assert "decision file" in ctx.lower()


def test_user_prompt_hook_output_shape(env: Path) -> None:
    _memory(env)
    out = context.user_prompt({"session_id": "s1", "prompt": "why is push rejected autoMode"})
    assert out is not None
    assert out["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    assert "autoMode" in out["hookSpecificOutput"]["additionalContext"]
    assert context.user_prompt({"session_id": "s1", "prompt": "the coffee machine"}) is None


def test_counters_for_measurement(env: Path) -> None:
    _memory(env)
    context.user_prompt({"session_id": "s1", "prompt": "why is push rejected autoMode"})
    context.user_prompt({"session_id": "s1", "prompt": "how does the coffee machine work"})
    context.session_start({"session_id": "s1", "source": "startup"})
    c = common.read_state("TEST")["counters"]
    assert c["prompts"] == 2 and c["recalls"] == 1 and c["recall_records"] >= 1
    assert c["start_contexts"] == 1 and c["start_chars"] > 0


# ---------------------------------------------------------------- board-message recall
BOARD_HEAD = "## 2026-11-22T08:54Z · Session LEAD → TEST"
PUSH = (BOARD_HEAD, "Why is push rejected? Look at the autoMode rule, then report.")


def _board(*msgs: tuple[str, str]) -> str:
    return "".join(
        f"\n{head}\nReply: 2026-11-22T08:53Z\n{body}\nStatus: open\n" for head, body in msgs
    )


def _bash_read(stdout: str, command: str = "tail -n 40 /main/.memlayer/sessions/board.md") -> dict:
    return {
        "session_id": "s1",
        "tool_name": "Bash",
        "tool_input": {"command": command},
        "tool_response": {
            "stdout": stdout,
            "stderr": "",
            "interrupted": False,
            "isImage": False,
            "noOutputExpected": False,
        },
        "tool_use_id": "toolu_board",
    }


def _read_tool(resp: object, path: str = "/main/.memlayer/sessions/board.md") -> dict:
    return {
        "session_id": "s1",
        "tool_name": "Read",
        "tool_input": {"file_path": path},
        "tool_response": resp,
    }


def test_board_message_read_by_bash_gives_recall_in_a_work_session(env: Path) -> None:
    _memory(env)
    out = context.on_post_tool_use(_bash_read(_board(PUSH)))
    assert out is not None
    hso = out["hookSpecificOutput"]
    assert hso["hookEventName"] == "PostToolUse"
    assert "updatedToolOutput" not in hso  # short output: never rewritten
    ctx = hso["additionalContext"]
    assert "autoMode.allow" in ctx and "source:" in ctx and "check them against" in ctx
    assert "board message" in ctx and "08:54Z" in ctx
    st = common.read_state("TEST")
    c = st["counters"]
    assert c["board_recalls"] == 1 and c["board_recall_records"] >= 1
    assert "recalls" not in c and "recall_records" not in c  # per-message ones stay apart
    assert BOARD_HEAD in st["board_recalled"]


def test_board_message_gets_recall_only_once(env: Path) -> None:
    _memory(env)
    assert context.on_post_tool_use(_bash_read(_board(PUSH))) is not None
    # read again by another command, with grep's line-number prefixes: nothing new
    grep = "\n".join(f"{i + 100}:{ln}" for i, ln in enumerate(_board(PUSH).splitlines()))
    again = _bash_read(grep, "grep -n -A3 TEST .memlayer/sessions/board.md")
    assert context.on_post_tool_use(again) is None
    assert common.read_state("TEST")["counters"]["board_recalls"] == 1


def test_board_message_read_by_grep_n_is_understood(env: Path) -> None:
    _memory(env)
    lines = _board(PUSH).strip("\n").splitlines()
    text = "\n".join(
        f"{i + 7}{':' if ln.startswith('## ') else '-'}{ln}" for i, ln in enumerate(lines)
    )
    out = context.on_post_tool_use(_bash_read(text, "grep -n -A3 '→ TEST' board.md"))
    assert out is not None and "autoMode.allow" in out["hookSpecificOutput"]["additionalContext"]


@pytest.mark.parametrize("shape", ["file", "numbered"])
def test_board_message_read_by_read_tool_gives_recall(env: Path, shape: str) -> None:
    _memory(env)
    text = _board(PUSH)
    if shape == "file":
        resp: object = {
            "type": "text",
            "file": {
                "filePath": "/main/.memlayer/sessions/board.md",
                "content": text,
                "numLines": 5,
            },
        }
    else:  # line-number-prefixed text, as the model sees it
        resp = "\n".join(f"{i + 1:>6}\t{ln}" for i, ln in enumerate(text.splitlines()))
    out = context.on_post_tool_use(_read_tool(resp))
    assert out is not None
    assert out["hookSpecificOutput"]["hookEventName"] == "PostToolUse"
    assert "updatedToolOutput" not in out["hookSpecificOutput"]  # Read is never shortened
    assert "autoMode.allow" in out["hookSpecificOutput"]["additionalContext"]
    assert common.read_state("TEST")["counters"]["board_recalls"] == 1


def test_board_recall_gives_at_most_three_records(env: Path) -> None:
    body = "Date: 2026-11-21\n" + "".join(
        f"* 🟡 (10:{i:02d}) record {i}: {'push autoMode rejected ' * 40}\n" for i in range(30)
    )
    _write(common.data_file("observations", "OLD"), body)
    out = context.on_post_tool_use(_bash_read(_board((BOARD_HEAD, "push autoMode rejected"))))
    assert out is not None
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert 0 < ctx.count("source:") <= context.BOARD_RECALL_MAX == 3
    assert len(ctx) <= context.RECALL_TOTAL_CHARS


@pytest.mark.parametrize(
    "body",
    [
        "the coffee machine broke down",
        "DEV heartbeat: set the Monitor up again if it is not running; push autoMode",
        "<task-notification><task-id>x</task-id> push autoMode</task-notification>",
        "<<autonomous-loop-dynamic>>",
        "continue",
    ],
)
def test_board_recall_keeps_the_per_message_guards(env: Path, body: str) -> None:
    _memory(env)
    assert context.on_post_tool_use(_bash_read(_board((BOARD_HEAD, body)))) is None
    assert "board_recalls" not in common.read_state("TEST").get("counters", {})


def test_board_recall_off_when_meaning_search_unavailable(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _memory(env)
    monkeypatch.setattr(memory, "embed", lambda texts, prefix, **_: None)
    assert context.on_post_tool_use(_bash_read(_board(PUSH))) is None


@pytest.mark.parametrize(
    "head",
    [
        "## 2026-11-22T08:54Z · Session TEST → LEAD",  # its own message
        "## 2026-11-22T08:54Z · Session LEAD → WEB3",  # someone else's
        "## 2026-11-22T08:54Z · Session LEAD → TEST-B",  # "TEST-B" is not "TEST"
    ],
)
def test_board_recall_only_for_messages_addressed_to_the_session(env: Path, head: str) -> None:
    _memory(env)
    assert context.on_post_tool_use(_bash_read(_board((head, PUSH[1])))) is None


def test_board_recall_for_messages_to_everyone(env: Path) -> None:
    _memory(env)
    msg = ("## 2026-11-22T09:00Z · Session LEAD → everyone", PUSH[1])
    assert context.on_post_tool_use(_bash_read(_board(msg))) is not None


def test_board_recall_uses_the_newest_unseen_message(env: Path) -> None:
    _memory(env)
    older = (
        "## 2026-11-22T08:00Z · Session LEAD → TEST",
        "the coffee machine broke down, a new one is coming",
    )
    out = context.on_post_tool_use(_bash_read(_board(older, PUSH)))
    assert out is not None and "autoMode.allow" in out["hookSpecificOutput"]["additionalContext"]
    assert older[0] in common.read_state("TEST")["board_recalled"]


def test_board_recall_not_for_other_files_or_tools(env: Path) -> None:
    _memory(env)
    assert context.on_post_tool_use(_bash_read(_board(PUSH), "tail -n 40 notes.md")) is None
    assert context.on_post_tool_use(_read_tool(_board(PUSH), "/main/docs/notes.md")) is None
    grep = {
        "session_id": "s1",
        "tool_name": "Grep",
        "tool_input": {"path": ".memlayer/sessions/board.md"},
        "tool_response": {"content": _board(PUSH)},
    }
    assert context.on_post_tool_use(grep) is None


def test_board_recall_never_in_a_subagent(env: Path) -> None:
    _memory(env)
    inp = _bash_read(_board(PUSH)) | {"agent_id": "a8d807e27a52f5486"}
    assert context.on_post_tool_use(inp) is None
    st = common.read_state("TEST")
    assert "board_recalls" not in st.get("counters", {}) and not st.get("board_recalled")
    # the subagent did not consume it: the session itself still gets it
    inp.pop("agent_id")
    assert context.on_post_tool_use(inp) is not None


def test_long_board_output_is_shortened_and_recalled_at_once(env: Path) -> None:
    _memory(env)
    filler = "".join(
        _board((f"## 2026-11-21T{i % 24:02d}:00Z · Session WEB{i} → LEAD", "x" * 200))
        for i in range(40)
    )
    out = context.on_post_tool_use(_bash_read(filler + _board(PUSH)))
    assert out is not None
    hso = out["hookSpecificOutput"]
    assert hso["hookEventName"] == "PostToolUse"
    assert len(hso["updatedToolOutput"]["stdout"]) <= 6000
    assert "autoMode.allow" in hso["additionalContext"]
    c = common.read_state("TEST")["counters"]
    assert c["compressions"] == 1 and c["board_recalls"] == 1


def test_hook_entry_point_routes_post_tool_use_to_board_recall(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import io

    from memlayer import hooks

    _memory(env)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(_bash_read(_board(PUSH)))))
    assert hooks.main(["PostToolUse"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "autoMode.allow" in out["hookSpecificOutput"]["additionalContext"]


def test_hook_entry_point_leaves_other_reads_alone(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import io

    from memlayer import hooks

    inp = _read_tool({"type": "text", "file": {"content": _board(PUSH)}}, "/x/README.md")
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(inp)))
    assert hooks.main(["PostToolUse"]) == 0
    assert capsys.readouterr().out == ""
    assert not (common.data_dir() / "TEST").exists()  # left before anything was touched


def test_board_recall_drops_the_echo_of_the_message_itself(env: Path) -> None:
    """A record written around or after the message's time retells the message: not recalled."""
    _write(
        common.data_file("observations", "OLD"),
        "Date: 2026-11-22\n"
        "* 🔴 (08:50) Push is rejected by the classifier; it needs an autoMode.allow rule (echo)\n"
        "* 🔴 (09:30) Push is rejected by the classifier; autoMode.allow was added\n",
    )
    head = "## 2026-11-22T08:54Z · LEAD → TEST"
    assert context.on_post_tool_use(_bash_read(_board((head, PUSH[1])))) is None
    st = common.read_state("TEST")
    assert st["counters"]["board_reads"] == 1 and "board_recalls" not in st["counters"]


def test_board_recall_keeps_older_records_and_decisions_beside_the_echo(env: Path) -> None:
    _write(
        common.data_file("observations", "OLD"),
        "Date: 2026-11-20\n"
        "* 🔴 (10:00) Push is rejected by the classifier; it needs an autoMode.allow rule (first)\n"
        "Date: 2026-11-22\n"
        "* 🔴 (08:50) Push is rejected by the classifier; it needs an autoMode.allow rule (echo)\n",
    )
    head = "## 2026-11-22T08:54Z · LEAD → TEST"
    out = context.on_post_tool_use(_bash_read(_board((head, PUSH[1]))))
    assert out is not None
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert "(first)" in ctx and "(echo)" not in ctx


def test_echo_cutoff_reads_the_message_time() -> None:
    assert context._echo_cutoff("## 2026-11-22T08:54Z · LEAD → TEST") == ("2026-11-22", "08:39")
    assert context._echo_cutoff("## 2026-11-22T00:05Z · LEAD → TEST") == ("2026-11-21", "23:50")
    assert context._echo_cutoff("## a heading without a time") is None


# ---------------------------------------------------------------- values changed later
def test_recall_drops_a_record_a_later_change_line_replaced(env: Path) -> None:
    """A value a later session changed is not handed back as if it still held: guard 4 reads the
    observer's own change line."""
    _write(
        common.data_file("observations", "OLD"),
        "Date: 2026-11-20\n"
        "* 🔴 (10:00) shop-api decision 6: access tokens (JWT) expire after 12 minutes.\n"
        "* 🔴 (10:05) Decision 7: the session timeout is 30 minutes.\n",
    )
    _write(
        common.data_file("observations", "NEW"),
        "Date: 2026-11-22\n"
        "* 🔴 (2026-11-22 09:00Z) CHANGE [] topic: access token (JWT) expire minutes | old: 12 | "
        "new: 20 minutes; replacing the earlier 12\n",
    )
    ctx = context.recall("access token (JWT) expire after how many minutes", "TEST")
    assert "new: 20 minutes" in ctx
    assert "expire after 12 minutes" not in ctx
    # a record the change does not speak about stays
    ctx = context.recall("what is the session timeout in minutes decision", "TEST")
    assert "session timeout is 30 minutes" in ctx


def test_a_change_does_not_hide_a_record_written_after_it(env: Path) -> None:
    _write(
        common.data_file("observations", "OLD"),
        "Date: 2026-11-20\n"
        "* 🔴 (2026-11-20 09:00Z) CHANGE [] topic: access token (JWT) expiry | old: 12 | "
        "new: 20 minutes\n"
        "Date: 2026-11-25\n"
        "* 🔴 (10:00) access tokens (JWT) expire after 12 minutes again, load test result.\n",
    )
    ctx = context.recall("after how many minutes does an access token (JWT) expire now", "TEST")
    assert "expire after 12 minutes again" in ctx


def test_search_shows_a_replaced_record_with_a_note(
    env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A person's own search still shows the older record, and says a later one changed it."""
    _write(
        common.data_file("observations", "OLD"),
        "Date: 2026-11-20\n"
        "* 🔴 (10:00) shop-api decision 6: access tokens (JWT) expire after 12 minutes.\n",
    )
    _write(
        common.data_file("observations", "NEW"),
        "Date: 2026-11-22\n"
        "* 🔴 (2026-11-22 09:00Z) CHANGE [] topic: access token (JWT) expire minutes | old: 12 | "
        "new: 20 minutes\n",
    )
    assert memory.main(["search", "access token JWT expire minutes"]) == 0
    out = capsys.readouterr().out
    old, new = out.index("expire after 12 minutes"), out.index("new: 20 minutes")
    note = out.index("note: a later record changed this (2026-11-22 09:00)")
    assert old < note and (note < new or new < old)  # the note sits under the older record
    assert out.count("note: a later record changed this") == 1


# ---------------------------------------------------------------- the fixed words
def test_board_words_and_the_name_declaration(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert common.board_word("session") == "Session"
    assert common.board_word("new_session") == "NEW-SESSION"
    assert common.board_word("status_info") == "Status: info"
    assert common.declaration("QA") == "You are Session QA."
    assert common.declared_name(common.declaration("QA")) == "QA"  # what is quoted is what is read
    monkeypatch.delenv("MEMLAYER_ORCHESTRATOR", raising=False)
    assert common.orchestrator() == "everyone"


def test_a_message_to_everyone_reaches_every_other_session() -> None:
    assert context._addressed_to("## 2026-12-24T09:00Z · Session LEAD → everyone", "QA")
    assert not context._addressed_to("## 2026-12-24T09:00Z · Session LEAD → DEV", "QA")
    assert not context._addressed_to("## 2026-12-24T09:00Z · Session QA → everyone", "QA")


def test_the_observer_sees_the_boundary_words() -> None:
    # the three status marks
    for word in ("READY", "TESTS-DONE", "STUCK"):
        assert observer._BOUNDARY.search(f"… {word} …"), word
    assert not observer._BOUNDARY.search("already there")
