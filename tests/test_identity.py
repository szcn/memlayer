"""Session naming from the first prompt: one path for CLI ``--bg``, a Desktop child session
(``start_session``) and a session opened by hand.

``claude --bg`` hands the parent's ``MEMLAYER_SESSION`` to the sessions it opens, so the
environment alone can name another session. The first prompt's name declaration ("You are Session
QA" or a ``MEMLAYER_SESSION=QA`` line) writes ``names/<session_id>``; an existing mapping is
never overwritten silently.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from memlayer import common, context, memory

SID = "0cf87273-3825-4cd9-969f-4bc96a75d21e"
OTHER = "b4e8249c-eda2-4d8a-927a-61052c7c782c"


def _write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _ctx(out: dict | None) -> str:
    assert out is not None
    return out["hookSpecificOutput"]["additionalContext"]


def _no_ctx(out: dict | None) -> bool:
    """Nothing was handed back (the note for the person may still be there)."""
    return "hookSpecificOutput" not in (out or {})


# ---------------------------------------------------------------- declaration parsing
@pytest.mark.parametrize(
    ("prompt", "name"),
    [
        ("You are Session QA: you build the session name mapping. Read your brief.", "QA"),
        ("You are Session LEAD.", "LEAD"),
        ("You are Session DOCS (local test).", "DOCS"),
        ("You are Session WEB3. Your work: package 3.", "WEB3"),
        ("you are session OPS", "OPS"),
        ("MEMLAYER_SESSION=OPS\nBrief: docs/briefs/OPS.md", "OPS"),
        ("`MEMLAYER_SESSION=DEV`\nWork: the package", "DEV"),
        ("  You are Session LEAD.\n", "LEAD"),
        ("You are Session QA.\nYou are Session LEAD.", "QA"),  # only the first line counts
        ("**You are Session OPS.**", "OPS"),
        ("> You are Session OPS.", "OPS"),
        ("You are Session `OPS`.", "OPS"),
        ("You are Session ÇA1.", "CA1"),
        ("You\u00a0are Session OPS.", "OPS"),
        ("YOU ARE SESSION OPS.", "OPS"),
        ("You are Session C\u0327A1.", "CA1"),  # a decomposed Ç
        ("\n\n  You are Session QA\r\nBrief: x\r\n", "QA"),
        ("Background:\nYou are Session LEAD.\n\nTask: You are Session PERF.\nMeasure.", "PERF"),
        ("You are Session QA.\nFill in the template:\nTask:\na job", "QA"),  # the user's own Task:
    ],
)
def test_declared_name_is_read_from_a_line_start(prompt: str, name: str) -> None:
    assert common.declared_name(prompt) == name


@pytest.mark.parametrize(
    "prompt",
    [
        "",
        "Hello, what are we doing today?",
        "LEAD said: You are Session LEAD, write that",  # not at a line start
        'MEMLAYER_SESSION=LEAD claude --bg "..."',  # a command example, not a declaration
        "cd <repo> && MEMLAYER_SESSION=LEAD claude",
        "You are Session enabled.",  # a reserved data-directory name
        "You are Session runtime.",  # the folder of the first-prompt markers
        "You are Session s-0cf87273.",  # the unnamed prefix
        "You are Session " + "A" * 40 + ".",  # too long
        "You are Session ../LEAD.",
        "Look at this brief:\nYou are Session WEB2: package 2.",  # not the first line: pasted
        "```text\nYou are Session PERF.\n```",  # an example in a code block
        "You are Session DEV is what I wrote, but it was wrong.",  # narration, not a declaration
        "Environment:\nMEMLAYER_SESSION=DEV\nHOME=/x",  # a pasted environment dump
        "Template:\nTask:\nYou are Session WEB2.",  # a Task: line outside a Desktop message
        'Session name "Documentation update".',  # free text names nothing
    ],
)
def test_no_or_ambiguous_declaration_gives_none(prompt: str) -> None:
    assert common.declared_name(prompt) is None


def test_desktop_child_prompt_reads_only_the_task_part() -> None:
    # a Desktop child session's first message is a worktree note, the parent's "Background" and
    # then "Task:" with the prompt given to start_session; the background is written by the
    # parent and may name the parent
    prompt = (
        "<system-reminder>\nYou are operating in a git worktree.\n</system-reminder>\n\n"
        "Background (from the session that started this one):\n"
        "The orchestrator (You are Session LEAD) hands out the work.\n"
        "You are Session LEAD.\n\n"
        "Task:\nYou are Session PERF.\nOnly measure.\n\n"
        "Shared notes folder for this group of sessions (outside the repo; ...): "
        "/Users/x/Library/Application Support/Claude/side-session-notes/local_4f0d4b56"
    )
    assert common.declared_name(prompt) == "PERF"
    # the background alone names nobody once a Task part exists
    assert common.declared_name(prompt.replace("You are Session PERF.", "Measure.")) is None


# ---------------------------------------------------------------- claim_name
def test_claim_name_writes_once_and_never_overwrites_silently(env: Path) -> None:
    assert common.claim_name(SID, "QA") == ("written", "QA")
    assert (env / "names" / SID).read_text(encoding="utf-8").strip() == "QA"
    assert common.claim_name(SID, "QA") == ("same", "QA")
    assert common.claim_name(SID, "LEAD") == ("taken", "QA")
    assert common.session_name({"session_id": SID}) == "QA"
    assert common.claim_name(SID, "LEAD", overwrite=True) == ("written", "LEAD")
    assert common.session_name({"session_id": SID}) == "LEAD"


@pytest.mark.parametrize(
    ("sid", "name"),
    [("../x", "QA"), ("", "QA"), (SID, "enabled"), (SID, "s-1234"), (SID, "a/b"), (SID, "")],
)
def test_claim_name_rejects_bad_input(env: Path, sid: str, name: str) -> None:
    assert common.claim_name(sid, name)[0] == "invalid"
    assert not (env / "names").exists() or not any((env / "names").iterdir())


# ---------------------------------------------------------------- the hooks
def _dev_memory(env: Path) -> None:
    """DEV has memory and a board message; its name is mapped to its own session."""
    _write(common.data_file("reflections", "DEV"), "### Current state\nDEV is idle and waiting.\n")
    _write(
        common.data_file("reflections", "QA"), "### Current state\nQA works on the name mapping.\n"
    )
    _write(env / "names" / OTHER, "DEV\n")
    _write(
        env / "board.md", "## 2026-11-23T09:00Z · Session LEAD → DEV\nwork for DEV\nStatus: open\n"
    )


def test_inherited_env_name_defers_start_and_first_prompt_names_the_session(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # MEMLAYER_SESSION=DEV came from the parent; DEV is another session's name
    monkeypatch.setenv("MEMLAYER_SESSION", "DEV")
    _dev_memory(env)
    assert _no_ctx(context.session_start({"session_id": SID, "source": "startup"}))
    assert "board_position" not in common.read_state("DEV")  # DEV's board messages stay unread
    assert "start_contexts" not in common.read_state("DEV").get("counters", {})

    out = context.user_prompt(
        {"session_id": SID, "prompt": "You are Session QA: the name mapping."}
    )
    ctx = _ctx(out)
    assert "session QA · startup" in ctx and "QA works on the name mapping" in ctx
    assert "DEV is idle and waiting" not in ctx and "work for DEV" not in ctx
    assert "QA" in ctx and SID in ctx  # the session is told its mapping
    assert common.session_name({"session_id": SID}) == "QA"
    assert "board_position" not in common.read_state("DEV")

    # a later prompt cannot rename the session (prompt injection, pasted briefs)
    context.user_prompt({"session_id": SID, "prompt": "You are Session LEAD."})
    assert common.session_name({"session_id": SID}) == "QA"


def test_inherited_env_name_without_declaration_never_falls_back_to_the_other_session(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the name is suspect and no declaration was read: the session runs as s-<id8>, says so
    # loudly, and leaves DEV's memory and board alone
    monkeypatch.setenv("MEMLAYER_SESSION", "DEV")
    _dev_memory(env)
    assert _no_ctx(context.session_start({"session_id": SID, "source": "startup"}))
    out = context.user_prompt({"session_id": SID, "prompt": "Read the handover note and go on."})
    ctx = _ctx(out)
    assert "session s-0cf87273 · startup" in ctx
    assert "DEV is idle and waiting" not in ctx and "work for DEV" not in ctx
    assert "memory.py session" in ctx and "DEV" in ctx
    assert out is not None and "memory.py session" in out.get("systemMessage", "")
    assert common.session_name({"session_id": SID}) == "s-0cf87273"
    assert "board_position" not in common.read_state("DEV")
    assert "prompts" not in common.read_state("DEV").get("counters", {})
    # given once: the second prompt carries no start context
    out = context.user_prompt({"session_id": SID, "prompt": "Continue."})
    assert out is None or "· startup ·" not in _ctx(out)
    # the placeholder is replaced by the command without --overwrite
    assert common.claim_name(SID, "OPS") == ("written", "OPS")
    assert common.session_name({"session_id": SID}) == "OPS"


def test_background_session_without_any_mapping_is_deferred_too(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the parent was named by MEMLAYER_SESSION alone (no names/ file); in a claude --bg session
    # the environment comes from the parent, so its name is suspect
    monkeypatch.setenv("MEMLAYER_SESSION", "DEV")
    monkeypatch.setenv("CLAUDE_JOB_DIR", str(env / "job"))
    _dev_memory(env)
    (env / "names" / OTHER).unlink()
    assert _no_ctx(context.session_start({"session_id": SID, "source": "startup"}))
    assert "board_position" not in common.read_state("DEV")
    ctx = _ctx(context.user_prompt({"session_id": SID, "prompt": "You are Session QA."}))
    assert "session QA · startup" in ctx and "work for DEV" not in ctx


def test_trusted_env_name_is_bound_at_the_first_prompt(env: Path) -> None:
    # so that sessions it opens later see the name as taken
    context.session_start({"session_id": SID, "source": "startup"})
    context.user_prompt({"session_id": SID, "prompt": "Hello."})
    assert (env / "names" / SID).read_text(encoding="utf-8").strip() == "TEST"


def test_a_name_another_session_holds_is_written_with_a_warning(env: Path) -> None:
    # a pasted brief or a handover: not refused, but never silent
    _write(env / "names" / OTHER, "OPS\n")
    context.session_start({"session_id": SID, "source": "startup"})
    out = context.user_prompt({"session_id": SID, "prompt": "You are Session OPS."})
    assert common.session_name({"session_id": SID}) == "OPS"
    assert OTHER[:8] in _ctx(out) and out is not None and OTHER[:8] in out["systemMessage"]


def test_first_prompt_with_start_context_skips_recall_and_push(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # no room next to the start context; computing them would mark records as given (or fail
    # after the board was consumed), so they wait for the next prompt
    monkeypatch.setenv("MEMLAYER_SESSION", "DEV")
    _dev_memory(env)
    context.session_start({"session_id": SID, "source": "startup"})

    def boom(*_a: object, **_k: object) -> object:
        raise AssertionError("not on the first prompt")

    monkeypatch.setattr(context, "recall", boom)
    monkeypatch.setattr(context, "_safe_push", boom)
    ctx = _ctx(context.user_prompt({"session_id": SID, "prompt": "You are Session QA."}))
    assert "session QA · startup" in ctx


def test_start_context_with_the_note_stays_under_the_cap(env: Path) -> None:
    _write(common.data_file("reflections", "QA"), "### Current state\n" + "y" * 20_000)
    _write(
        common.data_file("observations", "QA"),
        "Date: 2026-11-21\n" + "".join(f"* 🟡 (10:{i % 60:02d}) {'g' * 300}\n" for i in range(200)),
    )
    _write(env / "progress" / "QA.md", "i" * 20_000)
    _write(env / "names" / OTHER, "QA\n")
    context.session_start({"session_id": SID, "source": "startup"})
    ctx = _ctx(context.user_prompt({"session_id": SID, "prompt": "You are Session QA."}))
    assert "[Memory · identity]" in ctx and len(ctx) <= context.CAP


def test_a_failed_marker_write_never_costs_the_start_context(env: Path) -> None:
    _write(common.data_file("reflections", "TEST"), "### Current state\nTEST at work.\n")
    _write(common.data_file("first_prompt"), "a file, not a folder")
    assert "TEST at work" in _ctx(context.session_start({"session_id": SID, "source": "startup"}))


def test_clear_opens_the_window_like_startup(env: Path) -> None:
    # /clear may give a new session_id
    context.session_start({"session_id": SID, "source": "clear"})
    context.user_prompt({"session_id": SID, "prompt": "You are Session QA."})
    assert common.session_name({"session_id": SID}) == "QA"


def test_bad_session_ids_and_symlinks_are_refused(env: Path, tmp_path: Path) -> None:
    assert common.claim_name("a" * 200, "QA")[0] == "invalid"  # too long
    secret = _write(tmp_path / "secret.txt", "TOPSECRET\n")
    (env / "names").mkdir(exist_ok=True)
    (env / "names" / SID).symlink_to(secret)
    assert common.mapped_name(SID) == ""
    assert "TOPSECRET" not in str(common.claim_name(SID, "QA"))


def test_name_case_is_one_name(env: Path) -> None:
    # APFS folds case, so QA and qa share one memory directory
    assert common.claim_name(SID, "QA") == ("written", "QA")
    assert common.claim_name(SID, "qa") == ("same", "QA")


def test_an_empty_mapping_file_is_a_placeholder(env: Path) -> None:
    _write(env / "names" / SID, "")
    assert common.claim_name(SID, "QA") == ("written", "QA")


def test_unmapped_own_env_name_starts_at_once_and_a_declaration_switches(
    env: Path,
) -> None:
    # MEMLAYER_SESSION=TEST is nobody else's: the start context is given at once
    _write(common.data_file("reflections", "TEST"), "### Current state\nTEST at work.\n")
    _write(common.data_file("reflections", "PERF"), "### Current state\nPERF measures.\n")
    assert "TEST at work" in _ctx(context.session_start({"session_id": SID, "source": "startup"}))
    ctx = _ctx(context.user_prompt({"session_id": SID, "prompt": "You are Session PERF."}))
    assert "session PERF · startup" in ctx and "PERF measures" in ctx
    assert common.session_name({"session_id": SID}) == "PERF"


def test_first_prompt_with_the_same_name_gives_no_second_start(env: Path) -> None:
    _write(common.data_file("reflections", "TEST"), "### Current state\nTEST at work.\n")
    context.session_start({"session_id": SID, "source": "startup"})
    out = context.user_prompt({"session_id": SID, "prompt": "You are Session TEST."})
    assert common.session_name({"session_id": SID}) == "TEST"
    assert out is None or "· startup ·" not in _ctx(out)


def test_existing_mapping_wins_over_the_first_prompt(env: Path) -> None:
    # the orchestrator (or the CLI) mapped the session before its first prompt
    _write(env / "names" / SID, "DOCS\n")
    _write(common.data_file("reflections", "DOCS"), "### Current state\nDOCS findings.\n")
    assert "DOCS findings" in _ctx(context.session_start({"session_id": SID, "source": "startup"}))
    out = context.user_prompt({"session_id": SID, "prompt": "You are Session OPS."})
    assert common.session_name({"session_id": SID}) == "DOCS"
    ctx = _ctx(out)
    assert "OPS" in ctx and "DOCS" in ctx and "memory.py session" in ctx  # told, not silent


def test_mapping_written_between_start_and_first_prompt_is_kept(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_SESSION", "DEV")
    _dev_memory(env)
    assert _no_ctx(context.session_start({"session_id": SID, "source": "startup"}))
    _write(env / "names" / SID, "DOCS\n")  # the orchestrator fixed it by hand meanwhile
    ctx = _ctx(context.user_prompt({"session_id": SID, "prompt": "You are Session OPS."}))
    assert common.session_name({"session_id": SID}) == "DOCS"
    assert "session DOCS · startup" in ctx


def test_resume_and_compact_never_read_a_declaration(env: Path) -> None:
    for source in ("resume", "compact"):
        sid = f"{SID[:-1]}{'1' if source == 'resume' else '2'}"
        context.session_start({"session_id": sid, "source": source})
        context.user_prompt({"session_id": sid, "prompt": "You are Session LEAD."})
        assert common.session_name({"session_id": sid}) == "TEST"


def test_session_without_a_start_hook_is_not_named_from_a_prompt(env: Path) -> None:
    # no SessionStart(startup) seen → not provably the first prompt → no mapping
    context.user_prompt({"session_id": SID, "prompt": "You are Session LEAD."})
    assert common.session_name({"session_id": SID}) == "TEST"


def test_subagent_start_does_not_open_the_first_prompt_window(env: Path) -> None:
    context.session_start({"session_id": SID, "source": "startup", "agent_id": "a1"})
    context.user_prompt({"session_id": SID, "prompt": "You are Session LEAD."})
    assert common.session_name({"session_id": SID}) == "TEST"


# ---------------------------------------------------------------- CLI
def test_cli_session_writes_refuses_and_overwrites_explicitly(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", SID)
    assert memory.main(["session", "QA"]) == 0
    assert (env / "names" / SID).read_text(encoding="utf-8").strip() == "QA"
    assert memory.main(["session", "LEAD"]) == 1
    assert "QA" in capsys.readouterr().out
    assert (env / "names" / SID).read_text(encoding="utf-8").strip() == "QA"
    assert memory.main(["session", "LEAD", "--overwrite"]) == 0
    assert (env / "names" / SID).read_text(encoding="utf-8").strip() == "LEAD"
    assert memory.main(["session", "OPS", "--session", OTHER]) == 0
    capsys.readouterr()
    assert memory.main(["session", "--list"]) == 0
    out = capsys.readouterr().out
    assert f"{SID}  LEAD" in out and f"{OTHER}  OPS" in out
    assert memory.main(["session"]) == 0
    assert "LEAD" in capsys.readouterr().out


def test_cli_session_without_a_session_id_fails(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
    assert memory.main(["session", "QA"]) == 2
    assert "--session" in capsys.readouterr().out
    assert memory.main(["session", "enabled", "--session", SID]) == 2
    assert memory.main(["session", "QA", "--list"]) == 2  # a name and a listing at once
    assert memory.main(["session", "QA", "--session", "a" * 200]) == 2
    assert not (env / "names" / SID).exists()


def test_claim_is_atomic_against_a_parallel_writer(env: Path) -> None:
    # the hook and the CLI may race; exactly one first write wins, the other sees "taken"
    import concurrent.futures as cf

    names = [f"N{i}" for i in range(16)]
    with cf.ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda n: common.claim_name(SID, n), names))
    assert sum(1 for r in res if r[0] == "written") == 1
    final = (env / "names" / SID).read_text(encoding="utf-8").strip()
    assert all(r[1] == final for r in res if r[0] in ("written", "taken"))
    assert not [p for p in (env / "names").iterdir() if p.name != SID]
    assert os.stat(env / "names" / SID).st_size > 0
