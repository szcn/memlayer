"""PostToolUse shortener: the replacement must keep the tool's output shape exactly."""

from __future__ import annotations

from pathlib import Path

from memlayer import compression

LONG = "\n".join(
    [f"line {i} plain output" for i in range(400)]
    + ["ERROR: connection refused", "Traceback (most recent call last):"]
    + [f"line {i} plain output" for i in range(400, 800)]
)


def _bash(stdout: str, stderr: str = "") -> dict:
    return {
        "stdout": stdout,
        "stderr": stderr,
        "interrupted": False,
        "isImage": False,
        "noOutputExpected": False,
    }


def test_short_output_is_left_alone(env: Path) -> None:
    assert compression.shorten("Bash", _bash("short"), "TEST", "toolu_1") is None


def test_bash_long_stdout_head_tail_errors_and_file(env: Path) -> None:
    out = compression.shorten("Bash", _bash(LONG), "TEST", "toolu_2")
    assert out is not None
    hso = out["hookSpecificOutput"]
    assert hso["hookEventName"] == "PostToolUse"
    r = hso["updatedToolOutput"]
    assert set(r) == set(_bash("")), "shape must match the Bash tool output"
    s = r["stdout"]
    assert len(s) <= 6000
    assert "line 0 plain output" in s and "line 799 plain output" in s
    assert "ERROR: connection refused" in s and "Traceback" in s
    assert "[output shortened:" in s
    full = Path(s.split("full output: ")[1].split("]")[0])
    assert full.is_file() and full.read_text(encoding="utf-8").count("\n") >= 800
    assert full.is_relative_to(env / "data" / "sessions" / "TEST" / "outputs")


def test_bash_stderr_counts_and_is_shortened_too(env: Path) -> None:
    out = compression.shorten("Bash", _bash("ok", LONG), "TEST", "toolu_3")
    assert out is not None
    r = out["hookSpecificOutput"]["updatedToolOutput"]
    assert r["stdout"] == "ok" and len(r["stderr"]) <= 6000


def test_read_and_images_are_never_shortened(env: Path) -> None:
    assert (
        compression.shorten("Read", {"type": "text", "file": {"content": LONG}}, "TEST", "t")
        is None
    )
    img = _bash(LONG)
    img["isImage"] = True
    assert compression.shorten("Bash", img, "TEST", "t") is None


def test_already_persisted_output_is_left_alone(env: Path) -> None:
    s = "<persisted-output>\nOutput too large (37.9KB). Full output saved to: /x\n" + LONG
    assert compression.shorten("Bash", _bash(s), "TEST", "t") is None


def test_grep_content_and_filenames(env: Path) -> None:
    resp = {"mode": "content", "numFiles": 0, "filenames": [], "content": LONG, "numLines": 802}
    out = compression.shorten("Grep", resp, "TEST", "t")
    assert out is not None
    r = out["hookSpecificOutput"]["updatedToolOutput"]
    assert set(r) == set(resp) and len(r["content"]) <= 6000 and r["numLines"] == 802
    files = {
        "mode": "files_with_matches",
        "numFiles": 900,
        "filenames": [f"/repo/file_{i:04d}.py" for i in range(900)],
    }
    out = compression.shorten("Grep", files, "TEST", "t")
    assert out is not None
    r = out["hookSpecificOutput"]["updatedToolOutput"]
    assert isinstance(r["filenames"], list) and len(r["filenames"]) < 900
    assert any("files left out" in f for f in r["filenames"])


def test_mcp_text_blocks(env: Path) -> None:
    resp = [{"type": "text", "text": LONG}, {"type": "image", "data": "AAAA"}]
    out = compression.shorten("mcp__srv__tool", resp, "TEST", "t")
    assert out is not None
    r = out["hookSpecificOutput"]["updatedMCPToolOutput"]
    assert isinstance(r, list) and r[1] == {"type": "image", "data": "AAAA"}
    assert len(r[0]["text"]) <= 6000
    assert compression.shorten("mcp__srv__tool", LONG, "TEST", "t") is not None


def test_unknown_shape_is_left_alone(env: Path) -> None:
    assert compression.shorten("Bash", {"weird": LONG}, "TEST", "t") is None
    assert compression.shorten("Glob", {"filenames": ["a"]}, "TEST", "t") is None


def test_full_output_file_is_masked(env: Path) -> None:
    out = compression.shorten("Bash", _bash(LONG + "\npassword=hunter2"), "TEST", "toolu_9")
    assert out is not None
    s = out["hookSpecificOutput"]["updatedToolOutput"]["stdout"]
    full = Path(s.split("full output: ")[1].split("]")[0])
    assert "hunter2" not in full.read_text(encoding="utf-8")
