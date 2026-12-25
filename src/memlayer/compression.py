"""Shrinking at the source: long tool output never enters the model's context in full.

PostToolUse hook. Bash / Grep / MCP output longer than 6,000 characters is replaced — for the model
only; the command already ran and its exit code and telemetry are untouched — by its first and last
lines plus the error/warning lines from the middle, and a note with the path of the full output
(the session's ``outputs`` folder, ``common.DATA_FILES``). Read is never shortened. The
replacement keeps the tool's own output shape (Claude Code ignores a value of the wrong shape).
Anything unexpected → no output, the original stays.
"""

from __future__ import annotations

import re
from pathlib import Path

from . import common

LIMIT = 6000
# the Turkish words find the error lines of tools that print Turkish
_ERR = re.compile(
    r"(?i)(error|exception|traceback|fail|fatal|warn|denied|refused|assert|panic|hata|uyar[iı]|"
    r"başarısız|reddedildi|bulunamad[iı]|not found|exit code|killed)"
)
_PERSISTED = ("<persisted-output>", "Output too large")


def _save(name: str, tool_use_id: str, text: str) -> Path:
    d = common.session_file("outputs", name)
    d.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", tool_use_id or "tool")[:60]
    p = d / f"{common.now_utc().strftime('%Y%m%dT%H%M%S')}-{safe}.txt"
    p.write_text(common.mask(text), encoding="utf-8")
    return p


def shorten_text(text: str, limit: int, full_path: Path) -> str:
    """First lines + error lines from the middle + last lines + a note; at most ``limit``."""
    lines = text.splitlines()
    errors_total = sum(1 for ln in lines if _ERR.search(ln))
    note = (
        f"\n[output shortened: {len(lines)} lines, {len(text)} characters; error/warning lines: "
        f"{errors_total}; full output: {full_path}]"
    )
    room = max(limit - len(note) - 80, 200)
    head_room, tail_room = int(room * 0.35), int(room * 0.35)
    if len(lines) <= 2:  # one huge line: cut by characters
        body = text[:head_room] + "\n[…]\n" + text[-tail_room:]
        return common.clip(body + note, limit)
    head: list[str] = []
    used = 0
    i = 0
    while i < len(lines) and used + len(lines[i]) + 1 <= head_room:
        head.append(lines[i])
        used += len(lines[i]) + 1
        i += 1
    tail: list[str] = []
    used = 0
    j = len(lines) - 1
    while j >= i and used + len(lines[j]) + 1 <= tail_room:
        tail.insert(0, lines[j])
        used += len(lines[j]) + 1
        j -= 1
    middle_room = room - sum(len(x) + 1 for x in head) - sum(len(x) + 1 for x in tail)
    picked: list[str] = []
    used = 0
    for k in range(i, j + 1):
        ln = lines[k]
        if _ERR.search(ln):
            ln = ln[:300]
            if used + len(ln) + 12 > middle_room:
                break
            picked.append(f"{k + 1}: {ln}")
            used += len(ln) + 12
    skipped = (j + 1) - i
    parts = ["\n".join(head)]
    if skipped > 0:
        parts.append(f"[… {skipped} lines skipped]")
        if picked:
            parts.append("[error/warning lines from the middle]\n" + "\n".join(picked))
    if tail:
        parts.append("\n".join(tail))
    return common.clip("\n".join(parts) + note, limit)


def _skip(text: str) -> bool:
    return any(m in text[:300] for m in _PERSISTED)


def _bash(resp: dict, name: str, tid: str) -> dict | None:
    out, err = resp.get("stdout"), resp.get("stderr", "")
    if not isinstance(out, str) or not isinstance(err, str) or resp.get("isImage"):
        return None
    if len(out) + len(err) <= LIMIT or _skip(out):
        return None
    full = _save(name, tid, out + ("\n--- stderr ---\n" + err if err else ""))
    new = dict(resp)
    if len(err) <= 1500:
        new["stdout"] = shorten_text(out, LIMIT - len(err), full)
    elif len(out) <= 1500:
        new["stderr"] = shorten_text(err, LIMIT - len(out), full)
    else:
        new["stdout"] = shorten_text(out, LIMIT // 2, full)
        new["stderr"] = shorten_text(err, LIMIT // 2, full)
    return new


def _grep(resp: dict, name: str, tid: str) -> dict | None:
    content = resp.get("content")
    if isinstance(content, str) and content:
        if len(content) <= LIMIT or _skip(content):
            return None
        new = dict(resp)
        new["content"] = shorten_text(content, LIMIT, _save(name, tid, content))
        return new
    files = resp.get("filenames")
    if isinstance(files, list) and files and all(isinstance(f, str) for f in files):
        joined = "\n".join(files)
        if len(joined) <= LIMIT:
            return None
        full = _save(name, tid, joined)
        keep_head: list[str] = []
        used = 0
        for f in files:
            if used + len(f) > LIMIT * 0.6:
                break
            keep_head.append(f)
            used += len(f) + 1
        tail = files[-5:] if len(files) > len(keep_head) + 5 else []
        cut = len(files) - len(keep_head) - len(tail)
        new = dict(resp)
        new["filenames"] = keep_head + [f"[… {cut} files left out; full list: {full}]"] + tail
        return new
    return None


def _mcp(resp: object, name: str, tid: str) -> object | None:
    if isinstance(resp, str):
        if len(resp) <= LIMIT or _skip(resp):
            return None
        return shorten_text(resp, LIMIT, _save(name, tid, resp))
    blocks = resp.get("content") if isinstance(resp, dict) else resp
    if not isinstance(blocks, list):
        return None
    texts = [
        b
        for b in blocks
        if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
    ]
    total = sum(len(b["text"]) for b in texts)
    if total <= LIMIT:
        return None
    full = _save(name, tid, "\n\n".join(b["text"] for b in texts))
    # water-filling: short blocks stay whole, the long ones share what is left of LIMIT
    caps: dict[int, int] = {}
    left, todo = LIMIT, sorted(range(len(texts)), key=lambda k: len(texts[k]["text"]))
    for pos, k in enumerate(todo):
        caps[k] = min(len(texts[k]["text"]), left // (len(todo) - pos))
        left -= caps[k]
    new_blocks = []
    for b in blocks:
        k = next((j for j, t in enumerate(texts) if t is b), None)
        if k is not None and len(b["text"]) > caps[k]:
            nb = dict(b)
            cap = caps[k]
            nb["text"] = (
                shorten_text(b["text"], cap, full)
                if cap >= 400
                else common.clip(f"[shortened; full output: {full}]", cap)
            )
            new_blocks.append(nb)
        else:
            new_blocks.append(b)
    if isinstance(resp, dict):
        out = dict(resp)
        out["content"] = new_blocks
        return out
    return new_blocks


def shorten(tool_name: str, response: object, name: str, tool_use_id: str) -> dict | None:
    """Hook output that replaces a long tool output, or None to leave it alone."""
    if tool_name.startswith("mcp__"):
        new = _mcp(response, name, tool_use_id)
        key = "updatedMCPToolOutput"
    elif tool_name == "Bash" and isinstance(response, dict):
        new = _bash(response, name, tool_use_id)
        key = "updatedToolOutput"
    elif tool_name == "Grep" and isinstance(response, dict):
        new = _grep(response, name, tool_use_id)
        key = "updatedToolOutput"
    else:
        return None
    if new is None:
        return None
    return {"hookSpecificOutput": {"hookEventName": "PostToolUse", key: new}}


def on_post_tool_use(inp: dict) -> dict | None:
    name = common.session_name(inp)
    out = shorten(
        str(inp.get("tool_name") or ""),
        inp.get("tool_response"),
        name,
        str(inp.get("tool_use_id") or ""),
    )
    if out is not None:
        common.bump(name, compressions=1)
    return out
