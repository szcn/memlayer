#!/usr/bin/env python3
"""Memory layer core: transcript slices, the search index and search.

Markdown is the source of truth: each session's observation and reflection file under the data
root (``common.DATA_FILES``), the team file, the decision folder and the extra document folders
(``common.extra_sources``, kind ``document``). SQLite is a one-way derived index: a changed file is
indexed again, a missing index is built anew. There are two, both in the data root:

- ``memory.db``: our own records. Hooks and automatic recall read this one only.
- ``documents.db``: the documents; one record per section, one place per document in each list.

Search = FTS5 words (BM25, title ×3) + FTS5 trigram (partial words, suffixes) + meaning (vectors
of a local Ollama model), merged with reciprocal rank fusion; in the Advanced profile a
cross-encoder orders the first results (``retrieval.rerank``). Without Ollama the word searches
work alone. The meaning model of both indexes is ``bge-m3`` unless ``MEMLAYER_EMBED_MODEL`` /
``MEMLAYER_DOC_EMBED_MODEL`` name another; without a setting, an index that already holds vectors
keeps the model they were made with (``embed_model``) and ``reembed`` (``reembed.py``) moves it.

CLI (also used by the ``memory-search`` skill)::

    python3 tools/memlayer/memory.py search "<query>" [--n 5] [--json] [--docs | --own]
    python3 tools/memlayer/memory.py index [--seconds S]
    python3 tools/memlayer/memory.py slice <session> [--transcript P]
    python3 tools/memlayer/memory.py session [name] [--overwrite] [--list]
    python3 tools/memlayer/memory.py on | off | status
    python3 tools/memlayer/memory.py install <project> | uninstall <project>

The other commands (``doctor``, ``reembed``, ``settings``, ``board`` …) live in their own modules:
``_OTHER_COMMANDS``.
"""

from __future__ import annotations

import argparse
import array
import contextlib
import json
import math
import os
import re
import sqlite3
import stat
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

if not __package__:  # run by path: this folder is the package, whatever it is called
    import importlib.util as _ilu

    _here = Path(__file__).resolve().parent
    # the script's folder leaves sys.path: profile.py, compression.py … never shadow the stdlib
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _here]
    _spec = _ilu.spec_from_file_location(
        "memlayer", _here / "__init__.py", submodule_search_locations=[str(_here)]
    )
    _pkg = _ilu.module_from_spec(_spec)
    sys.modules["memlayer"] = _pkg
    _spec.loader.exec_module(_pkg)
    __package__ = "memlayer"

from . import common, profile, retrieval  # noqa: E402

# The words of a transcript slice (the text the observer model reads). A slice is made from the
# transcript every time and is never stored.
SPEAKER_USER, SPEAKER_ASSISTANT, SPEAKER_TOOL, SPEAKER_MESSAGE = (
    "USER",
    "ASSISTANT",
    "TOOL",
    "MESSAGE",
)
TOOL_CALL_MARK = "tool"  # "[tool Bash] <what it was asked>"
TOOL_RESULT_MARK = "tool result"  # "[tool result]" / "[tool result (ERROR)]", lines quoted "│ "

TOOL_RESULT_LIMIT = 4000  # one tool result enters the slice with at most this many characters
MESSAGE_LIMIT = 6000  # one message
OLLAMA_URL = "http://127.0.0.1:11434/api/embed"
# the two indexes, each with its own meaning model (``embed_model``)
MAIN, DOCS = "memory", "documents"
# The meaning model of a new index, both stores. An index that already holds another model's
# vectors keeps that model until the person changes it (``reembed``): see ``embed_model``.
EMBED_MODEL = "bge-m3"  # memory.db (our own records), MEMLAYER_EMBED_MODEL
DOC_EMBED_MODEL = "bge-m3"  # documents.db (documents), MEMLAYER_DOC_EMBED_MODEL
# what each list is built from before a document is collapsed to its best record, and its length
LIST_DEPTH = 300
LIST_LEN = 30
QUERY = "search_query: "  # nomic's task prefixes; other models get the text alone
DOCUMENT = "search_document: "
RRF_K = 60
MEANING_MIN = 0.5  # cosine below this never enters the meaning list
RECORD_LIMIT = 4000
INDEX_VERSION = 4  # of the table layout; an index with another number is rebuilt
# extra document folders: what one folder may bring in
MAX_DOC_BYTES = 2_000_000  # a bigger Markdown file is skipped
MAX_DOC_FILES = 5_000  # files per folder
DOC_BATCH = 200  # new or changed documents indexed per hook call (the CLI ``index`` does all)
DOC_BATCH_BYTES = 4_000_000  # and their bytes per hook call (≈2 s; one document always goes)
_BINARY_PROBE = 8192  # a NUL byte in the first bytes: not text, stays out
_DOC_SUFFIXES = (".md", ".markdown")
# names that most likely hold secrets never enter the index (hidden files and folders neither)
_SECRET_NAME = re.compile(r"(?i)(secret|credential|private[_-]?key|id_rsa|\.env\b|\.pem\b|\.key\b)")
# a password word in the name keeps the file out ("admin-passwords-2024") unless the name also
# names a topic about passwords ("logout-and-password-change"): such a document is a rule like any
# other and its text is masked. English and Turkish words, matched on the folded name
_PASSWORD_WORD = re.compile(r"passw|parola|sifre")
_PASSWORD_TOPIC = re.compile(
    r"change|reset|forgot|recover|policy|rule|expir|strength|complexity|logout|"
    r"degis|yenile|sifirla|unut|kural|politika|kurtar|guclu|gecerlilik|kosul"
)
_SKIP_DIRS = {"node_modules", "__pycache__", "venv"}


# ---------------------------------------------------------------- transcript slice
def _content_text(content: object) -> tuple[str, bool]:
    """Text of a message body; second value: it only carried tool results."""
    if isinstance(content, str):
        return content, False
    parts: list[str] = []
    only_results = bool(content)
    for x in content if isinstance(content, list) else []:
        if not isinstance(x, dict):
            continue
        t = x.get("type")
        if t != "tool_result":
            only_results = False
        if t == "text":
            parts.append(str(x.get("text", "")))
        elif t == "tool_use":
            inp = x.get("input") or {}
            summary = (
                inp.get("command")
                or inp.get("file_path")
                or inp.get("description")
                or inp.get("pattern")
                or inp.get("prompt")
                or json.dumps(inp, ensure_ascii=False)[:300]
            )
            parts.append(f"[{TOOL_CALL_MARK} {x.get('name')}] {str(summary)[:600]}")
        elif t == "tool_result":
            r = x.get("content")
            if isinstance(r, list):
                r = "\n".join(
                    str(y.get("text", ""))
                    for y in r
                    if isinstance(y, dict) and y.get("type") == "text"
                )
            r = str(r or "")
            err = " (ERROR)" if x.get("is_error") else ""
            if len(r) > TOOL_RESULT_LIMIT:
                r = r[:TOOL_RESULT_LIMIT] + f"\n[… output shortened, {len(r)} characters]"
            quoted = "\n".join("│ " + ln for ln in r.splitlines())
            parts.append(f"[{TOOL_RESULT_MARK}{err}]\n{quoted}")
    return "\n".join(p for p in parts if p), only_results


def _render(rec: dict) -> str | None:
    if rec.get("isSidechain") or rec.get("isMeta") or rec.get("isCompactSummary"):
        return None
    typ = rec.get("type")
    ts = str(rec.get("timestamp") or "")
    when = f"{ts[:10]} {ts[11:16]}".strip()
    if typ == "attachment":
        a = rec.get("attachment") or {}
        if a.get("type") != "queued_command":
            return None
        text, _ = _content_text(a.get("prompt"))
        who = SPEAKER_MESSAGE if text.lstrip().startswith("<") else SPEAKER_USER
    elif typ in ("user", "assistant"):
        m = rec.get("message") or {}
        text, only_results = _content_text(m.get("content"))
        if typ == "assistant":
            who = SPEAKER_ASSISTANT
        elif only_results:
            who = SPEAKER_TOOL
        else:
            who = SPEAKER_USER
    else:
        return None
    if not text.strip():
        return None
    if len(text) > MESSAGE_LIMIT:
        text = text[:MESSAGE_LIMIT] + " […]"
    return f"({when}) {who}: {text}"


def _read_complete(path: Path, start: int) -> tuple[bytes, int]:
    """Bytes from ``start`` up to the last complete line; returns (data, end offset)."""
    with path.open("rb") as fh:
        fh.seek(start)
        raw = fh.read()
    cut = raw.rfind(b"\n")
    if cut < 0:
        return b"", start
    return raw[: cut + 1], start + cut + 1


def _lines(data: bytes) -> list[str]:
    out = []
    for ln in data.decode("utf-8", "replace").splitlines():
        try:
            rec = json.loads(ln)
        except ValueError:
            continue
        if isinstance(rec, dict):
            r = _render(rec)
            if r:
                out.append(r)
    return out


_TAGS = common.TASK_TAGS


def neutralize_tags(text: str) -> str:
    """Task tags are written by the observer only; in conversation text they are defused."""
    for t in _TAGS:
        text = text.replace(f"</{t}", f"‹/{t}").replace(f"<{t}", f"‹{t}")
    return text


# one session name may have two live conversations (a handover while the first one still runs);
# each keeps its own cursor, the current one in the top-level fields, the others in ``cursors``
_CURSOR_KEYS = ("cursor", "measure_cursor", "measure_chars")
MAX_CURSORS = 8


def _select(d: dict, transcript: str) -> None:
    cur = d.get("transcript")
    if cur == transcript:
        return
    saved = d.setdefault("cursors", {})
    if cur:
        saved[cur] = {k: int(d.get(k, 0) or 0) for k in _CURSOR_KEYS}
    back = saved.pop(transcript, {})
    d.update({k: int(back.get(k, 0) or 0) for k in _CURSOR_KEYS}, transcript=transcript)
    while len(saved) > MAX_CURSORS:
        saved.pop(next(iter(saved)))


def _start_offset(st: dict, transcript: str, size: int) -> int:
    if st.get("transcript") == transcript:
        start = int(st.get("cursor", 0) or 0)
    else:
        start = int((st.get("cursors") or {}).get(transcript, {}).get("cursor", 0) or 0)
    return 0 if start > size else start


def transcript_of(name: str) -> str | None:
    st = common.read_state(name)
    return st.get("transcript") or st.get("last_transcript")


def _limited(data: bytes, start: int, max_chars: int) -> tuple[list[str], int, bool]:
    """Rendered records from the oldest on, up to ``max_chars`` (at least one record).

    Returns (records, end offset of the last record taken, whether more complete lines remain).
    """
    out: list[str] = []
    used = 0
    pos = 0
    while pos < len(data):
        nl = data.find(b"\n", pos)
        if nl < 0:
            break
        rendered = _lines(data[pos : nl + 1])
        size = sum(len(r) + 1 for r in rendered)
        if out and used + size > max_chars:
            return out, start + pos, True
        out.extend(rendered)
        used += size
        pos = nl + 1
    return out, start + pos, False


def transcript_slice(
    name: str, transcript: str | None, advance: bool = False, max_chars: int | None = None
) -> dict:
    """The conversation since the last observation, compressed and masked.

    With ``max_chars`` only the oldest part that fits is returned (``more`` tells whether more
    follows); the cursor is then meant to move to ``end`` so the rest comes next — nothing dropped.
    """
    tp = transcript or transcript_of(name)
    if not tp or not Path(tp).is_file():
        return {"error": "no transcript file", "text": "", "chars": 0, "tokens": 0}
    p = Path(tp)
    st = common.read_state(name)
    start = _start_offset(st, tp, p.stat().st_size)
    data, end = _read_complete(p, start)
    more = False
    if max_chars is None:
        records = _lines(data)
    else:
        records, end, more = _limited(data, start, max_chars)
    text = neutralize_tags(common.mask("\n".join(records)))
    if advance:
        advance_to(name, tp, end)
    return {
        "session": name,
        "transcript": tp,
        "start": start,
        "end": end,
        "more": more,
        "chars": len(text),
        "tokens": len(text) // 4,
        "text": text,
    }


def advance_to(name: str, transcript: str, offset: int) -> None:
    def f(d: dict) -> None:
        _select(d, transcript)
        d.update(cursor=offset, measure_cursor=offset, measure_chars=0)

    common.update_state(name, f)


# the fixed word of a change line, not a longer name that ends with it ("CONTRACT-CHANGE [...]")
_CHANGE_WORD = re.compile(r"(?<![\w-])CHANGE[ \t]*\[")
_FROM_PERSON = re.compile(rf"^\([^)]*\) (?:{SPEAKER_USER}|{SPEAKER_MESSAGE}): ")


def _announces_change(line: str) -> bool:
    """A user's (or another session's) message naming a rule change: observed at once;
    the word in a tool result, the assistant's own text or a background task notification (a
    board watcher's event) is not an announcement."""
    m = _FROM_PERSON.match(line)
    if not m or line[m.end() :].lstrip().startswith("<task-notification"):
        return False
    return bool(_CHANGE_WORD.search(line))


def measure_new(name: str, transcript: str) -> int:
    """Characters of new conversation since the last observation (incremental, cheap per turn);
    a "CHANGE [...]" message among them sets ``change_pending``."""
    p = Path(transcript)
    if not p.is_file():
        return 0
    size = p.stat().st_size
    out = {"n": 0}

    def f(d: dict) -> None:
        _select(d, transcript)
        start = _start_offset(d, transcript, size)
        m_start = int(d.get("measure_cursor", start) or 0)
        if m_start < start or m_start > size:
            m_start, d["measure_chars"] = start, 0
        data, end = _read_complete(p, m_start)
        lines = _lines(data)
        n = int(d.get("measure_chars", 0) or 0) + sum(len(x) + 1 for x in lines)
        d.update(measure_cursor=end, measure_chars=n)
        if any(_announces_change(x) for x in lines):
            d["change_pending"] = end  # the offset: the worker clears only its own flag
        out["n"] = n

    common.update_state(name, f)
    return out["n"]


# ---------------------------------------------------------------- Markdown records
@dataclass
class Record:
    title: str
    text: str
    date: str
    time: str


# a time alone, "(HH:MM)": the date is the ``Date:`` line's
_TIME = re.compile(r"\((\d{2}:\d{2})\)")
# observation / timeline line with a full UTC stamp at its head: "* 🟡 (YYYY-MM-DD HH:MMZ) …",
# "- (YYYY-MM-DD HH:MMZ) …"; only at the head, a stamp inside a decision's text is not its date
STAMP_HEAD = re.compile(r"^([*-] (?:[^\w\s(]+ )?)\((\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2})Z?\)")
_SKIP = re.compile(r"^\s*(<!--.*-->\s*$|</?current-task>|</?next-step>)")
_DATE_IN_NAME = re.compile(r"(\d{4}-\d{2}-\d{2})")
_TABLE_SEP = re.compile(r"^\|[\s:|\-]+\|?\s*$")
# the header paragraph of a decision file (labels in English or Turkish) is metadata, not a decision
_META = re.compile(
    r"^(Karar veren|Kaydeden|Yerine geçtiği|İlgili|Decided by|Recorded by|Supersedes|Related)\s*:"
)
_REPLACES = ("Yerine geçtiği:", "Supersedes:")
_REF = re.compile(r"(\d{4}-\d{2}-\d{2}-[A-Za-z0-9çğıöşüÇĞİÖŞÜ_\-]+\.md)")


def replaced_files(path: Path) -> list[str]:
    """Decision files named on this file's ``Supersedes:`` line (in Turkish ``Yerine geçtiği:``);
    the new decision often replaces only a part of them."""
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:4000]
    except OSError:
        return []
    for ln in head.splitlines():
        if ln.startswith(_REPLACES):
            return sorted({m for m in _REF.findall(ln) if m != path.name})
    return []


def parse_markdown(path: Path) -> list[Record]:
    """Split Markdown into records: each top-level ``* ``/``- `` item (with its sub-items) or each
    paragraph under a heading. ``Date:`` lines set the date; a full stamp at the head of an item
    (``* 🟡 (YYYY-MM-DD HH:MMZ)``) overrides it for that item; ``(HH:MM)`` gives the time only.
    Each row of a table is a record. Task tags and comments are skipped."""
    m = _DATE_IN_NAME.search(path.name)
    date = m.group(1) if m else ""
    title = ""
    out: list[Record] = []
    cur: list[str] = []

    def flush() -> None:
        if cur and not _META.match(cur[0]):
            text = "\n".join(cur).strip()
            if text:
                full = STAMP_HEAD.match(cur[0])
                if full:  # the line's own date wins (a slice past midnight under one Date:)
                    rec_date, rec_time = full.group(2), full.group(3)
                else:
                    tm = _TIME.search(cur[0])
                    rec_date, rec_time = date, tm.group(1) if tm else ""
                out.append(Record(title, text[:RECORD_LIMIT], rec_date, rec_time))
        cur.clear()

    table_head = ""

    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for ln in lines:
        if _SKIP.match(ln):
            continue
        if not ln.startswith("|"):
            table_head = ""  # any other line ends the table
        if ln.startswith("Date:"):
            flush()
            date = ln.split(":", 1)[1].strip()
            title = date
        elif ln.startswith("#"):
            flush()
            title = ln.lstrip("# ").strip()
        elif ln.startswith("|"):
            # a table: every row is its own record under the heading, the header row as context
            flush()
            if _TABLE_SEP.match(ln):
                continue
            if not table_head:
                table_head = ln.strip()
                continue
            cur.append(ln.strip())
            flush()
            continue
        elif re.match(r"^[*-] ", ln):
            flush()
            cur.append(ln)
        elif not ln.strip():
            if cur and not re.match(r"^[*-] ", cur[0]):
                flush()  # a blank line ends a paragraph, not a list item
        else:
            cur.append(ln)
    flush()
    return out


_HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
FRONT_MATTER_LINES = 200  # a closing "---" further down is not front matter


_YAML_KEY = re.compile(r"^[A-Za-z_][\w-]*[ \t]*:")


def _front_end(lines: list[str]) -> int | None:
    """Index of the line closing a YAML front matter block, else None. A block needs at least
    one ``key:`` line: a file opening with a horizontal rule (``---``) is text."""
    if not lines or lines[0].strip() != "---":
        return None
    for k in range(1, min(len(lines), FRONT_MATTER_LINES)):
        if lines[k].strip() in ("---", "..."):
            return k if any(_YAML_KEY.match(ln) for ln in lines[1:k]) else None
    return None


def _front_matter(lines: list[str]) -> tuple[str, list[str]]:
    """(its ``title:``, the lines after it) of a YAML front matter block, else ("", lines).

    The block is metadata (ids, source references, authors): in a record it would add words and
    meaning no question asks for."""
    k = _front_end(lines)
    if k is None:
        return "", lines
    title = ""
    for ln in lines[1:k]:
        if ln.startswith("title:"):
            title = ln.split(":", 1)[1].strip().strip("'\"").strip()
    return title, lines[k + 1 :]


def _fence_toggles(ln: str) -> bool:
    """A fence line opens or closes a code block; ```` ```make test``` ```` on one line does
    neither (taken as an opening it would hide the headings after it)."""
    m = _FENCE.match(ln)
    if not m:
        return False
    return m.group(1) not in ln.strip()[3:]


def _split_body(body: str, limit: int) -> list[str]:
    """``body`` in pieces of at most ``limit`` characters, at paragraph ends where it can."""
    out: list[str] = []
    cur = ""
    for para in re.split(r"\n\s*\n", body):
        para = para.strip()
        while len(para) > limit:  # one paragraph alone is too long: cut it
            if cur:
                out.append(cur)
                cur = ""
            out.append(para[:limit])
            para = para[limit:].lstrip()
        if not para:
            continue
        if cur and len(cur) + 2 + len(para) > limit:
            out.append(cur)
            cur = ""
        cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        out.append(cur)
    return out


def parse_document(path: Path) -> list[Record]:
    """A document (kind ``document``, not ours): one record per section.

    YAML front matter stays out; its ``title:``, else the first heading, names the document and
    heads every record ("Title · Section"); a section's paragraphs, lists and table rows are one
    record (table separator lines dropped), split at RECORD_LIMIT. A ``#`` inside a code fence is
    not a heading. The date comes from the file name, as for our own files."""
    m = _DATE_IN_NAME.search(path.name)
    date = m.group(1) if m else ""
    try:
        # utf-8-sig: a byte order mark must not hide the front matter
        lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except OSError:
        return []
    card, lines = _front_matter(lines)
    out: list[Record] = []
    head = card
    buf: list[str] = []

    def flush() -> None:
        # masked whole, before it is cut: a value at a cut must not lose its label
        body = common.mask_document("\n".join(buf).strip())
        buf.clear()
        for piece in _split_body(body, RECORD_LIMIT) if body else []:
            out.append(Record(head, piece, date, ""))

    fence = False
    for ln in lines:
        if _FENCE.match(ln):
            if _fence_toggles(ln):
                fence = not fence
            buf.append(ln)
            continue
        h = None if fence else _HEADING.match(ln)
        if h:
            flush()
            name = h.group(1).strip()
            if not card:
                card = name
            head = card if not name or name == card else f"{card} · {name}"
            continue
        if not fence and (_SKIP.match(ln) or _TABLE_SEP.match(ln)):
            continue
        buf.append(ln)
    flush()
    return out


def _binary(f: Path) -> bool:
    try:
        with f.open("rb") as fh:
            return b"\0" in fh.read(_BINARY_PROBE)
    except OSError:
        return True


def doc_files(
    root: Path, skip: tuple[Path, ...] = (), stats: dict[str, int] | None = None
) -> list[Path]:
    """Markdown files under an extra source folder, safely.

    Symbolic links are never followed (neither to a file nor to a folder), a file must resolve
    inside the folder, hidden and secret-named files and folders stay out, so do files over
    MAX_DOC_BYTES, binary files and folders in ``skip`` (the memory data itself). At most
    MAX_DOC_FILES. ``stats`` counts what stayed out, by reason (``index`` and ``status`` say it:
    a "not found" must not hide a skipped file)."""
    st_: dict[str, int] = stats if stats is not None else {}

    def skipped(why: str) -> None:
        st_[why] = st_.get(why, 0) + 1

    try:
        base = root.resolve(strict=True)
    except OSError:
        return []
    if not base.is_dir():
        return []
    skip_r = tuple(s.resolve() for s in skip)
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        here = Path(dirpath)
        keep = []
        for d in sorted(dirnames):
            if d.startswith(".") or d in _SKIP_DIRS or (here / d).resolve() in skip_r:
                continue
            if _secret_named(d, folder=True):
                skipped("secret-name")
                continue
            keep.append(d)
        dirnames[:] = keep
        for fn in sorted(filenames):
            if not fn.lower().endswith(_DOC_SUFFIXES):
                continue
            if fn.startswith(".") or _secret_named(fn):
                skipped("hidden-or-secret-name")
                continue
            f = here / fn
            try:
                if f.is_symlink():
                    skipped("link")
                    continue
                real = f.resolve(strict=True)
                st = real.stat()
            except OSError:
                skipped("unreadable")
                continue
            if not real.is_relative_to(base) or not stat.S_ISREG(st.st_mode):
                skipped("link")
                continue
            if st.st_size > MAX_DOC_BYTES:
                skipped("too-large")
                continue
            if _binary(f):
                skipped("binary")
                continue
            if len(out) >= MAX_DOC_FILES:
                skipped("file-limit")
                continue
            out.append(f)
    return out


def _secret_named(name: str, folder: bool = False) -> bool:
    """A file or folder name that most likely holds secrets."""
    stem = name if folder else Path(name).stem
    if _SECRET_NAME.search(name):
        return True
    s = fold(stem)
    return bool(_PASSWORD_WORD.search(s)) and not _PASSWORD_TOPIC.search(s)


def doc_skips() -> dict[str, int]:
    """What the extra sources leave out now, by reason."""
    stats: dict[str, int] = {}
    cards: set[str] = set()
    for root in common.extra_sources():
        for f in doc_files(root, skip=(common.data_dir(),), stats=stats):
            key = card_key(f, root)
            if key in cards:  # the same card (id, else path) seen in an earlier place
                stats["duplicate-card"] = stats.get("duplicate-card", 0) + 1
            cards.add(key)
    return stats


def sources(store: str | None = None) -> list[tuple[Path, str, str]]:
    """(file, kind, session) of every indexed Markdown file; ``store`` MAIN: our own files only,
    DOCS: the documents only (None: both)."""
    data = common.data_dir()
    own = _own_sources(data)
    if store == MAIN:
        return own
    # a file that is also our own (a decision folder named as a source too) stays ours only
    docs = _doc_sources(data, {str(p) for p, _, _ in own})
    return docs if store == DOCS else own + docs


def own_paths() -> set[str]:
    return {str(p) for p, _, _ in _own_sources(common.data_dir())}


def _own_sources(data: Path) -> list[tuple[Path, str, str]]:
    out: list[tuple[Path, str, str]] = []
    if data.is_dir():
        out += [(f, kind, session) for session, f, kind in common.session_records()]
    team = common.team_file()
    if team is not None and team.is_file():
        out.append((team, "team", ""))
    kd = common.decision_dir()
    if kd is not None and kd.is_dir():
        for f in sorted(kd.glob("*.md")):
            if f.name.lower() != "readme.md":
                out.append((f, "decision", ""))
    return out


# [ \t]*, not \s*: an empty "id:" must not take the next line's word as the id
_CARD_ID = re.compile(r"^id:[ \t]*['\"]?([^'\"\s]+)", re.M)


def card_key(f: Path, root: Path) -> str:
    """Which card a document is: its front matter ``id:``, else its path inside its source.

    The same card in two sources (a copy of a knowledge base beside the base itself) is indexed
    once: the first source wins. The front matter is read as far as ``parse_document`` reads it
    (FRONT_MATTER_LINES), with a byte order mark allowed."""
    lines: list[str] = []
    try:
        with f.open(encoding="utf-8-sig", errors="replace") as fh:
            for ln in fh:
                lines.append(ln.rstrip("\r\n"))
                if len(lines) >= FRONT_MATTER_LINES:
                    break
    except OSError:
        pass
    k = _front_end(lines)
    if k is not None:
        m = _CARD_ID.search("\n".join(lines[1:k]))
        if m:
            return "id:" + m.group(1)
    try:
        return "path:" + f.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return "path:" + str(f)


def _doc_sources(data: Path, seen: set[str]) -> list[tuple[Path, str, str]]:
    out: list[tuple[Path, str, str]] = []
    cards: set[str] = set()
    for root in common.extra_sources():
        for f in doc_files(root, skip=(data,)):
            key = card_key(f, root)
            if str(f) in seen or key in cards:
                continue
            seen.add(str(f))
            cards.add(key)
            out.append((f, "document", ""))
    return out


# ---------------------------------------------------------------- index
def fold(text: str) -> str:
    """Lower-case, Turkish-aware, accents removed: ş→s, ı/İ→i, ğ→g … (both index and query)."""
    t = text.replace("İ", "i").replace("I", "i").replace("ı", "i").lower()
    t = unicodedata.normalize("NFKD", t)
    return "".join(ch for ch in t if not unicodedata.combining(ch))


def connect(store: str = MAIN) -> sqlite3.Connection:
    """The index of ``store``: MAIN ``memory.db`` (our own records), DOCS ``documents.db``."""
    if store not in (MAIN, DOCS):
        raise ValueError(store)
    d = common.data_dir()
    d.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(d / f"{store}.db", timeout=10)
    if c.execute("PRAGMA user_version").fetchone()[0] != INDEX_VERSION:
        # a new file or another table layout: the index is derived data, so its tables are
        # dropped and built anew. In one write transaction, with the number read again inside it:
        # sessions starting together may all see the other number, and a drop loop cut short by
        # another's lock would leave rows in the search tables whose records are gone (every
        # later update would then fail).
        c.execute("BEGIN IMMEDIATE")
        try:
            if c.execute("PRAGMA user_version").fetchone()[0] != INDEX_VERSION:
                for (tname,) in c.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                    " AND name NOT LIKE '%\\_%' ESCAPE '\\'"
                ).fetchall():
                    c.execute(f'DROP TABLE IF EXISTS "{tname}"')
                c.execute(f"PRAGMA user_version={INDEX_VERSION}")
            c.commit()
        except BaseException:
            c.rollback()
            raise
    c.executescript(
        """
        CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, mtime REAL, size INTEGER);
        CREATE TABLE IF NOT EXISTS records(id INTEGER PRIMARY KEY, path TEXT, kind TEXT, title TEXT,
            text TEXT, date TEXT, time TEXT, session TEXT, position INTEGER, vector BLOB);
        CREATE INDEX IF NOT EXISTS records_path ON records(path);
        CREATE TABLE IF NOT EXISTS supersedes(old TEXT, new TEXT);
        CREATE VIRTUAL TABLE IF NOT EXISTS words USING fts5(title, text, tokenize='unicode61');
        CREATE VIRTUAL TABLE IF NOT EXISTS parts USING fts5(title, text, tokenize='trigram');
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
        """
    )
    _follow_model(c, store)
    return c


def _meta(c: sqlite3.Connection, key: str) -> str | None:
    row = c.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def store_of(c: sqlite3.Connection) -> str:
    return _meta(c, "store") or MAIN


def _follow_model(c: sqlite3.Connection, store: str) -> None:
    """Records which model the index's vectors belong to, once.

    A process whose setting names another model does not change the index here: the data folder
    is shared by every checkout and session, and one session's environment must not wipe the
    vectors the others use. It searches without meaning until ``index`` adopts the
    new model (``adopt_model``)."""
    if _meta(c, "store") == store and _meta(c, "model") is not None:
        return  # the common case, read only
    c.execute("BEGIN IMMEDIATE")
    try:
        if _meta(c, "model") is None:
            # vectors without a model record belong to an unknown model: made again, never
            # labelled with the configured one
            c.execute("UPDATE records SET vector=NULL WHERE vector IS NOT NULL")
            c.execute("INSERT OR REPLACE INTO meta VALUES('model', ?)", (embed_model(store),))
        c.execute("INSERT OR REPLACE INTO meta VALUES('store', ?)", (store,))
        c.commit()
    except BaseException:
        c.rollback()
        raise


def model_matches(c: sqlite3.Connection) -> bool:
    """The index's vectors are of the model this process embeds queries with."""
    return _meta(c, "model") == embed_model(store_of(c))


def adopt_model(c: sqlite3.Connection) -> bool:
    """``index``: the index takes the setting's model; another model's vectors go (their cosines
    mean nothing next to the new ones) and ``vectorize`` makes them again. True if it changed."""
    model = embed_model(store_of(c))
    c.execute("BEGIN IMMEDIATE")
    try:
        if _meta(c, "model") == model:
            c.rollback()
            return False
        c.execute("UPDATE records SET vector=NULL WHERE vector IS NOT NULL")
        c.execute("INSERT OR REPLACE INTO meta VALUES('model', ?)", (model,))
        c.commit()
        return True
    except BaseException:
        c.rollback()
        raise


def _drop_file(c: sqlite3.Connection, path: str) -> None:
    ids = [r[0] for r in c.execute("SELECT id FROM records WHERE path=?", (path,))]
    for i in ids:
        c.execute("DELETE FROM words WHERE rowid=?", (i,))
        c.execute("DELETE FROM parts WHERE rowid=?", (i,))
    c.execute("DELETE FROM records WHERE path=?", (path,))


_ALL = -1


def index_update(
    c: sqlite3.Connection | None = None, vector_budget_s: float = 2.0, max_docs: int | None = _ALL
) -> int:
    """Bring the index in line with the Markdown files; returns the number of new records.

    One writer at a time (BEGIN IMMEDIATE before reading what is indexed): two hooks re-indexing
    the same file together would leave the words of dropped records in the search tables.
    ``max_docs``: new or changed extra-source documents taken in this call (default DOC_BATCH, so
    a hook stays inside its timeout; None = all, the CLI ``index``); the rest come next time."""
    c = c or connect()
    if max_docs == _ALL:
        max_docs = DOC_BATCH
    if c.in_transaction:
        c.commit()
    c.execute("BEGIN IMMEDIATE")
    try:
        if _orphans_ahead(c):  # their ids are the next ones a new record gets: clear them first
            _drop_orphans(c)
        n, changed = _index_files(c, max_docs, store_of(c))
        if changed:
            _drop_orphans(c)
        c.commit()
    except BaseException:
        c.rollback()
        raise
    if vector_budget_s > 0:
        vectorize(c, vector_budget_s)
    return n


def _drop_orphans(c: sqlite3.Connection) -> None:
    """Delete search rows whose record is gone (left by an interrupted or foreign write)."""
    for t in ("words", "parts"):
        c.execute(f"DELETE FROM {t} WHERE rowid NOT IN (SELECT id FROM records)")  # noqa: S608


def _orphans_ahead(c: sqlite3.Connection) -> bool:
    """A search row above the last record: a new record would be given its id and the insert
    would fail for good. Cheap (a rowid range), so it is asked on every update."""
    top = c.execute("SELECT coalesce(max(id), 0) FROM records").fetchone()[0]
    return any(
        c.execute(f"SELECT 1 FROM {t} WHERE rowid > ? LIMIT 1", (top,)).fetchone()  # noqa: S608
        for t in ("words", "parts")
    )


def _index_files(
    c: sqlite3.Connection, max_docs: int | None = None, store: str = MAIN
) -> tuple[int, bool]:
    known = {r[0]: (r[1], r[2]) for r in c.execute("SELECT path, mtime, size FROM files")}
    kinds = dict(c.execute("SELECT path, min(kind) FROM records GROUP BY path").fetchall())
    changed = False
    files = sources(store)
    n = 0
    docs = 0
    doc_bytes = 0
    seen: set[str] = set()
    for p, kind, sess in files:
        path = str(p)
        seen.add(path)
        try:
            s = p.stat()
        except OSError:
            continue
        if known.get(path) == (s.st_mtime, s.st_size) and kinds.get(path, kind) == kind:
            continue  # unchanged, and still the same kind (a folder may become decisions)
        if kind == "document" and max_docs is not None:
            over = docs > 0 and doc_bytes + s.st_size > DOC_BATCH_BYTES
            if docs >= max_docs or over:
                continue  # next call; it stays "seen", so nothing indexed is dropped
            docs += 1
            doc_bytes += s.st_size
        changed = True
        old_vec = {
            (title, text): v
            for title, text, v in c.execute(
                "SELECT title, text, vector FROM records WHERE path=? AND vector IS NOT NULL",
                (path,),
            )
        }
        _drop_file(c, path)
        c.execute("DELETE FROM supersedes WHERE new=?", (p.name,))
        if kind == "decision":
            for old in replaced_files(p):
                c.execute("INSERT INTO supersedes(old, new) VALUES(?,?)", (old, p.name))
        records = parse_document(p) if kind == "document" else parse_markdown(p)
        if kind == "document":  # a document is not ours: secrets in it never reach a session
            records = [
                Record(common.mask_document(r.title), common.mask_document(r.text), r.date, r.time)
                for r in records
            ]
        for k, r in enumerate(records):
            cur = c.execute(
                "INSERT INTO records"
                "(path, kind, title, text, date, time, session, position, vector)"
                " VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    path,
                    kind,
                    r.title,
                    r.text,
                    r.date,
                    r.time,
                    sess,
                    k,
                    old_vec.get((r.title, r.text)),
                ),
            )
            i = cur.lastrowid
            c.execute(
                "INSERT INTO words(rowid, title, text) VALUES(?,?,?)",
                (i, fold(r.title), fold(r.text)),
            )
            c.execute(
                "INSERT INTO parts(rowid, title, text) VALUES(?,?,?)",
                (i, fold(r.title), fold(r.text)),
            )
            n += 1
        c.execute(
            "INSERT OR REPLACE INTO files(path, mtime, size) VALUES(?,?,?)",
            (path, s.st_mtime, s.st_size),
        )
    gone = set(known) - seen
    limited = store == DOCS and bool(gone) and max_docs is not None
    ours = own_paths() if limited else set()
    roots = [r.resolve() for r in common.extra_sources()] if limited else []
    for path in gone:
        if (
            store == DOCS
            and kinds.get(path) == "document"
            and max_docs is not None
            and Path(path).exists()
            and path not in ours  # became our own (a decision folder): it leaves the documents
            # inside a source this process lists, it is left out on purpose (the same card
            # earlier in the list, a secret name …): it goes now, not at the next ``index``
            and not any(Path(path).resolve().is_relative_to(r) for r in roots)
        ):
            # a hook whose process has other extra sources (another worktree's code, an env
            # var) leaves documents alone; a removed source goes with ``index`` (the CLI)
            continue
        changed = True
        _drop_file(c, path)
        c.execute("DELETE FROM supersedes WHERE new=?", (Path(path).name,))
        c.execute("DELETE FROM files WHERE path=?", (path,))
    return n, changed


# ---------------------------------------------------------------- meaning (Ollama)
OLLAMA_DOWN_SECONDS = 300  # the "embed_down" mark: the connection was refused, Ollama is off
# the "embed_slow" mark: Ollama answered too late (a timeout, e.g. loading the model at a cold
# start). A passing state, so it is tried again sooner: meaning search must not stay away for long
OLLAMA_SLOW_SECONDS = 30


_MODEL_FOR: dict[str, str] = {}  # a model named for one call (``index_store``), by store
_index_models: dict[str, tuple[tuple[int, int], str]] = {}  # file → (mtime, size), model


def _vector_model(path: Path) -> str:
    """The model whose vectors an index file holds, "" when it holds none (or cannot be read).
    Read only; asked again when the file changed, and the last answer stands while the file is
    busy."""
    try:
        st = path.stat()
    except OSError:
        return ""
    key, seen = (st.st_mtime_ns, st.st_size), _index_models.get(str(path))
    if seen and seen[0] == key:
        return seen[1]
    try:
        c = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=0.5)
        try:
            has = c.execute("SELECT 1 FROM records WHERE vector IS NOT NULL LIMIT 1").fetchone()
            row = c.execute("SELECT value FROM meta WHERE key='model'").fetchone()
        finally:
            c.close()
    except sqlite3.Error:
        return seen[1] if seen else ""
    model = row[0] if has and row and row[0] else ""
    _index_models[str(path)] = (key, model)
    return model


def index_model(store: str = MAIN) -> str:
    """The model of the vectors this store's index already has ("" when it has none)."""
    return _vector_model(common.data_dir() / f"{store}.db")


def embed_model(store: str = MAIN) -> str:
    """The meaning model of an index: the person's setting; else the model of the vectors the
    index already holds (no vector is thrown away and no model is asked for behind the person's
    back — ``reembed`` moves it); else the default."""
    if store in _MODEL_FOR:
        return _MODEL_FOR[store]
    said = profile.setting("DOC_EMBED_MODEL" if store == DOCS else "EMBED_MODEL")
    if said:
        return said
    return index_model(store) or (DOC_EMBED_MODEL if store == DOCS else EMBED_MODEL)


def _nomic(model: str) -> bool:
    return model.split(":")[0].startswith("nomic-embed")


def embed_chars(model: str) -> int:
    """Characters of one text the model is given: 2 000 stay inside nomic's 2 048-token window;
    bge-m3 reads 8 192 tokens, a whole record (RECORD_LIMIT) fits."""
    return 2000 if _nomic(model) else RECORD_LIMIT


def embed(
    texts: list[str], prefix: str, timeout: float = 20.0, model: str | None = None
) -> list[list[float]] | None:
    """Vectors from the local Ollama; None when it is off (word search then works alone).
    ``prefix``: QUERY or DOCUMENT (nomic's task prefixes; other models get the text alone)."""
    return embed_http(texts, prefix, timeout, model)


def embed_http(
    texts: list[str], prefix: str, timeout: float = 20.0, model: str | None = None
) -> list[list[float]] | None:
    if profile.setting("EMBED") == "off" or not texts:
        return None
    model = model or embed_model(MAIN)
    down = common.data_file("embed_down")
    slow = slow_mark(model)
    for mark, window in ((down, OLLAMA_DOWN_SECONDS), (slow, OLLAMA_SLOW_SECONDS)):
        try:
            if time.time() - mark.stat().st_mtime < window:
                return None
        except OSError:
            pass
    if model in missing_models():
        return None
    pre = prefix if _nomic(model) else ""
    n = embed_chars(model)
    body = {"model": model, "input": [pre + t[:n] for t in texts], "keep_alive": "2m"}
    req = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with common.open_local(req, timeout) as r:  # loopback only, never through a proxy
            vs = json.loads(r.read())["embeddings"]
    except urllib.error.HTTPError as e:  # Ollama answered: 404 = this model is not pulled
        with contextlib.suppress(OSError):
            common.private_data_dir()
            if e.code == 404:
                _mark_missing(model)
            else:  # e.g. 500, the model could not load: as slow, not asked on every prompt
                slow.touch()
        return None
    except OSError as e:  # refused → off for a while; timeout / reset → slow, a shorter while
        with contextlib.suppress(OSError):
            common.private_data_dir()
            (down if _refused(e) else slow).touch()
        return None
    except (ValueError, KeyError):
        return None
    return vs if isinstance(vs, list) and len(vs) == len(texts) else None


def slow_mark(model: str) -> Path:
    """The "too slow" mark of one model: a document model still loading must not take away the
    model recall uses. Our own index's model has the plain mark (``embed_slow`` of
    ``common.DATA_FILES``), another model's is that name + "." + the model."""
    plain = common.data_file("embed_slow")
    if model == embed_model(MAIN):
        return plain
    return plain.with_name(plain.name + "." + re.sub(r"[^A-Za-z0-9_-]", "_", model))


def missing_models() -> set[str]:
    """Models Ollama said it does not have, in the last OLLAMA_DOWN_SECONDS (the
    ``model_missing`` mark)."""
    mark = common.data_file("model_missing")
    try:
        if time.time() - mark.stat().st_mtime >= OLLAMA_DOWN_SECONDS:
            return set()
        return {ln.strip() for ln in mark.read_text(encoding="utf-8").splitlines() if ln.strip()}
    except OSError:
        return set()


def _mark_missing(model: str) -> None:
    with contextlib.suppress(OSError):
        common.private_data_dir()
        mark = common.data_file("model_missing")
        have = missing_models()
        mark.write_text("\n".join(sorted(have | {model})) + "\n", encoding="utf-8")


def _refused(e: OSError) -> bool:
    """Connection refused (nothing listens on the port); urllib wraps it in URLError."""
    reason = getattr(e, "reason", None)
    return isinstance(e, ConnectionRefusedError) or isinstance(reason, ConnectionRefusedError)


def _pack(v: list[float]) -> bytes:
    return array.array("f", v).tobytes()


def _unpack(b: bytes) -> list[float]:
    a = array.array("f")
    a.frombytes(b)
    return list(a)


def _cos(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0  # two models' vectors (sizes differ): not comparable
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)  # noqa: B905 — python 3.9


def drop_foreign_vectors(c: sqlite3.Connection, size: int) -> int:
    """Vectors of another size than the model's (``size`` floats) go, so ``vectorize`` makes them
    again. They belong to another model whatever the index's model record says; ``_cos`` gives
    such a vector 0, so its record would stay out of the meaning list."""
    where = "WHERE vector IS NOT NULL AND length(vector) != ?"
    width = size * array.array("f").itemsize
    if not c.execute(f"SELECT 1 FROM records {where} LIMIT 1", (width,)).fetchone():
        return 0  # the common case, read only
    c.execute("BEGIN IMMEDIATE")
    try:
        n = c.execute(f"UPDATE records SET vector=NULL {where}", (width,)).rowcount
        c.commit()
    except BaseException:
        c.rollback()
        raise
    return n


def vectorize(c: sqlite3.Connection, budget_s: float = 2.0, batch: int = 32) -> int:
    """Embed records that have no vector yet, within a time budget (the rest later); a vector of
    another size than the model's goes on the way (``drop_foreign_vectors``)."""
    t0 = time.monotonic()
    checked = False
    model = embed_model(store_of(c))
    if not retrieval.meaning_on():
        return 0  # Lite profile / embedding off: no model is asked; vectors there are kept
    if not model_matches(c):
        return 0  # the index holds another model's vectors: only ``index`` changes that
    done = 0
    while time.monotonic() - t0 < budget_s:
        rows = c.execute(
            "SELECT id, title, text FROM records WHERE vector IS NULL LIMIT ?", (batch,)
        ).fetchall()
        if not rows:
            break
        left = budget_s - (time.monotonic() - t0)
        vs = embed(
            [f"{title}\n{text}" for _, title, text in rows],
            DOCUMENT,
            timeout=max(0.5, min(20.0, left)),
            model=model,
        )
        if not vs:
            break
        if not checked:
            checked = True
            drop_foreign_vectors(c, len(vs[0]))
        c.execute("BEGIN IMMEDIATE")
        try:
            if _meta(c, "model") != model:  # ``index`` of another model came in meanwhile
                c.rollback()
                break
            for (i, _, _), v in zip(rows, vs):  # noqa: B905 — lengths checked; python 3.9
                c.execute("UPDATE records SET vector=? WHERE id=?", (_pack(v), i))
            c.commit()
        except BaseException:
            c.rollback()
            raise
        done += len(rows)
    return done


# ---------------------------------------------------------------- search
_STOP_WORDS = (
    "ve ile bir bu su o da de mi mu ne neden nasil icin gibi ama veya ya hangi hangisi kim"
    " nerede zaman olan oldu olur var yok cok daha en the a an of to is in on for and or"
)
_STOP = set(_STOP_WORDS.split())


MAX_TERMS = 16


def _terms(q: str, min_len: int, c: sqlite3.Connection | None = None) -> list[str]:
    """Distinct query words. A long message keeps its MAX_TERMS rarest words (fewest records in
    the index), not its first ones: the question often comes after a preamble."""
    ts = [t for t in re.findall(r"[\w.\-/]+", fold(q)) if len(t) >= min_len and t not in _STOP]
    seen: list[str] = []
    for t in ts:
        t = t.strip(".-/")
        if len(t) >= min_len and t not in seen:
            seen.append(t)
    if len(seen) <= MAX_TERMS or c is None:
        return seen[:MAX_TERMS]
    df = {t: _doc_count(c, t) for t in seen}
    # a word found in no record cannot find anything: it goes last, not first
    keep = set(sorted(seen, key=lambda t: (df[t] == 0, df[t], seen.index(t)))[:MAX_TERMS])
    return [t for t in seen if t in keep]


def _doc_count(c: sqlite3.Connection, term: str) -> int:
    """Records containing ``term``, also inside a longer word ("kume" in "kumesi")."""
    table = "parts" if len(term) >= 3 else "words"  # trigram needs 3 characters
    try:
        return c.execute(
            f"SELECT count(*) FROM {table} WHERE {table} MATCH ?",
            ('"' + term.replace('"', "") + '"',),
        ).fetchone()[0]
    except sqlite3.Error:
        return 1 << 30  # a term FTS cannot parse is not specific


STEM_MIN = 5  # the shortest beginning of a word that may stand for it in the part search


def _reach(c: sqlite3.Connection, terms: list[str]) -> list[str]:
    """Part-search terms, where a word found in no record gives way to its longest beginning
    that is found: "deployments" reaches "deploy". In a language that puts its suffixes at the
    end (Turkish: "ayarlarımızdan" reaches "ayarlar") a question's word is often longer than the
    record's. A word that is found stays as it is, and a beginning shorter than STEM_MIN is not
    tried (it would match too much)."""
    out: list[str] = []
    for t in terms:
        if len(t) > STEM_MIN and _doc_count(c, t) == 0:
            lo, hi = STEM_MIN, len(t) - 1  # found(n) is monotone: a shorter beginning finds more
            if _doc_count(c, t[:lo]) > 0:
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if _doc_count(c, t[:mid]) > 0:
                        lo = mid
                    else:
                        hi = mid - 1
                t = t[:lo]
        if t not in out:
            out.append(t)
    return out


def _fts(c: sqlite3.Connection, table: str, terms: list[str], limit: int = 30) -> list[int]:
    if not terms:
        return []
    q = " OR ".join('"' + t.replace('"', "") + '"' for t in terms)
    try:
        rows = c.execute(
            f"SELECT rowid FROM {table} WHERE {table} MATCH ?"
            f" ORDER BY round(bm25({table}, 3.0, 1.0), 6),"
            f" rowid LIMIT {int(limit)}",
            (q,),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    return [r[0] for r in rows]


def rrf(lists: list[list]) -> dict:  # ids, or (index, id) when two indexes are fused
    """Reciprocal rank fusion: each list adds 1/(k + rank), rank counted from 1."""
    score: dict = {}
    for lst in lists:
        for rank, i in enumerate(lst, start=1):
            score[i] = score.get(i, 0.0) + 1.0 / (RRF_K + rank)
    return score


# kinds of our own records that may be measured one place per file (MEMLAYER_ONE_PER_FILE);
# observations and reflections never: each line of a session's file is its own fact
_COLLAPSIBLE = {"decision", "team"}


def collapse_kinds(store: str) -> set[str]:
    """Kinds whose records take one place per file in each list: documents always; our own
    decision / team files only when MEMLAYER_ONE_PER_FILE names them (a measurement option)."""
    if store == DOCS:
        return {"document"}
    asked = {k.strip() for k in profile.setting("ONE_PER_FILE").split(",") if k.strip()}
    return asked & _COLLAPSIBLE


def _one_per_file(lst: list[int], file_of: dict[int, str]) -> list[int]:
    """``lst`` with only the best-ranked record of each collapsed file, cut at LIST_LEN."""
    out: list[int] = []
    seen: set[str] = set()
    for i in lst:
        f = file_of.get(i)
        if f is not None:
            if f in seen:
                continue
            seen.add(f)
        out.append(i)
        if len(out) >= LIST_LEN:
            break
    return out


def ranked_lists(
    q: str, c: sqlite3.Connection, timeout: float = 20.0
) -> tuple[dict[str, list[int]], dict[int, float]]:
    """The three ranked lists and the cosine of every record in the meaning list.

    Where a kind is collapsed (``collapse_kinds``) each list is taken LIST_DEPTH deep, then a file
    keeps only its best record, so one long document cannot fill a list with its sections and
    push the other documents out. Otherwise a list is LIST_LEN deep."""
    store = store_of(c)
    kinds = collapse_kinds(store)
    depth = LIST_DEPTH if kinds else LIST_LEN
    file_of: dict[int, str] = {}
    if kinds:
        marks = ",".join("?" * len(kinds))
        sql = f"SELECT id, path FROM records WHERE kind IN ({marks})"  # noqa: S608 — "?" marks only
        file_of = dict(c.execute(sql, sorted(kinds)).fetchall())
    lists = {
        "words": _fts_files(c, "words", _terms(q, 2, c), depth, file_of),
        "parts": _fts_files(c, "parts", _reach(c, _terms(q, 3, c)), depth, file_of),
    }
    cos: dict[int, float] = {}
    # another model's vectors (until ``index`` adopts the setting): no meaning list; none in the
    # Lite profile either, it asks no embedding model at all
    ask = retrieval.meaning_on() and model_matches(c)
    qv = embed([q], QUERY, timeout=timeout, model=embed_model(store)) if ask else None
    if qv:
        scored = []
        for i, b in c.execute("SELECT id, vector FROM records WHERE vector IS NOT NULL"):
            s = _cos(qv[0], _unpack(b))
            cos[i] = s
            if s >= MEANING_MIN:
                scored.append((s, i))
        scored.sort(key=lambda x: (-round(x[0], 6), x[1]))  # ties: lower id first, as FTS
        lists["meaning"] = [i for _, i in (scored if kinds else scored[:depth])]
    if kinds:
        lists = _collapse(lists, file_of)
    return lists, cos


def _fts_files(
    c: sqlite3.Connection, table: str, terms: list[str], depth: int, file_of: dict[int, str]
) -> list[int]:
    """An FTS list deep enough that LIST_LEN files are in it once collapsed: one document with
    hundreds of matching sections can fill LIST_DEPTH alone. Deepens up to 16×."""
    lst = _fts(c, table, terms, limit=depth)
    limit = depth
    while file_of and len(lst) >= limit and limit < depth * 16:
        if len({file_of.get(i, i) for i in lst}) >= LIST_LEN:
            break
        limit *= 4
        lst = _fts(c, table, terms, limit=limit)
    return lst


def _collapse(lists: dict[str, list[int]], file_of: dict[int, str]) -> dict[str, list[int]]:
    """One place per collapsed file in each list, held by ONE record of that file in every list:
    its best record overall (fused over the lists). Fusing the record ids themselves would let a
    document that is first in all three lists with three different sections lose to one that is
    second in all three, and would show it more than once."""
    fused = rrf(list(lists.values()))
    best: dict[str, int] = {}
    for i in sorted(fused, key=lambda x: (-fused[x], x)):
        f = file_of.get(i)
        if f is not None and f not in best:
            best[f] = i
    return {
        k: _one_per_file([best[file_of[i]] if i in file_of else i for i in v], file_of)
        for k, v in lists.items()
    }


def fetch(c: sqlite3.Connection, i: int) -> dict | None:
    row = c.execute(
        "SELECT path, kind, title, text, date, time, session, position FROM records WHERE id=?",
        (i,),
    ).fetchone()
    if row is None:  # a search row without its record (see _drop_orphans)
        return None
    path, kind, title, text, date, time_, session, position = row
    return {
        "id": i,
        "path": path,
        "kind": kind,
        "title": title,
        "text": text,
        "date": date,
        "time": time_,
        "session": session,
        "position": position,
    }


def search(
    q: str,
    n: int = 5,
    c: sqlite3.Connection | None = None,
    stores: tuple[str, ...] | None = None,
    rerank_wait_s: float = 0.0,
) -> list[dict]:
    """Records for ``q``: from ``c`` alone when given, else from our own index and, when there
    are documents, the document index too; their lists are fused together by rank (RRF needs no
    common cosine scale, so two models can meet here). ``stores`` narrows it (``--docs``,
    ``--own``)."""
    if c is not None:
        conns = [c]
    else:
        want = stores or (MAIN, DOCS)
        has_docs = bool(common.extra_sources()) or (common.data_dir() / f"{DOCS}.db").is_file()
        conns = [connect(st) for st in want if st == MAIN or has_docs]
    lists: dict[str, list[tuple[int, int]]] = {}
    cos: dict[tuple[int, int], float] = {}
    for k, cc in enumerate(conns):
        index_update(cc, vector_budget_s=2.0)
        ls, cs = ranked_lists(q, cc)
        for name, lst in ls.items():
            lists[f"{name}:{k}"] = [(k, i) for i in lst]
        cos.update({(k, i): v for i, v in cs.items()})
    scores = rrf(list(lists.values()))
    out = []
    # as many as asked for; in the Advanced profile the cross-encoder sees RRF's first
    # RERANK_TOP and the answer is still the first ``n`` (retrieval.rerank changes only order)
    depth = max(n, retrieval.RERANK_TOP) if retrieval.preferred()[0] == retrieval.ADVANCED else n
    for key in sorted(scores, key=lambda x: (-scores[x], x))[:depth]:
        k, i = key
        r = fetch(conns[k], i)
        if r is None:
            continue
        r.update(
            score=round(scores[key], 5),
            cosine=round(cos.get(key, 0.0), 3),
            lists={name.split(":")[0] for name, lst in lists.items() if key in lst},
        )
        out.append(r)
    out, info = retrieval.rerank(q, out, wait_s=rerank_wait_s)
    want, act = retrieval.preferred()[0], retrieval.active()
    if info.get("fallback") and act[0] != retrieval.LITE:  # said as it went, not as it is now
        act = (retrieval.STANDARD, f"reranker not used: {info['reason']}")
    retrieval.last.clear()
    retrieval.last.update(info, preferred=want, active=act[0], fallback_reason=act[1])
    return out[:n]


# ---------------------------------------------------------------- CLI
def session_mapping(name: str | None, session: str | None, overwrite: bool, listing: bool) -> int:
    """``memory.py session``: show, write or list the session-name mappings.

    Exit 0 done, 1 another name is mapped (kept; ``--overwrite`` replaces it), 2 bad input."""
    d = common.identity_dir()
    if d is None and (listing or name is not None):
        print(
            "Session name mapping is off in this project (profile .claude/memlayer.json: "
            "session_names). To name a session, set the MEMLAYER_SESSION environment variable."
        )
        return 2
    if listing and (name is not None or overwrite):
        print("--list cannot be used with a name or with --overwrite.")
        return 2
    if listing:
        rows = []
        if d.is_dir():
            for f in d.iterdir():
                if f.is_file() and not f.name.startswith("."):
                    rows.append((f.stat().st_mtime, f.name, common.mapped_name(f.name)))
        for _, sid, mapped in sorted(rows):
            print(f"{sid}  {mapped}")
        if not rows:
            print(f"No mappings ({d}).")
        return 0
    sid = (session or os.environ.get("CLAUDE_CODE_SESSION_ID", "")).strip()
    if not sid:
        print("No session id: give --session <session_id> (CLAUDE_CODE_SESSION_ID is empty).")
        return 2
    if name is None:
        current = common.session_name({"session_id": sid})
        source = (
            "mapping"
            if common.mapped_name(sid)
            else ("environment" if not current.startswith("s-") else "unnamed")
        )
        print(f"{sid}  {current}  ({source})")
        return 0
    status, eff = common.claim_name(sid, name, overwrite=overwrite)
    if status == "invalid":
        print(
            f"Invalid name or session id: {name!r} / {sid!r}. A name is a short code (it starts "
            "with a letter; letters, digits, _ and -; at most 32 characters). Reserved names "
            "and the s- prefix are not allowed."
        )
        return 2
    if status == "taken":
        print(f"{sid} is already mapped to {eff}; not changed. To overwrite: --overwrite")
        return 1
    print(f"{sid}  {eff}  ({'written' if status == 'written' else 'already so'}: {d / sid})")
    return 0


def doc_backlog() -> str:
    """A note when the document index is behind its sources (a search takes DOC_BATCH files and
    a 2-second vector budget per call; hooks never advance it), else ""."""
    c = connect(DOCS)
    try:
        known = {r[0]: (r[1], r[2]) for r in c.execute("SELECT path, mtime, size FROM files")}
        waiting = 0
        for p, _, _ in sources(DOCS):
            try:
                s = p.stat()
            except OSError:
                continue
            if known.get(str(p)) != (s.st_mtime, s.st_size):
                waiting += 1
        bare = 0
        if model_matches(c) and profile.setting("EMBED") != "off":
            bare = c.execute("SELECT count(*) FROM records WHERE vector IS NULL").fetchone()[0]
    finally:
        c.close()
    parts = []
    if waiting:
        parts.append(f"files not indexed yet: {waiting}")
    if bare:
        parts.append(f"records without a meaning vector: {bare}")
    if not parts:
        return ""
    return (
        "Note: the document index is incomplete (" + ", ".join(parts) + "). To complete it: "
        "python3 tools/memlayer/memory.py index"
    )


def retrieval_line(info: dict) -> str:
    """How the last search ranked, in one line: the profile wanted, the one used, and why they
    differ. A fallback is said as a fallback, never as the model's result."""
    want, act = info.get("preferred", ""), info.get("active", "")
    line = f"Retrieval profile: {act}"
    if act != want:
        line += f" (preferred: {want}; fallback: {info.get('fallback_reason') or 'unknown'})"
    if info.get("ranked_by") == "cross-encoder":
        line += f" · reranked by cross-encoder ({info['candidates']} candidates, {info['ms']} ms)"
    elif want == retrieval.ADVANCED and act == want and info.get("reason"):
        line += f" · rank fusion order kept: {info['reason']}"
    else:
        line += " · ranked by rank fusion (RRF)"
    return line


def _mark_changed(res: list[dict]) -> None:
    """A found record whose value a later change line replaced says so. It is still shown (the
    person asked for it); automatic recall leaves such a record out."""
    try:
        from . import context

        c = connect()
        for r in res:
            if r.get("kind") in ("observation", "reflection"):
                new = context.changed_by(c, r)
                if new:
                    r["changed_later"] = " ".join(v for v in (new["date"], new["time"]) if v)
    except Exception:  # noqa: BLE001, S110 — a note must never cost the search its results
        pass


def _print_results(res: list[dict], as_json: bool, info: dict | None = None) -> None:
    if as_json:
        rows = [{**r, "lists": sorted(r["lists"])} for r in res]
        out = {"results": rows, "retrieval": info} if info is not None else rows
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return
    if not res:
        print("No matching record in memory.")
    else:
        for r in res:
            where = r["session"] or r["kind"]
            when = " ".join(v for v in (r["date"], r["time"]) if v) or "—"
            print(
                f"- [{where} · {when}] {r['title']} (score {r['score']}, "
                f"lists: {', '.join(sorted(r['lists']))})\n"
                f"  {r['text'][:400]}\n  source: {r['path']}"
                + (
                    f"\n  note: a later record changed this ({r['changed_later']}); "
                    "the newer value holds"
                    if r.get("changed_later")
                    else ""
                )
            )
    if info:
        print(retrieval_line(info))


def status() -> int:
    """``memory.py status``: is the layer on here, where its data is, what is indexed."""
    cfg = profile.config()
    rows = [
        ("Memory layer", "on" if common.enabled() else "off"),
        (
            "Profile",
            str(profile.config_path()) + ("" if profile.config_path().is_file() else " (missing)"),
        ),
        ("Switch variable", profile.enable_var()),
        ("Data root", str(common.data_dir())),
        ("Decision folder", str(common.decision_dir() or "off")),
        ("Team file", str(common.team_file() or "off")),
        ("Extra sources", ", ".join(str(x) for x in common.extra_sources()) or "none"),
        ("Board", str(common.board_path() or "off")),
        ("Session name mapping", "on" if cfg["session_names"] else "off"),
    ]
    missing = missing_models()
    for store, label in ((MAIN, "Search index"), (DOCS, "Document index")):
        model = embed_model(store)
        note = f" — not in Ollama, get it with: ollama pull {model}" if model in missing else ""
        rows.append((f"{label} meaning model", model + note))
        db = common.data_dir() / f"{store}.db"
        if db.is_file():
            c = connect(store)
            kinds = c.execute(
                "SELECT kind, count(*) FROM records GROUP BY kind ORDER BY kind"
            ).fetchall()
            held = _meta(c, "model")
            c.close()
            rows.append((label, ", ".join(f"{k} {n}" for k, n in kinds) or "empty"))
            if held != model:
                rows.append(
                    (
                        f"{label} vectors",
                        f"made by {held}, the setting is {model}: meaning search is off. "
                        "Rebuild with: python3 tools/memlayer/memory.py index",
                    )
                )
        elif store == MAIN or common.extra_sources():
            rows.append((label, "missing (python3 tools/memlayer/memory.py index)"))
    skips = doc_skips()
    if skips:
        rows.append(
            ("Skipped documents", ", ".join(f"{why} {n}" for why, n in sorted(skips.items())))
        )
    for k, v in rows:
        print(f"{k}: {v}")
    if profile.config_error():
        print(
            f"Profile error: {profile.config_error()} — hooks do not run and `index` is "
            "refused. Fix the file."
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    first = next((a for a in args if not a.startswith("-")), "")
    if first in _OTHER_COMMANDS:  # commands with their own parser: the other words are theirs
        import importlib

        name = _OTHER_COMMANDS[first][0]
        mod = importlib.import_module(f".{name}", __package__)
        if name != "features":  # one command per module: its name is not an argument of its own
            args.remove(first)
        return int(mod.main(args) or 0)
    ap = argparse.ArgumentParser(
        prog="memory.py", description="Memory layer for Claude Code sessions"
    )
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name, (_, help_) in _OTHER_COMMANDS.items():
        sp.add_parser(name, help=help_, add_help=False)
    a = sp.add_parser("search", help="search the memory (words + partial words + meaning, RRF)")
    a.add_argument("query")
    a.add_argument("-n", "--n", type=int, default=5)
    a.add_argument("--json", action="store_true")
    w = a.add_mutually_exclusive_group()
    w.add_argument("--docs", action="store_true", help="only the extra document sources")
    w.add_argument("--own", action="store_true", help="only our own records")
    a.add_argument(
        "--meta",
        action="store_true",
        help="with --json: {results, retrieval} — the profile used and how the list was ranked",
    )
    d = sp.add_parser("index", help="update the search index (meaning vectors too)")
    d.add_argument(
        "--seconds", dest="seconds", type=float, default=120.0, help="time for vectors (s)"
    )
    k = sp.add_parser("slice", help="the conversation since the last observation")
    k.add_argument("session")
    k.add_argument("--transcript")
    i = sp.add_parser("session", help="session name mapping: show, write, list")
    i.add_argument("name", nargs="?", help="the name to write (without it: show this session's)")
    i.add_argument("--session", help="session id (default: CLAUDE_CODE_SESSION_ID)")
    i.add_argument("--overwrite", action="store_true", help="replace another mapping on purpose")
    i.add_argument("--list", dest="listing", action="store_true", help="list all mappings")
    sp.add_parser("on", help="turn memory on for this person (settings.local.json, new sessions)")
    sp.add_parser("off", help="turn memory off for this person")
    sp.add_parser("status", help="state of the install and the index")
    n = sp.add_parser("install", help="install the memory layer in another project")
    n.add_argument("project")
    n.add_argument("--force", action="store_true", help="also overwrite locally changed code files")
    n.add_argument(
        "--adopt",
        action="store_true",
        help="take over an unrecorded copy: identical files and hooks are recorded as ours",
    )
    n.add_argument(
        "--dry-run", action="store_true", help="show what would be written; write nothing"
    )
    u = sp.add_parser("uninstall", help="take back what install added")
    u.add_argument("project")
    x = ap.parse_args(args)
    return _run(x)


def _index_store(c: sqlite3.Connection, seconds: float) -> dict:
    changed = adopt_model(c)  # ``index`` is where a new model setting takes effect
    probe = None
    if retrieval.meaning_on():  # the Lite profile asks no embedding model, here either
        probe = embed(["size"], QUERY, timeout=60.0, model=embed_model(store_of(c)))
    foreign = drop_foreign_vectors(c, len(probe[0])) if probe else 0
    n = index_update(c, vector_budget_s=0, max_docs=None)
    v = vectorize(c, seconds)
    total = c.execute("SELECT count(*) FROM records").fetchone()[0]
    missing = c.execute("SELECT count(*) FROM records WHERE vector IS NULL").fetchone()[0]
    out = {"new_records": n, "vectors": v, "total": total, "without_vector": missing}
    if foreign:
        out["foreign_vectors"] = foreign
    if changed:
        out["model_changed"] = embed_model(store_of(c))
    model = embed_model(store_of(c))
    if missing and model in missing_models():
        out["model_missing"] = f"ollama pull {model}"
    return out


def index_store(store: str = MAIN, seconds: float = 120.0, model: str | None = None) -> dict:
    """Bring ``store``'s index up to date (records, then vectors for ``seconds``). ``model`` names
    the meaning model for this call only (``reembed`` tries a model before the person's setting
    is written); the index adopts it the way it adopts a changed setting."""
    if store not in (MAIN, DOCS):
        raise ValueError(store)
    had = _MODEL_FOR.get(store)
    if model:
        _MODEL_FOR[store] = model
    try:
        c = connect(store)
        try:
            return _index_store(c, seconds)
        finally:
            c.close()
    finally:
        if model:
            if had is None:
                _MODEL_FOR.pop(store, None)
            else:
                _MODEL_FOR[store] = had


# commands that live in their own module: (module, what the help says)
_OTHER_COMMANDS = {
    "doctor": ("doctor", "check this install: what is ready, what is missing, how to fix it"),
    "reembed": ("reembed", "re-embed an index with another model (preview first)"),
    "settings": ("features", "show the features, or turn one on / off"),
    "board": ("features", "show the session board, or post a message"),
    "progress": ("features", "show or add to a session's progress note"),
    "sessions": ("features", "list this project's sessions"),
    "profile": ("features", "show the retrieval profile (lite / standard / advanced), or choose"),
    "notice": ("features", "what is recorded where, whose account pays, how to stop"),
    "reranker": ("reranker", "the Advanced profile's cross-encoder: status, plan, download, probe"),
}


def _run(x: argparse.Namespace) -> int:
    if x.cmd == "session":
        return session_mapping(x.name, x.session, x.overwrite, x.listing)
    if x.cmd == "search":
        stores = (DOCS,) if x.docs else (MAIN,) if x.own else None
        # a person's own search may wait for a starting reranker; a hook never does
        res = search(x.query, x.n, stores=stores, rerank_wait_s=retrieval.SEARCH_WAIT_S)
        _mark_changed(res)
        _print_results(res, x.json, dict(retrieval.last) if x.meta or not x.json else None)
        if DOCS in (stores or (DOCS,)) and common.extra_sources():
            note = doc_backlog()
            if note:  # a "nothing found" must not hide documents not indexed yet
                print(note, file=sys.stderr if x.json else sys.stdout)
    elif x.cmd == "index":
        if profile.config_error():
            print(
                f"ERROR: the profile could not be read, the index was not updated: "
                f"{profile.config_error()}",
                file=sys.stderr,
            )
            return 1
        out = _index_store(connect(MAIN), x.seconds)
        if common.extra_sources() or (common.data_dir() / f"{DOCS}.db").is_file():
            out[DOCS] = _index_store(connect(DOCS), x.seconds)  # documents.db
        skips = doc_skips()
        if skips:
            out["skipped_documents"] = skips
        print(json.dumps(out, ensure_ascii=False))
    elif x.cmd in ("on", "off"):
        from . import activation

        return activation.main([x.cmd])
    elif x.cmd == "status":
        return status()
    elif x.cmd in ("install", "uninstall"):
        from . import installer

        return installer.main(
            x.cmd,
            Path(x.project),
            force=getattr(x, "force", False),
            adopt=getattr(x, "adopt", False),
            dry_run=getattr(x, "dry_run", False),
        )
    else:
        r = transcript_slice(x.session, x.transcript, advance=False)
        print(json.dumps({k: v for k, v in r.items() if k != "text"}, ensure_ascii=False))
        print(r.get("text", "")[-3000:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
