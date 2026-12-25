#!/usr/bin/env python3
"""Background observer and reflector.

Stop hook (``on_stop``, returns at once): measures the conversation added since the last
observation. ≈30K tokens → observe now; otherwise schedule an idle check: if no new turn ends
within 60 s, the pending part is observed. A message of the user or another session that names a
change (``change_pending``) starts a pass without that wait. PreCompact forces an observation.

The observation itself runs detached (``spawn`` → ``run``): ``claude -p --model claude-sonnet-5-5``
with no tools, no session file, in a directory outside the repo (no CLAUDE.md) and with
``MEMLAYER_OBSERVER_PROCESS=1`` so none of our hooks fire inside it. One observer per session
(flock). Its output is validated, masked and appended to the observation file (append only).
After an observation, when 75–125K tokens of conversation have passed since the last reflection
and a natural boundary was seen (commit, test result, READY …) — or 125K regardless — the
reflector rewrites the reflection file (4 headings) and appends lasting-knowledge candidates to
the knowledge-suggestions file. Every model call is logged to the usage file (duration, tokens,
reported cost). File names: ``common.DATA_FILES``.

The prompt skeleton is English and the model writes the fixed words of ``common`` (task tags,
reflection headings, CHANGE lines). The content is in the language of the conversation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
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

from . import common, memory, profile  # noqa: E402

MODEL = "claude-sonnet-5-5"  # the default; a person's own choice: MEMLAYER_OBSERVER_MODEL


def model() -> str:
    """The Claude model the observer and the reflector call: the setting, else the default."""
    return profile.setting("OBSERVER_MODEL") or MODEL


OBSERVE_TOKENS = 30_000
IDLE_SECONDS = 60
CHANGE_EVERY_S = 120  # immediate passes for change messages: at most one per window
IDLE_MIN_CHARS = 4_000  # an idle check is not worth a model call for a couple of short lines
REFLECT_MIN = 75_000
REFLECT_MAX = 125_000
MAX_SLICE_CHARS = 160_000  # ≈40K tokens per observer call; a bigger backlog goes in chunks
MAX_CHUNKS = 40  # per worker run (≈1.6M tokens); the rest is picked up by the next run
FORCED_LOCK_WAIT = 120
FORCED_STALE = 600  # a pending stamp older than this (the worker died) holds no session
BACKOFF_BASE = 60  # wait after a failed observation: 1, 2, 4 … minutes
BACKOFF_MAX = 3600
CALL_TIMEOUT = 300
_BOUNDARY = re.compile(
    r"git commit|git push|\b\d+ passed\b|\b\d+ failed\b|\bREADY\b|TESTS-DONE|\bSTUCK\b|"
    r"make (ci|test|lint)\b"
)
# an observation line: "* 🟡 (2026-11-22 08:46Z) …", or with the time alone: "* 🟡 (08:46) …"
_BULLET = re.compile(r"^\* \S+ \((?:\d{4}-\d{2}-\d{2}[ T])?\d{2}:\d{2}Z?\)", re.M)
_TIME_ONLY_STAMP = re.compile(r"^(\* \S+ )\((\d{2}:\d{2})\)")
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")


# ---------------------------------------------------------------- Stop hook
def spawn(name: str, reason: str, transcript: str | None, stamp: str = "") -> None:
    """Start ``run`` as a detached process; the hook returns at once."""
    if not profile.feature("observation"):
        return
    d = common.session_dir(name)
    log = common.session_file("observer_log", name).open("a")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "run",
        name,
        reason,
        "--transcript",
        transcript or "",
        "--stamp",
        stamp,
    ]
    subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=log,
        start_new_session=True,
        close_fds=True,
        cwd=str(d),
    )
    log.close()


def on_stop(inp: dict) -> None:
    if inp.get("stop_hook_active") or not profile.feature("observation"):
        return
    name = common.session_name(inp)
    tp = str(inp.get("transcript_path") or "")
    if not tp or not Path(tp).is_file():
        return
    common.update_state(name, lambda d: d.update(last_transcript=tp))
    n = memory.measure_new(name, tp)
    if n // 4 >= OBSERVE_TOKENS and common.lock_free(name):
        spawn(name, "threshold", tp)
        return
    go = {"on": False}
    stamp = uuid.uuid4().hex[:12]

    def take(d: dict) -> None:
        # a change does not wait for the idle check. At most one paid pass per CHANGE_EVERY_S (many
        # change messages may come in a row); the flag stays until a worker has observed, so a
        # pass that did not run comes back.
        now = time.time()
        if d.get("change_pending") and now - float(d.get("change_last") or 0) >= (CHANGE_EVERY_S):
            d.update(change_last=now, last_stop=stamp)  # a sleeping idle worker: nothing left
            go["on"] = True

    common.update_state(name, take)
    if go["on"]:
        common.bump(name, change_triggers=1)
        spawn(name, "change", tp)
        return
    if n >= IDLE_MIN_CHARS:  # also when a threshold pass is due but the lock is busy
        stamp = uuid.uuid4().hex[:12]
        common.update_state(name, lambda d: d.update(last_stop=stamp))
        spawn(name, "idle", tp, stamp=stamp)


def wait_forced(name: str, timeout: float) -> bool:
    """Wait for PreCompact's forced observation before giving memory back after compaction.

    Waits on the ``forced_pending`` stamp (set by PreCompact, cleared by the worker as soon as
    the observations are written; reflection and indexing come after), not on the lock: a
    threshold worker holding the lock does not delay the session, and a forced worker that has
    not taken the lock yet is not missed. A stamp older than FORCED_STALE is ignored.
    """

    def pending() -> bool:
        t = common.read_state(name).get("forced_pending")
        return bool(t) and time.time() - float(t) < FORCED_STALE

    end = time.monotonic() + timeout
    while pending():
        if time.monotonic() >= end:
            return False
        time.sleep(0.25)
    return True


# ---------------------------------------------------------------- model call
def _instruction(fname: str) -> str:
    return (common.instruction_dir() / fname).read_text(encoding="utf-8")


# a paid API key / gateway in the session's environment would turn the observer's subscription
# call into a paid one; they never reach `claude -p`
_PAID_ENV = {
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
}


def call_model(
    system: str,
    prompt: str,
    kind: str,
    name: str,
    accept: Callable[[str], bool] = lambda _t: True,
    reason: str = "",
) -> str | None:
    claude = profile.setting("CLAUDE_BIN") or "claude"
    cmd = [
        claude,
        "-p",
        "--model",
        model(),
        "--tools",
        "",
        "--no-session-persistence",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--settings",
        '{"disableAllHooks":true}',
        "--output-format",
        "json",
        "--system-prompt",
        system,
    ]
    env = {k: v for k, v in os.environ.items() if k not in _PAID_ENV}
    for k in common.OBSERVER_VARS:
        env[k] = "1"
    cwd = Path(tempfile.gettempdir()) / "memlayer-observer"
    cwd.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    rec: dict = {
        "time": common.stamp(),
        "kind": kind,
        "model": model(),
        "input_chars": len(prompt),
    }
    if reason:
        rec["reason"] = reason
    text: str | None = None
    try:
        p = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            env=env,
            cwd=str(cwd),
            timeout=CALL_TIMEOUT,
        )
        out = json.loads(p.stdout or "{}")
        usage = out.get("usage") or {}
        rec.update(
            duration_ms=out.get("duration_ms") or int((time.monotonic() - t0) * 1000),
            input_tokens=(usage.get("input_tokens") or 0)
            + (usage.get("cache_read_input_tokens") or 0)
            + (usage.get("cache_creation_input_tokens") or 0),
            output_tokens=usage.get("output_tokens"),
            cost_usd=out.get("total_cost_usd"),
            exit_code=p.returncode,
        )
        if p.returncode == 0 and not out.get("is_error") and isinstance(out.get("result"), str):
            text = out["result"]
            if not accept(text):
                rec["error"] = "answer rejected (format)"
                text = None
        else:
            rec["error"] = common.mask(str(out.get("result") or p.stderr))[:300]
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        rec.update(
            duration_ms=int((time.monotonic() - t0) * 1000), error=common.mask(repr(e))[:300]
        )
    rec["ok"] = text is not None
    with common.session_file("usage", name).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def count(s: dict) -> None:  # machine-readable counters in state.json
        c = s.setdefault("counters", {})
        c[f"{kind}_calls"] = int(c.get(f"{kind}_calls", 0)) + 1
        if text is None:
            c[f"{kind}_errors"] = int(c.get(f"{kind}_errors", 0)) + 1
        c["model_ms"] = int(c.get("model_ms", 0)) + int(rec.get("duration_ms") or 0)
        c["model_input_tokens"] = int(c.get("model_input_tokens", 0)) + int(
            rec.get("input_tokens") or 0
        )
        c["model_output_tokens"] = int(c.get("model_output_tokens", 0)) + int(
            rec.get("output_tokens") or 0
        )
        if reason:  # the cost of each trigger apart
            pre = f"{kind}_{reason}"
            c[f"{pre}_calls"] = int(c.get(f"{pre}_calls", 0)) + 1
            c[f"{pre}_output_tokens"] = int(c.get(f"{pre}_output_tokens", 0)) + int(
                rec.get("output_tokens") or 0
            )
            c[f"{pre}_cost_micro_usd"] = int(c.get(f"{pre}_cost_micro_usd", 0)) + round(
                float(rec.get("cost_usd") or 0) * 1_000_000
            )

    common.update_state(name, count)
    return text


# ---------------------------------------------------------------- observation
def clean_observation(raw: str | None) -> str | None:
    """Keep the observation block (from the first ``Date:``) with full stamps; reject anything
    without bullets."""
    if not raw or not _BULLET.search(raw):
        return None
    i = raw.find("Date:")
    body = raw[i:] if i >= 0 else f"Date: {common.now_utc():%Y-%m-%d}\n" + raw
    for tag in common.TASK_TAGS:
        if body.count(f"<{tag}>") != body.count(f"</{tag}>"):  # unclosed: drop that tag's lines
            body = "\n".join(ln for ln in body.splitlines() if f"{tag}>" not in ln)
    return common.mask(full_stamps(body.strip()))


def full_stamps(body: str) -> str:
    """Every observation line gets one stamp form, ``(YYYY-MM-DD HH:MMZ)`` (UTC).

    A line stamped only ``(HH:MM)`` gets the date of the ``Date:`` heading above the line;
    ``2026-11-22T08:46`` and a missing ``Z`` are normalised. Sub-items stay as they are.
    """
    day = ""
    out: list[str] = []
    for ln in body.splitlines():
        if ln.startswith("Date:"):
            day = ln.split(":", 1)[1].strip()
        m = memory.STAMP_HEAD.match(ln)
        if m:
            ln = f"{m[1]}({m[2]} {m[3]}Z){ln[m.end() :]}"
        elif (old := _TIME_ONLY_STAMP.match(ln)) and _DAY.fullmatch(day):
            ln = f"{old[1]}({day} {old[2]}Z){ln[old.end() :]}"
        out.append(ln)
    return "\n".join(out)


def _tail(path: Path, chars: int) -> str:
    try:
        t = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    return t[-chars:]


def observe(name: str, transcript: str, reason: str) -> tuple[str, bool]:
    """Observe the oldest pending chunk; returns (result, whether more is pending)."""
    k = memory.transcript_slice(name, transcript, advance=False, max_chars=MAX_SLICE_CHARS)
    if not k.get("transcript"):
        return "nothing-new", False
    text = k["text"]
    if not text.strip():
        if k["end"] > k["start"]:
            memory.advance_to(name, transcript, k["end"])
        return "nothing-new", bool(k.get("more"))
    opath = common.session_file("observations", name)
    done = _last_observed_end(opath, transcript)
    if done is not None and done >= k["end"] and k["start"] < k["end"]:
        memory.advance_to(name, transcript, k["end"])  # written, but killed before the move
        return "nothing-new", bool(k.get("more"))
    prompt = (
        f"Today: {common.now_utc():%Y-%m-%d} (times are UTC). Session: {name}.\n\n"
        "## Previous observations, the last part (do NOT repeat these; write only what is new)\n"
        f"{_tail(opath, 3000) or '(none)'}\n\n"
        "## New conversation slice\n"
        f"{text}\n"
    )
    raw = call_model(
        _instruction("observer.md"),
        prompt,
        "observation",
        name,
        accept=lambda t: clean_observation(t) is not None,
        reason=reason,
    )
    obs = clean_observation(raw)
    if obs is None:
        _failed(name)
        return "invalid", False
    with opath.open("a", encoding="utf-8") as fh:
        fh.write(
            f"\n<!-- {common.record_mark('observation')} {common.stamp()} {reason}"
            f" {common.record_mark('b')} {k['start']}-{k['end']}"
            f" {common.record_mark('c')} {_conv_id(transcript)} -->\n{obs}\n"
        )
    memory.advance_to(name, transcript, k["end"])
    boundary = bool(_BOUNDARY.search(text))

    def f(d: dict) -> None:
        d["observe_failures"] = 0
        d["observe_wait_until"] = 0
        d["observations"] = int(d.get("observations", 0)) + 1
        d["tokens_since_reflection"] = int(d.get("tokens_since_reflection", 0)) + k["tokens"]
        d["last_observation"] = common.stamp()
        # a boundary long before the reflection minimum ("done, next" at 10K) is stale
        late = boundary and d["tokens_since_reflection"] >= REFLECT_MIN
        d["boundary"] = bool(d.get("boundary")) or late

    common.update_state(name, f)
    return "observed", bool(k.get("more"))


NONE_WORDS = ("none", "- none", "(none)")  # "nothing here"


def _conv_id(transcript: str) -> str:
    return Path(transcript).stem[:36] or "-"


_OBS_MARK = re.compile(r"<!-- observation .*? bytes (\d+)-(\d+) conversation (\S+) -->")


def _last_observed_end(opath: Path, transcript: str) -> int | None:
    """End offset of the newest observation block written for this conversation."""
    tail = _tail(opath, 20_000)
    ends = [int(m[2]) for m in _OBS_MARK.finditer(tail) if m[3] == _conv_id(transcript)]
    return ends[-1] if ends else None


def _failed(name: str) -> None:
    """Exponential wait after a failed/rejected observation (1, 2, 4 … min, at most an hour)."""

    def f(d: dict) -> None:
        n = int(d.get("observe_failures", 0)) + 1
        d["observe_failures"] = n
        d["observe_wait_until"] = time.time() + min(BACKOFF_MAX, BACKOFF_BASE * 2 ** (n - 1))

    common.update_state(name, f)


def reflection_due(st: dict) -> bool:
    y = int(st.get("tokens_since_reflection", 0))
    return y >= REFLECT_MAX or (y >= REFLECT_MIN and bool(st.get("boundary")))


_KNOWLEDGE = re.compile(r"^###\s+Durable knowledge candidates.*$", re.M | re.I)
_STATE_HEAD = re.compile(r"(?mi)^###[ \t]+Current state[ \t]*$")


def reflect(name: str) -> str:
    if not profile.feature("reflection"):
        return "off"
    opath = common.session_file("observations", name)
    rpath = common.session_file("reflections", name)
    st = common.read_state(name)
    try:
        obs_all = opath.read_text(encoding="utf-8")
    except OSError:
        return "no-observations"
    start = int(st.get("reflected_chars", 0))
    new_obs = obs_all[start:] if start <= len(obs_all) else obs_all
    prev = rpath.read_text(encoding="utf-8") if rpath.is_file() else "(none)"
    prompt = (
        f"Today: {common.now_utc():%Y-%m-%d}. Session: {name}.\n\n"
        f"## Previous reflection\n{prev[-16_000:]}\n\n"
        f"## New observations (since the previous reflection)\n{new_obs[-120_000:]}\n"
    )
    raw = call_model(_instruction("reflection.md"), prompt, "reflection", name)
    head = _STATE_HEAD.search(raw or "")
    if not raw or not head:
        return "invalid"
    body = common.mask(raw[head.start() :].strip())
    knowledge = ""
    m = _KNOWLEDGE.search(body)
    if m:
        knowledge = body[m.end() :].strip()
        body = body[: m.start()].rstrip()
    if rpath.is_file():
        arch = common.session_file("reflection_archive", name)
        arch.mkdir(exist_ok=True)
        (arch / f"{common.now_utc():%Y%m%dT%H%M%S}.md").write_text(prev, encoding="utf-8")
    tmp = rpath.with_name(rpath.name + ".tmp")
    tmp.write_text(
        f"<!-- {common.record_mark('reflection')} {common.stamp()} -->\n{body}\n", encoding="utf-8"
    )
    tmp.replace(rpath)
    if knowledge and knowledge.lower() not in NONE_WORDS:
        with common.session_file("knowledge", name).open("a", encoding="utf-8") as fh:
            fh.write(f"\n<!-- {common.stamp()} {name} -->\n{knowledge}\n")

    def f(s: dict) -> None:
        s.update(
            reflections=int(s.get("reflections", 0)) + 1,
            tokens_since_reflection=0,
            boundary=False,
            reflected_chars=len(obs_all),
            last_reflection=common.stamp(),
        )

    common.update_state(name, f)
    return "reflected"


# ---------------------------------------------------------------- worker
def run(
    name: str,
    reason: str,
    transcript: str | None,
    stamp: str = "",
    idle_seconds: float = IDLE_SECONDS,
) -> str:
    if not profile.feature("observation"):
        return "off"
    tp = transcript or memory.transcript_of(name) or ""
    flag = common.read_state(name).get("change_pending")
    if reason == "idle":
        time.sleep(idle_seconds)
        if common.read_state(name).get("last_stop") != stamp:
            return "new-turn"
    if reason != "forced" and time.time() < float(
        common.read_state(name).get("observe_wait_until") or 0
    ):
        return "backoff"  # no paid retry on every turn after a failure
    # a change message is not dropped because a threshold pass holds the lock: it waits too
    wait = FORCED_LOCK_WAIT if reason in ("forced", "change") else 0
    end = time.monotonic() + wait
    while True:
        with common.session_lock(name, blocking=False) as got:
            if got:
                result, observed = "nothing-new", False
                try:
                    for _ in range(MAX_CHUNKS):  # big backlog: oldest chunk first, nothing dropped
                        r, more = observe(name, tp, reason)
                        if r == "observed":
                            observed = True
                        elif r == "invalid":
                            result = r
                            break
                        if not more:
                            break
                finally:
                    if reason == "forced":  # the session after compaction waits only for this
                        common.update_state(name, lambda d: d.pop("forced_pending", None))
                if result != "invalid" and flag:  # observed up to now: the message is in

                    def clear(d: dict) -> None:
                        if d.get("change_pending") == flag:  # not a newer message's
                            d.pop("change_pending", None)

                    common.update_state(name, clear)
                if observed:
                    result = "observed"
                    if reflection_due(common.read_state(name)):
                        reflect(name)
                try:
                    memory.index_update(vector_budget_s=30.0)
                except Exception as e:  # noqa: BLE001 — the index is rebuilt later anyway
                    common.log_error("index", e)
                return result
        if time.monotonic() >= end:
            return "locked"
        time.sleep(1.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="observer", description="background observer and reflector of the memory layer"
    )
    sp = ap.add_subparsers(dest="k", required=True)
    c = sp.add_parser("run", help="observe the pending part of a session's conversation")
    c.add_argument("session", help="session name")
    c.add_argument(
        "reason", choices=["threshold", "idle", "forced", "change"], help="what started the run"
    )
    c.add_argument("--transcript", default="", help="path of the conversation file")
    c.add_argument("--stamp", default="", help="the stop stamp an idle run waits on")
    y = sp.add_parser("reflect", help="rewrite a session's reflection now")
    y.add_argument("session", help="session name")
    x = ap.parse_args(argv)
    if common.is_observer():
        return 0
    try:
        if x.k == "run":
            r = run(x.session, x.reason, x.transcript or None, stamp=x.stamp)
        else:
            with common.session_lock(x.session, blocking=True):
                r = reflect(x.session)
        print(f"{common.stamp()} {x.k} {getattr(x, 'reason', '')} → {r}", flush=True)
    except Exception as e:  # noqa: BLE001 — detached worker: log and exit
        common.log_error("observer", e)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
