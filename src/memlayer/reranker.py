"""The cross-encoder of the Advanced profile: BAAI/bge-reranker-v2-m3 run locally by llama.cpp's
``llama-server`` (its rerank endpoint), as a helper process on the loopback interface.

A real cross-encoder or nothing: when the runtime, the model file or the helper is not there, a
caller gets ``None`` and a reason, and ranks by RRF. Embedding similarity is never passed off as
this. Standard library only; the runtime and the model are the person's to install (``plan()``
says what would be downloaded, from where, how big, under which licence) and live per user, not
per project: projects share the model file, never their memory. The helper keeps no log and no
copy of what it scores.

    python3 reranker.py status | plan | download --yes | probe | stop
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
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

from . import profile  # noqa: E402

# The model file: a community GGUF conversion of BAAI/bge-reranker-v2-m3, pinned by commit and
# hash. Nothing is downloaded without the person's yes.
MODEL = {
    "name": "BAAI/bge-reranker-v2-m3",
    "repo": "gpustack/bge-reranker-v2-m3-GGUF",
    "revision": "3093af03b1a635e67b084b1d8c03c5f5e020fd05",
    "file": "bge-reranker-v2-m3-Q8_0.gguf",
    "size": 635_676_416,
    "sha256": "a43c7c9b11a4c1517e5bf95151960e1621d1b72f7a493364b01e386cf1aaa1d3",
    "licence": "Apache-2.0 (model: BAAI; GGUF conversion: gpustack, a third party)",
    "quantisation": "Q8_0",
}
RUNTIME = (
    "llama-server"  # llama.cpp (MIT); installed by the person, e.g. ``brew install llama.cpp``
)
QUERY_CHARS = 400  # a pair must fit the helper's batch: both texts are cut here, always the same
PASSAGE_CHARS = 1200
BATCH_TOKENS = 2048  # a pair of QUERY_CHARS + PASSAGE_CHARS fits even at one token a char
IDLE_SECONDS = 600  # the helper stops itself after this long without a query
START_SECONDS = 60  # how long a starting helper may take before it counts as failed
RETRY_SECONDS = 300  # after a failure the helper is not started again for this long
# states a caller can show; only READY means cross-encoder scores are coming
READY = "ready"
RUNTIME_MISSING = "runtime missing"
MODEL_MISSING = "model missing"
MODEL_WRONG = "model file does not match the pinned size or checksum"
WARMING = "reranker is starting"
STOPPED = "reranker is not running (it starts with the first Advanced search)"
FAILED = "reranker failed to start"
TIMED_OUT = "reranker timed out"
ERROR = "reranker error"


# ---------------------------------------------------------------- where things are (per user)
def cache_dir() -> Path:
    """The user's model cache, shared by their projects: a setting, else the platform's place."""
    v = profile.setting("MODEL_CACHE")
    if v:
        return Path(v).expanduser()
    home = Path.home()
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "memlayer" / "models"
    return Path(os.environ.get("XDG_CACHE_HOME") or home / ".cache") / "memlayer" / "models"


def model_path() -> Path:
    v = profile.setting("RERANKER_MODEL")
    if v:
        return Path(v).expanduser()
    return cache_dir() / MODEL["repo"].replace("/", "--") / MODEL["revision"] / MODEL["file"]


def run_dir(create: bool = True) -> Path:
    """Where the helper's own state is (its port and pid): next to the cache, user only."""
    d = cache_dir().parent / "run"
    if create:
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
    return d


def runtime_path() -> str:
    """The ``llama-server`` to run: a setting, else the one on PATH or where Homebrew puts it."""
    v = profile.setting("RERANKER_BIN")
    if v:
        return v if Path(v).expanduser().is_file() else ""
    found = shutil.which(RUNTIME)
    if found:
        return found
    for p in ("/opt/homebrew/bin", "/usr/local/bin"):
        if (Path(p) / RUNTIME).is_file():
            return str(Path(p) / RUNTIME)
    return ""


# ---------------------------------------------------------------- the model file
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def custom_model() -> bool:
    """The model file is one the person named (MEMLAYER_RERANKER_MODEL), not the pinned one:
    Memlayer checks that it is a GGUF file and nothing else about it."""
    return bool(profile.setting("RERANKER_MODEL"))


NOT_CHECKED = "model file not checked yet (memory.py reranker status checks it)"


def model_state(readonly: bool = False) -> str:
    """READY, MODEL_MISSING or MODEL_WRONG. The checksum is computed once and remembered beside
    the file with its size and time; a file that changed since is checked again. ``readonly``:
    nothing is computed or written — a file of the right size with no note is NOT_CHECKED."""
    p = model_path()
    try:
        st = p.stat()
    except OSError:
        return MODEL_MISSING
    if custom_model():  # a file the person named is theirs to vouch for, if it is a model file
        try:
            with p.open("rb") as fh:
                return READY if fh.read(4) == b"GGUF" else MODEL_WRONG
        except OSError:
            return MODEL_MISSING
    if st.st_size != MODEL["size"]:
        return MODEL_WRONG
    note = p.with_name(p.name + ".verified.json")
    seen: dict = {}
    with contextlib.suppress(OSError, ValueError):
        seen = json.loads(note.read_text(encoding="utf-8"))
    if seen.get("size") == st.st_size and seen.get("mtime_ns") == st.st_mtime_ns:
        return READY if seen.get("sha256") == MODEL["sha256"] else MODEL_WRONG
    if readonly:
        return NOT_CHECKED
    digest = _sha256(p)
    with contextlib.suppress(OSError):
        note.write_text(
            json.dumps(
                {
                    "repo": MODEL["repo"],
                    "revision": MODEL["revision"],
                    "file": MODEL["file"],
                    "size": st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                    "sha256": digest,
                    "licence": MODEL["licence"],
                    "verified": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            ),
            encoding="utf-8",
        )
    return READY if digest == MODEL["sha256"] else MODEL_WRONG


def url() -> str:
    return f"https://huggingface.co/{MODEL['repo']}/resolve/{MODEL['revision']}/{MODEL['file']}"


def plan() -> dict:
    """What a download would do, for the person to say yes or no to."""
    return {
        "model": MODEL["name"],
        "source": url(),
        "repo": MODEL["repo"],
        "revision": MODEL["revision"],
        "file": MODEL["file"],
        "size_bytes": MODEL["size"],
        "sha256": MODEL["sha256"],
        "licence": MODEL["licence"],
        "destination": str(model_path()),
        "runtime": f"{RUNTIME} (llama.cpp, MIT) — not installed by this layer",
        "sends": "nothing but the request for this public file",
    }


def download(yes: bool = False, progress=None) -> str:  # noqa: ANN001 — a callable(bytes done)
    """Fetch the pinned model file into the user's cache (resumable), verify size and checksum,
    then put it in place. Only with ``yes``: the person has seen ``plan()``. Returns a state."""
    if model_state() == READY:
        return READY
    if not yes:
        raise PermissionError("the download needs the person's yes (see plan())")
    dest = model_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dest.parent).free
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.is_file() else 0
    if free < MODEL["size"] - have + (64 << 20):
        raise OSError(f"not enough free space for {MODEL['file']} ({free} bytes free)")
    if have < MODEL["size"]:
        req = urllib.request.Request(url(), headers={"Range": f"bytes={have}-"} if have else {})  # noqa: S310
        with urllib.request.urlopen(req, timeout=60) as r, part.open("ab" if have else "wb") as fh:  # noqa: S310
            if have and r.status != 206:  # the server sent the whole file: start over
                fh.seek(0)
                fh.truncate()
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                if progress:
                    progress(fh.tell())
    if part.stat().st_size != MODEL["size"] or _sha256(part) != MODEL["sha256"]:
        part.unlink(missing_ok=True)  # never left to be mistaken for the model
        return MODEL_WRONG
    part.replace(dest)
    return model_state()


# ---------------------------------------------------------------- the helper process
def _state_file(create: bool = True) -> Path:
    return run_dir(create) / "reranker.json"


def _read_state() -> dict:
    try:
        d = json.loads(_state_file(create=False).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


_started: list[subprocess.Popen] = []  # supervisors this process started (to reap them)
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # loopback: never a proxy
LOCK_WAIT_S = 15.0  # a new supervisor waits this long for the one before it to let go


STOP_MARK = "reranker.stop-asked"


def _stop_asked() -> bool:
    """A stop asked of a supervisor that had no record yet; read once (it is taken away). A
    mark older than a start can take is ignored."""
    mark = run_dir(create=False) / STOP_MARK
    try:
        fresh = time.time() - mark.stat().st_mtime < START_SECONDS
    except OSError:
        return False
    mark.unlink(missing_ok=True)
    return fresh


def _lock_file(create: bool = True) -> Path:
    return run_dir(create) / "reranker.lock"


def _take_lock(wait_s: float = 0.0) -> int | None:
    """The supervisor's lock, held for its whole life: a file descriptor, or None when another
    supervisor holds it. The lock goes with the process however it ends, so "is one running"
    never depends on a pid that may by now belong to something else."""
    try:
        fd = os.open(_lock_file(), os.O_RDWR | os.O_CREAT, 0o600)
    except OSError:
        return None
    deadline = time.monotonic() + max(0.0, wait_s)
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except OSError:
            if time.monotonic() >= deadline:
                os.close(fd)
                return None
            time.sleep(0.1)


def _supervisor_alive() -> bool:
    for p in _started:
        p.poll()  # reap an ended child of ours
    if not _lock_file(create=False).is_file():
        return False
    fd = _take_lock()
    if fd is None:
        return True
    os.close(fd)  # closing lets go of it
    return False


def _command_of(pid: object) -> str:
    """The command line of ``pid`` ("" when there is no such process or it cannot be read)."""
    try:
        r = subprocess.run(  # noqa: S603
            ["/bin/ps", "-o", "command=", "-p", str(int(pid))],  # type: ignore[call-overload]
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip()


def _clear_stale(st: dict) -> None:
    """A record whose supervisor is gone (killed, crash, reboot). Its llama-server may have
    outlived it: that one is stopped only when the process with the recorded pid is provably
    it (reranking, our model file, our port). Then the record goes."""
    child, port, model = st.get("pid"), st.get("port"), str(st.get("model") or "")
    if child and port and model:
        cmd = _command_of(child)
        if "--reranking" in cmd and model in cmd and f"--port {port}" in cmd:
            with contextlib.suppress(OSError, ValueError, TypeError):
                os.kill(int(child), signal.SIGTERM)
    if _read_state().get("supervisor") == st.get("supervisor"):
        _state_file(create=False).unlink(missing_ok=True)


def _healthy(port: object, timeout: float = 0.5) -> bool:
    try:
        with _LOCAL.open(f"http://127.0.0.1:{int(port)}/health", timeout=timeout) as r:  # type: ignore[call-overload]
            return r.status == 200
    except (OSError, ValueError, TypeError, http.client.HTTPException):
        return False


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def state(readonly: bool = False) -> tuple[str, dict]:
    """(state, the helper's record). READY only when the runtime and the verified model are
    there and a running helper answers its health check. ``readonly``: looks only — no
    checksum is computed, no file or folder is written."""
    if not runtime_path():
        return RUNTIME_MISSING, {}
    ms = model_state(readonly)
    if ms != READY:
        return ms, {}
    st = _read_state()
    if st.get("failed_at"):  # it could not start: not tried again before RETRY_SECONDS
        if time.time() - float(st["failed_at"]) < RETRY_SECONDS:
            return FAILED, st
        return STOPPED, {}
    alive = _supervisor_alive()
    if not alive:
        if st and not readonly:
            _clear_stale(st)
        return STOPPED, {}  # the next ``ensure`` starts it
    if st.get("model") != str(model_path()):
        if st and not readonly:
            stop()  # it serves another model file: the next one waits for its lock
        return STOPPED, {}
    if _healthy(st.get("port")):
        return READY, st
    if time.time() - float(st.get("started", 0)) > START_SECONDS:
        return FAILED, st
    return WARMING, st


def ensure(wait_s: float = 0.0) -> tuple[int | None, str]:
    """The helper's port when it is ready within ``wait_s``; else None and why. Starts the helper
    (detached) when nothing is running and nothing failed lately."""
    deadline = time.monotonic() + max(0.0, wait_s)
    while True:
        s, st = state()
        if s == READY:
            return int(st["port"]), ""
        if s not in (WARMING, STOPPED):
            return None, s
        if s == STOPPED:
            _spawn()
        if time.monotonic() >= deadline:
            return None, WARMING
        time.sleep(0.2)


def _being_started() -> bool:
    """A supervisor was launched a moment ago (the launcher's own sign) and may hold no lock
    and have no record yet."""
    try:
        return time.time() - (run_dir(create=False) / "reranker.starting").stat().st_mtime < (
            START_SECONDS
        )
    except OSError:
        return False


def _spawn() -> None:
    """Start the supervisor detached: it runs llama-server, stops it after IDLE_SECONDS without
    a query, and takes its record away on the way out."""
    lock = run_dir() / "reranker.starting"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
    except FileExistsError:
        with contextlib.suppress(OSError):
            if time.time() - lock.stat().st_mtime < START_SECONDS:
                return  # someone else is starting it
            lock.unlink()
        return
    (run_dir() / STOP_MARK).unlink(missing_ok=True)  # a stop asked before this start is not its
    cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "serve"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE")}
    p = subprocess.Popen(  # noqa: S603
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
        cwd=str(run_dir()),
        env=env,
    )
    _started.append(p)


def serve() -> int:
    """The supervisor (``reranker.py serve``): one llama-server child on a free loopback port."""
    lock = run_dir() / "reranker.starting"
    binary, model = runtime_path(), model_path()
    held = _take_lock(LOCK_WAIT_S)
    if held is None:  # another supervisor is running: this one has nothing to do
        lock.unlink(missing_ok=True)
        return 0
    if _stop_asked():  # a stop that arrived while this one was starting
        lock.unlink(missing_ok=True)
        return 0
    record = {"supervisor": os.getpid(), "model": str(model), "started": time.time()}
    if not binary or model_state() != READY:
        _state_file().write_text(json.dumps({**record, "failed_at": time.time()}))
        lock.unlink(missing_ok=True)
        return 1
    port = _free_port()
    cmd = [
        binary, "--model", str(model), "--reranking", "--host", "127.0.0.1", "--port", str(port),
        "--batch-size", str(BATCH_TOKENS), "--ubatch-size", str(BATCH_TOKENS),
        "--ctx-size", str(BATCH_TOKENS * 4), "--parallel", "4", "--offline", "--no-webui",
        "--log-disable",
    ]  # fmt: skip
    child = subprocess.Popen(  # noqa: S603
        cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    record.update(port=port, pid=child.pid, runtime=binary)
    tmp = _state_file().with_name(f"reranker.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record), encoding="utf-8")
    tmp.replace(_state_file())
    lock.unlink(missing_ok=True)
    used = run_dir() / "reranker.used"
    used.touch()

    asked = []  # we asked the child to stop: its exit code is then not a failure

    def stop(*_: object) -> None:
        asked.append(True)
        with contextlib.suppress(OSError):
            child.terminate()

    signal.signal(signal.SIGTERM, stop)
    failed = False
    sick = 0  # health checks failed in a row (one slow answer under load is not a failure)
    try:
        while child.poll() is None:
            time.sleep(2.0)
            try:
                idle = time.time() - used.stat().st_mtime
            except OSError:
                idle = IDLE_SECONDS + 1
            mine = _read_state().get("supervisor") == os.getpid()
            if idle > IDLE_SECONDS or not mine or _stop_asked():
                stop()
                break
            sick = 0 if _healthy(port) else sick + 1
            if sick >= 3 and time.time() - record["started"] > START_SECONDS:
                failed = True
                stop()
                break
        failed = failed or (not asked and child.poll() not in (None, 0))
    finally:
        stop()
        with contextlib.suppress(subprocess.TimeoutExpired):
            child.wait(timeout=10)
        if child.poll() is None:
            child.kill()
        if _read_state().get("supervisor") == os.getpid():
            if failed:
                _state_file().write_text(json.dumps({**record, "failed_at": time.time()}))
            else:
                _state_file().unlink(missing_ok=True)
    return 1 if failed else 0


def stop() -> bool:
    """Stop the helper this user started (its supervisor ends the child)."""
    st = _read_state()
    if not _supervisor_alive():
        if _being_started():  # launched a moment ago and holding nothing yet: leave it word
            with contextlib.suppress(OSError):
                (run_dir() / STOP_MARK).touch()
            return True
        if st:
            _clear_stale(st)
        return False
    pid = st.get("supervisor")
    cmd = _command_of(pid)
    if Path(__file__).name not in cmd or not cmd.rstrip().endswith("serve"):
        # the lock is held but there is no provable pid (a supervisor still starting has
        # written no record yet): no signal; a mark it reads before and while it serves
        with contextlib.suppress(OSError):
            (run_dir() / STOP_MARK).touch()
        return True
    with contextlib.suppress(OSError):
        os.kill(int(pid), signal.SIGTERM)  # type: ignore[call-overload]
    return True


# ---------------------------------------------------------------- scoring
def score(
    query: str, passages: list[str], budget_s: float = 3.0, wait_s: float = 0.0
) -> tuple[list[float] | None, str]:
    """Cross-encoder relevance of every passage to ``query`` (higher is more relevant), in the
    passages' order; or None and the reason. All of them or none: a partial answer is no answer."""
    if not passages:
        return [], ""
    port, why = ensure(wait_s)  # waiting for a starting helper has its own limit …
    if port is None:
        return None, why
    left = budget_s  # … and the scoring budget starts when there is a helper to ask
    if left <= 0.05:
        return None, TIMED_OUT
    body = {
        "query": query[:QUERY_CHARS],
        "documents": [p[:PASSAGE_CHARS] for p in passages],
        "top_n": len(passages),
    }
    req = urllib.request.Request(  # noqa: S310 — loopback only
        f"http://127.0.0.1:{port}/v1/rerank",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with _LOCAL.open(req, timeout=left) as r:
            data = json.loads(r.read())
    except (TimeoutError, socket.timeout):
        return None, TIMED_OUT
    except urllib.error.URLError as e:
        timed = isinstance(getattr(e, "reason", None), (TimeoutError, socket.timeout))
        return None, TIMED_OUT if timed else f"{ERROR}: {type(e).__name__}"
    except (OSError, ValueError, http.client.HTTPException) as e:  # e.g. it died mid-answer
        return None, f"{ERROR}: {type(e).__name__}"
    with contextlib.suppress(OSError):
        (run_dir() / "reranker.used").touch()
    out: list[float | None] = [None] * len(passages)
    try:
        for row in data["results"]:
            out[int(row["index"])] = float(row["relevance_score"])
    except (KeyError, TypeError, ValueError, IndexError):
        return None, f"{ERROR}: unexpected answer"
    if any(v is None or v != v for v in out):  # a missing or NaN score: no partial ranking
        return None, f"{ERROR}: incomplete answer"
    return [float(v) for v in out], ""  # type: ignore[arg-type]


PROBE = (
    "How long is the refund period?",
    "The refund period for online orders is 14 days from delivery.",
    "The cafeteria menu changes every Monday and lists two soups.",
)


def probe(wait_s: float = START_SECONDS) -> tuple[bool, str]:
    """A real scoring call on a fixed pair: ready means the relevant passage scores higher."""
    scores, why = score(PROBE[0], [PROBE[1], PROBE[2]], budget_s=20.0, wait_s=wait_s)
    if scores is None:
        return False, why
    if not scores[0] > scores[1]:
        return False, f"probe failed (scores {scores[0]:.4f} / {scores[1]:.4f})"
    return True, f"relevant {scores[0]:.4f} > irrelevant {scores[1]:.4f}"


def report(readonly: bool = False) -> dict:
    s, st = state(readonly)
    binary = runtime_path()
    custom = custom_model()
    return {
        "state": s,
        "ready": s == READY,
        "model": model_path().name if custom else MODEL["name"],
        "artefact": (
            "a file named by MEMLAYER_RERANKER_MODEL (a GGUF file; not otherwise checked)"
            if custom
            else f"{MODEL['repo']}@{MODEL['revision'][:12]} {MODEL['file']}"
        ),
        "custom_model": custom,
        "model_file": str(model_path()),
        "model_state": model_state(readonly) if binary else "not checked (runtime missing)",
        "runtime": binary or f"{RUNTIME} not found",
        "helper_port": st.get("port"),
    }


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "status"
    if cmd == "serve":
        return serve()
    if cmd == "plan":
        print(json.dumps(plan(), indent=1))
        return 0
    if cmd == "download":
        if "--yes" not in args:
            print(json.dumps(plan(), indent=1))
            print("Nothing was downloaded. Run again with --yes to fetch this file.")
            return 1
        print(download(yes=True))
        return 0
    if cmd == "probe":
        ok, why = probe()
        print(("ready: " if ok else "not ready: ") + why)
        return 0 if ok else 1
    if cmd == "stop":
        print("stopping" if stop() else "not running")
        return 0
    print(json.dumps(report(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
