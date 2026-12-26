"""Shared fixtures for the memory-layer tests.

Every test gets its own data directory, board file and progress directory through environment
variables, so nothing touches real data on the machine. The semantic search is replaced by a
deterministic bag-of-words embedder (no Ollama, no network).
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
# The tests run in two places: the memlayer repo itself (``<repo>/tests``, the package in
# ``<repo>/src/memlayer``), and a project the layer is installed in with ``install_tests``
# (``<project>/tools/memlayer/tests``, the package is the folder above). HOST is that project.
INSTALLED = TESTS_DIR.parent.parent.name == "tools" and (TESTS_DIR.parent / "__init__.py").is_file()
PACKAGE_DIR = TESTS_DIR.parent if INSTALLED else TESTS_DIR.parent / "src" / "memlayer"
HOST: Path | None = TESTS_DIR.parents[2] if INSTALLED else None

if "memlayer" not in sys.modules:
    if INSTALLED:  # the folder is the package whatever it is called; sys.path stays as it is
        import importlib.util

        _spec = importlib.util.spec_from_file_location(
            "memlayer", PACKAGE_DIR / "__init__.py", submodule_search_locations=[str(PACKAGE_DIR)]
        )
        _pkg = importlib.util.module_from_spec(_spec)
        sys.modules["memlayer"] = _pkg
        _spec.loader.exec_module(_pkg)
    elif str(PACKAGE_DIR.parent) not in sys.path:
        sys.path.insert(0, str(PACKAGE_DIR.parent))


# The profile of a test run (every project part on, a decision folder, no skills, the tests
# installed too), so the tests mean the same wherever they run
FULL_PROFILE_FILE = Path(__file__).resolve().parent / "fixtures" / "full-profile.json"
FULL_PROFILE: dict = json.loads(FULL_PROFILE_FILE.read_text(encoding="utf-8"))


_KEPT = ("MEMLAYER_CONFIG", "MEMLAYER_MODEL_CACHE")


def bare_environ() -> dict[str, str]:
    """The environment for a child process that is given its settings by the test itself: none
    of the ``MEMLAYER_*`` settings of the ``env`` fixture, only the profile and the model cache
    of the test run."""
    return {k: v for k, v in os.environ.items() if not k.startswith("MEMLAYER_") or k in _KEPT}


def fake_embed(texts: list[str], prefix: str, **_: object) -> list[list[float]]:
    """Hashing bag-of-words vectors: texts sharing words get a high cosine."""
    out = []
    for t in texts:
        v = [0.0] * 64
        for w in re.findall(r"\w+", t.lower()):
            if len(w) < 3 or w in {"search_query", "search_document"}:
                continue
            v[sum(map(ord, w)) % 64] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / n for x in v])
    return out


@pytest.fixture(autouse=True)
def _no_memlayer_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``MEMLAYER_*`` name leaking in from the session that runs the tests (``memory.py on``
    writes MEMLAYER_ENABLED) must not reach the real data."""
    import os

    for k in list(os.environ):
        if k.startswith("MEMLAYER_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("MEMLAYER_CONFIG", str(FULL_PROFILE_FILE))


@pytest.fixture(autouse=True)
def _no_real_embedding_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test meets the embedding runtime of the machine it runs on: a laptop with one running
    and a CI runner without one must give the same results. Its address is a closed port, and
    the model list a status view looks at is a stand-in that has the configured models (a test
    of a runtime that is down or lacks a model sets its own)."""
    from memlayer import memory, retrieval

    monkeypatch.setattr(memory, "OLLAMA_URL", "http://127.0.0.1:9/api/embed")
    monkeypatch.setattr(
        retrieval,
        "runtime_models",
        lambda timeout=1.0: [memory.embed_model(memory.MAIN), memory.embed_model(memory.DOCS)],
    )


@pytest.fixture(autouse=True)
def _own_model_cache(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    """No test reads the user's real model cache or meets a reranker helper they started: the
    cache (and the helper's state beside it) is a folder of this test's own."""
    monkeypatch.setenv("MEMLAYER_MODEL_CACHE", str(tmp_path_factory.mktemp("mc") / "models"))
    yield
    from memlayer import reranker

    reranker.stop()  # a helper a test started ends with the test


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    data = tmp_path / "data"
    monkeypatch.setenv("MEMLAYER_ENABLED", "1")
    monkeypatch.delenv("MEMLAYER_OBSERVER_PROCESS", raising=False)
    monkeypatch.setenv("MEMLAYER_DATA_DIR", str(data))
    monkeypatch.setenv("MEMLAYER_BOARD_FILE", str(tmp_path / "board.md"))
    monkeypatch.setenv("MEMLAYER_PROGRESS_DIR", str(tmp_path / "progress"))
    monkeypatch.setenv("MEMLAYER_NAMES_DIR", str(tmp_path / "names"))
    monkeypatch.setenv("MEMLAYER_DECISIONS_DIR", str(tmp_path / "decisions"))
    monkeypatch.setenv("MEMLAYER_TEAM_FILE", str(tmp_path / "knowledge.md"))
    monkeypatch.setenv("MEMLAYER_SESSION", "TEST")
    # a test run inside a claude --bg session must behave like a foreground one
    monkeypatch.delenv("CLAUDE_JOB_DIR", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
    from memlayer import memory

    monkeypatch.setattr(memory, "embed", fake_embed)
    yield tmp_path


def _line(**kw: object) -> str:
    return json.dumps(kw, ensure_ascii=False)


def user(text: str, ts: str = "2026-11-21T10:00:00Z", **kw: object) -> str:
    return _line(type="user", timestamp=ts, message={"role": "user", "content": text}, **kw)


def assistant(text: str, ts: str = "2026-11-21T10:01:00Z", **kw: object) -> str:
    content = [{"type": "text", "text": text}]
    return _line(
        type="assistant", timestamp=ts, message={"role": "assistant", "content": content}, **kw
    )


def tool_use(name: str, command: str, ts: str = "2026-11-21T10:02:00Z") -> str:
    content = [{"type": "tool_use", "name": name, "input": {"command": command}}]
    return _line(type="assistant", timestamp=ts, message={"role": "assistant", "content": content})


def tool_result(text: str, ts: str = "2026-11-21T10:03:00Z", error: bool = False) -> str:
    content = [{"type": "tool_result", "content": text, "is_error": error}]
    return _line(type="user", timestamp=ts, message={"role": "user", "content": content})


def write_transcript(path: Path, lines: list[str], append: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if append else "w", encoding="utf-8") as fh:
        for ln in lines:
            fh.write(ln + "\n")
    return path


@pytest.fixture
def fresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A new project: no profile file, no memlayer variable of the caller, a new data root."""
    keep = {"MEMLAYER_MODEL_CACHE"}  # the test's own model cache (``_own_model_cache``)
    for k in list(os.environ):
        if k in keep:
            continue
        if k.startswith("MEMLAYER_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("MEMLAYER_CONFIG", str(tmp_path / ".claude" / "memlayer.json"))
    monkeypatch.setenv("MEMLAYER_DATA_DIR", str(tmp_path / ".memlayer"))
    monkeypatch.setenv("MEMLAYER_ENABLED", "1")
    monkeypatch.setenv("MEMLAYER_EMBED", "off")
    monkeypatch.delenv("CLAUDE_JOB_DIR", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
    (tmp_path / ".claude").mkdir()
    return tmp_path
