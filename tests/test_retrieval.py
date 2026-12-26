"""Retrieval profiles: what each one asks of the machine, what is shown, and when it falls back.

The cross-encoder here is a stand-in process speaking llama-server's rerank endpoint
(tests/fixtures/fake_llama_server.py): the helper's whole life is real, the scores are not.
The real model is exercised in test_reranker_real.py, where it is installed."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from conftest import fake_embed

from memlayer import common, context, features, memory, profile, reranker, retrieval

FAKE = Path(__file__).resolve().parent / "fixtures" / "fake_llama_server.py"


def _records(n: int = 6) -> None:
    """Observations of one session. Record k says ``shared`` and its own word; record 3 also
    carries the words the cross-encoder stand-in counts."""
    lines = ["Date: 2026-12-20"]
    for k in range(n):
        extra = " timeout thirty seconds billing" if k == 3 else ""
        lines.append(f"* 🔴 (10:{k:02d}) shared config entry number{k} service{k}{extra}")
    f = common.session_file("observations", "QA")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def proj(fresh: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A new project with a working embedding stand-in."""
    monkeypatch.delenv("MEMLAYER_EMBED")
    monkeypatch.setenv("MEMLAYER_ONE_PER_FILE", "")
    monkeypatch.setattr(memory, "embed", fake_embed)
    return fresh


@pytest.fixture
def fake_reranker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The stand-in as the runtime, a file of ours as the model; returns its call log."""
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    log = tmp_path / "rerank.log"
    monkeypatch.setenv("MEMLAYER_RERANKER_BIN", str(FAKE))
    monkeypatch.setenv("MEMLAYER_RERANKER_MODEL", str(model))
    monkeypatch.setenv("FAKE_RERANK_LOG", str(log))
    return log


def _calls(log: Path) -> list[dict]:
    if not log.is_file():
        return []
    return [json.loads(ln) for ln in log.read_text().splitlines()]


def test_the_stand_in_answers_without_a_reverse_name_lookup(tmp_path: Path) -> None:
    """A loopback server never asks the name of 127.0.0.1: on some macOS Pythons that lookup
    goes to mDNS and hangs, and the stand-in then never answers its health check."""
    import socket
    import subprocess
    import sys
    import urllib.request

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    hang = (
        "import socket, sys, time, runpy\n"
        "def _hang(*a, **k):\n"
        "    time.sleep(60)\n"
        "socket.gethostbyaddr = _hang\n"
        "socket.getfqdn = _hang\n"
        f"sys.argv = [{str(FAKE)!r}, '--host', '127.0.0.1', '--port', '{port}']\n"
        f"runpy.run_path({str(FAKE)!r}, run_name='__main__')\n"
    )
    p = subprocess.Popen([sys.executable, "-I", "-c", hang], cwd=tmp_path)  # noqa: S603
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        ok = False
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not ok:
            try:
                with opener.open(f"http://127.0.0.1:{port}/health", timeout=0.5) as r:
                    ok = r.status == 200
            except OSError:
                time.sleep(0.1)
        assert ok, "the stand-in did not answer while the name lookup hangs"
    finally:
        p.kill()
        p.wait(timeout=10)


# ---------------------------------------------------------------- the preference
def test_standard_is_the_default_and_the_three_are_told_apart(proj: Path) -> None:
    assert retrieval.preferred() == ("standard", "default")
    assert profile.DEFAULTS["retrieval_profile"] == "standard"
    st = retrieval.status()
    assert (st["preferred"], st["active"], st["fallback_reason"]) == ("standard", "standard", "")
    assert st["automatic_recall"] is True and st["rerank_mode"] is None


def test_the_profile_file_and_the_environment_choose(
    proj: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st = features.set_retrieval_profile("lite")
    assert st["preferred"] == "lite" and st["preferred_source"] == "profile"
    cfg = json.loads((proj / ".claude" / "memlayer.json").read_text())
    assert cfg == {"retrieval_profile": "lite", "version": 2}
    monkeypatch.setenv("MEMLAYER_RETRIEVAL_PROFILE", "advanced")
    assert retrieval.preferred() == ("advanced", "environment")
    monkeypatch.setenv("MEMLAYER_RETRIEVAL_PROFILE", "the-best")  # names no profile: no choice
    assert retrieval.preferred() == ("lite", "profile")
    monkeypatch.delenv("MEMLAYER_RETRIEVAL_PROFILE")
    features.set_retrieval_profile(None)
    assert retrieval.preferred() == ("standard", "default")
    assert "retrieval_profile" not in json.loads((proj / ".claude" / "memlayer.json").read_text())
    with pytest.raises(features.Refused, match="unknown profile"):
        features.set_retrieval_profile("turbo")


def test_choosing_a_profile_keeps_the_other_keys_and_the_records(proj: Path) -> None:
    cfg = proj / ".claude" / "memlayer.json"
    cfg.write_text(json.dumps({"version": 2, "reflection": False, "ours": [1]}))
    _records()
    assert memory.search("number2", n=3)
    db = common.data_dir() / "memory.db"
    before = db.stat().st_size
    features.set_retrieval_profile("lite")
    assert json.loads(cfg.read_text()) == {
        "version": 2,
        "reflection": False,
        "ours": [1],
        "retrieval_profile": "lite",
    }
    assert db.stat().st_size == before  # nothing re-indexed, nothing dropped
    assert not profile.feature("reflection")  # a profile is not a feature switch


# ---------------------------------------------------------------- lite
def test_lite_asks_no_embedding_model_and_still_searches(
    proj: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    features.set_retrieval_profile("lite")
    asked: list[int] = []

    def counting(texts, prefix, **kw):  # noqa: ANN001, ANN003, ANN202
        asked.append(len(texts))
        return fake_embed(texts, prefix)

    monkeypatch.setattr(memory, "embed", counting)
    monkeypatch.setattr(
        reranker, "score", lambda *a, **k: pytest.fail("Lite must not reach the reranker")
    )
    _records()
    res = memory.search("number4", n=3)
    assert res and "number4" in res[0]["text"]
    assert res[0]["lists"] <= {"words", "parts"} and res[0]["cosine"] == 0.0
    assert asked == []  # neither for the query nor for the index
    assert retrieval.last["active"] == "lite" and retrieval.last["ranked_by"] == "rrf"
    st = retrieval.status()
    assert st["automatic_recall"] is False and st["embedding"]["used"] is False


@pytest.mark.parametrize(
    ("query", "word"),
    [
        ("kararlarımızdan", "kararlar"),  # a suffixed Turkish word finds its stem's record
        ("ŞEMAYA", "şemaya"),  # capitals and diacritics
        ("semaya", "şemaya"),
        ("ab", "ab"),  # shorter than a trigram: the word list alone answers
        ("ERR_4012", "ERR_4012"),  # an error code
        ("get_user_by_id", "get_user_by_id"),  # a code identifier
        ("user_by", "get_user_by_id"),  # … and a part of one
        ("öğrenci", "öğrencilerin"),
    ],
)
def test_lite_turkish_short_and_code_queries(proj: Path, query: str, word: str) -> None:
    features.set_retrieval_profile("lite")
    f = common.session_file("observations", "QA")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(
        "Date: 2026-12-20\n"
        "* 🔴 (10:00) Kararlar şemaya işlendi\n"
        "* 🔴 (10:01) ab testi kapatıldı\n"
        "* 🔴 (10:02) ödeme servisi ERR_4012 döndü\n"
        "* 🔴 (10:03) get_user_by_id çağrısı önbelleğe alındı\n"
        "* 🔴 (10:04) öğrencilerin listesi dışa aktarıldı\n"
        "* 🔴 (10:05) ilgisiz başka bir satır\n",
        encoding="utf-8",
    )
    res = memory.search(query, n=3)
    assert res, query
    assert memory.fold(word) in memory.fold(res[0]["text"]), (query, res[0]["text"])


def test_lite_gives_no_automatic_recall_but_the_rest_of_the_hooks_work(
    proj: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a model the confidence filters are not skipped: no recall at all. What does not
    need a model (the start context) still comes."""
    _records()
    q = "shared config entry number3 service3 timeout thirty seconds billing"
    assert context.recall(q, "DEV") != ""  # Standard: the same question recalls
    features.set_retrieval_profile("lite")
    assert context.recall(q, "DEV") == ""
    monkeypatch.setenv("MEMLAYER_SESSION", "QA")
    assert "number3" in context.start_context({"session_id": "11111111-aaaa"}, "resume")


# ---------------------------------------------------------------- standard
def test_standard_fuses_word_part_and_meaning_lists(proj: Path) -> None:
    _records()
    res = memory.search("shared config entry number2 service2", n=3)
    assert res[0]["lists"] == {"words", "parts", "meaning"} and "number2" in res[0]["text"]
    assert retrieval.last == {
        "ranked_by": "rrf",
        "reason": "",
        "ms": 0,
        "candidates": 0,
        "fallback": False,
        "preferred": "standard",
        "active": "standard",
        "fallback_reason": "",
    }


def test_standard_falls_to_lite_while_embedding_is_down_and_comes_back(
    proj: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _records()
    common.private_data_dir()
    mark = common.data_file("embed_down")
    mark.touch()
    st = retrieval.status()
    assert (st["preferred"], st["active"]) == ("standard", "lite")
    assert "not answering" in st["fallback_reason"] and "tried again in" in st["fallback_reason"]
    assert st["embedding"]["ok"] is False and st["automatic_recall"] is False
    assert retrieval.preferred() == ("standard", "default")  # a failure rewrites no preference
    assert not (proj / ".claude" / "memlayer.json").exists()
    old = time.time() - memory.OLLAMA_DOWN_SECONDS - 5
    os.utime(mark, (old, old))  # the mark expired: the next call tries the model again
    assert retrieval.active() == ("standard", "")


def test_a_missing_embedding_model_is_named_with_its_install_command(proj: Path) -> None:
    common.private_data_dir()
    memory._mark_missing("bge-m3")
    act, why = retrieval.active()
    assert act == "lite" and "ollama pull bge-m3" in why


def test_embedding_turned_off_by_the_person_stays_off(
    proj: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_EMBED", "off")
    features.set_retrieval_profile("advanced")
    monkeypatch.setattr(
        reranker, "score", lambda *a, **k: pytest.fail("no reranking without meaning search")
    )
    _records()
    assert memory.search("number1", n=2)
    assert retrieval.last["active"] == "lite"
    assert "turned off by the person" in retrieval.last["fallback_reason"]
    assert retrieval.preferred()[0] == "advanced"


def test_a_persons_own_model_name_is_kept(proj: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMLAYER_EMBED_MODEL", "nomic-embed-text")
    for name in ("lite", "standard", "advanced"):
        st = features.set_retrieval_profile(name)
        assert st["embedding"]["model"] == "nomic-embed-text"


# ---------------------------------------------------------------- advanced
def test_advanced_without_a_runtime_runs_as_standard_and_says_why(
    proj: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_RERANKER_BIN", str(proj / "missing" / "llama-server"))
    features.set_retrieval_profile("advanced")
    _records()
    res = memory.search("shared config", n=3)
    assert res
    last = retrieval.last
    assert (last["preferred"], last["active"], last["ranked_by"]) == ("advanced", "standard", "rrf")
    assert last["fallback"] is True and "runtime missing" in last["fallback_reason"]
    st = retrieval.status()
    assert st["reranker"]["ready"] is False and st["reranker"]["state"] == "runtime missing"
    text = features._profile_text(st)
    assert "Preferred profile  advanced" in text and "Active profile     standard" in text
    assert "ready" not in text.split("Reranker")[1].splitlines()[0]  # never shown as ready


def test_advanced_without_the_model_file_runs_as_standard(
    proj: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_RERANKER_BIN", str(FAKE))
    features.set_retrieval_profile("advanced")
    assert retrieval.active() == ("standard", "reranker not ready: model missing")
    assert not list(reranker.run_dir().glob("reranker.json"))  # nothing was started


def test_advanced_reranks_rrfs_first_fifteen_and_keeps_the_limit(
    proj: Path, fake_reranker: Path
) -> None:
    features.set_retrieval_profile("advanced")
    _records(24)
    q = "shared config entry timeout thirty seconds billing"
    plain = [r["id"] for r in memory.search(q, n=5)]  # helper not up yet: rank fusion order
    assert retrieval.last["ranked_by"] == "rrf" and retrieval.last["fallback"] is True
    assert retrieval.last["active"] == "standard"
    res = memory.search(q, n=5, rerank_wait_s=20)
    last = retrieval.last
    assert last["ranked_by"] == "cross-encoder" and last["active"] == "advanced"
    assert last["candidates"] == retrieval.RERANK_TOP == 15 and last["fallback_reason"] == ""
    assert len(res) == 5  # the limit asked for, not fifteen
    assert "number3 " in res[0]["text"] and res[0]["rerank_score"] > res[1]["rerank_score"]
    assert _calls(fake_reranker)[-1]["n"] == 15
    argv = _calls(fake_reranker)[-1]["argv"]
    assert "--reranking" in argv and "--offline" in argv  # a reranker, and no network
    assert len(plain) == 5
    # only order changes: every result was among rank fusion's first fifteen
    features.set_retrieval_profile("standard")
    top15 = {r["id"] for r in memory.search(q, n=15)}
    assert {r["id"] for r in res} <= top15


def test_a_slow_reranker_keeps_the_rank_fusion_order_whole(
    proj: Path, fake_reranker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    features.set_retrieval_profile("advanced")
    _records(8)
    q = "shared config entry timeout thirty seconds billing"
    assert reranker.ensure(20)[0]  # warm
    features.set_retrieval_profile("standard")
    plain = [r["id"] for r in memory.search(q, n=5)]
    features.set_retrieval_profile("advanced")
    reranker.stop()
    _wait_stopped()
    monkeypatch.setenv("FAKE_RERANK_SLEEP", "2")
    assert reranker.ensure(20)[0]
    monkeypatch.setattr(retrieval, "RERANK_BUDGET_S", 0.3)
    t0 = time.monotonic()
    out = memory.search(q, n=5)
    assert time.monotonic() - t0 < 1.5
    info = retrieval.last
    assert info["ranked_by"] == "rrf" and info["reason"] == reranker.TIMED_OUT and info["fallback"]
    assert info["active"] == "standard" and reranker.TIMED_OUT in info["fallback_reason"]
    assert [r["id"] for r in out] == plain and all("rerank_score" not in r for r in out)
    assert retrieval.preferred()[0] == "advanced"  # a timeout changes no preference


def _wait_stopped() -> None:
    for _ in range(100):
        if reranker.state()[0] == reranker.STOPPED:
            return
        time.sleep(0.1)
    raise AssertionError(reranker.state())


def test_a_malformed_answer_is_no_ranking(
    proj: Path, fake_reranker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_RERANK_BROKEN", "1")
    features.set_retrieval_profile("advanced")
    _records(6)
    res = memory.search("shared config entry", n=4, rerank_wait_s=20)
    assert len(res) == 4 and retrieval.last["ranked_by"] == "rrf"
    assert retrieval.last["reason"].startswith(reranker.ERROR)


def test_a_helper_that_cannot_start_is_not_retried_at_once(
    proj: Path, fake_reranker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_RERANK_NO_START", "1")
    features.set_retrieval_profile("advanced")
    port, why = reranker.ensure(20)
    assert port is None and why == reranker.FAILED
    assert retrieval.active() == ("standard", f"reranker not ready: {reranker.FAILED}")
    started = json.loads((reranker.run_dir() / "reranker.json").read_text())["failed_at"]
    reranker.ensure(0)
    again = json.loads((reranker.run_dir() / "reranker.json").read_text())["failed_at"]
    assert again == started  # the delayed retry: nothing new was spawned
    monkeypatch.setattr(reranker, "RETRY_SECONDS", 0)
    assert reranker.state()[0] == reranker.STOPPED  # … and after the delay it may start again


def test_uncertain_mode_reranks_only_a_close_call(
    proj: Path, fake_reranker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_RERANK_MODE", "uncertain")
    features.set_retrieval_profile("advanced")
    assert reranker.ensure(20)[0]
    clear = [{"id": 1, "score": 0.05, "text": "a"}, {"id": 2, "score": 0.03, "text": "b"}]
    out, info = retrieval.rerank("b", clear)
    assert info["ranked_by"] == "rrf" and "clear" in info["reason"] and not info["fallback"]
    close = [
        {"id": 1, "score": 0.050, "text": "a"},
        {"id": 2, "score": 0.049, "text": "question b"},
    ]
    out, info = retrieval.rerank("question b", close)
    assert info["ranked_by"] == "cross-encoder" and [r["id"] for r in out] == [2, 1]
    assert retrieval.status()["rerank_mode"] == "uncertain"


def test_reranking_never_brings_back_what_was_not_given(proj: Path, fake_reranker: Path) -> None:
    features.set_retrieval_profile("advanced")
    assert reranker.ensure(20)[0]
    given = [{"id": k, "score": 0.05 - k / 1000, "text": f"record {k}"} for k in range(20)]
    out, info = retrieval.rerank("record 14", given)
    assert info["candidates"] == 15
    assert [r["id"] for r in out[15:]] == list(range(15, 20))  # past fifteen: untouched
    assert sorted(r["id"] for r in out) == list(range(20))  # none added, none lost
    assert out[0]["id"] == 14
    assert retrieval.rerank("x", [])[0] == []


def test_advanced_recall_keeps_decisions_first_and_newest_first(
    proj: Path, fake_reranker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cross-encoder only breaks the ties rank fusion broke: a newer record is not put
    behind an older one because it scored lower."""
    features.set_retrieval_profile("advanced")
    assert reranker.ensure(20)[0]
    recs = [
        {"id": 1, "kind": "observation", "date": "2026-12-22", "title": "", "text": "new record"},
        {"id": 2, "kind": "observation", "date": "2026-12-01", "title": "", "text": "question old"},
        {
            "id": 3,
            "kind": "observation",
            "date": "2026-12-01",
            "title": "",
            "text": "question old full",
        },
        {"id": 4, "kind": "decision", "date": "2026-11-01", "title": "", "text": "decision"},
    ]
    scores = retrieval.recall_order("question old full", recs)
    assert scores is not None and scores[3] > scores[2] > scores[1]
    recs.sort(key=lambda r: (r["kind"] != "decision", context._neg_date(r), -scores[r["id"]]))
    assert [r["id"] for r in recs] == [4, 1, 3, 2]
    features.set_retrieval_profile("standard")
    assert retrieval.recall_order("question", recs) is None  # Standard: rank fusion's own order


# ---------------------------------------------------------------- what the person sees
def test_search_says_which_profile_ranked(
    proj: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _records()
    assert memory.main(["search", "number2"]) == 0
    assert "Retrieval profile: standard · ranked by rank fusion (RRF)" in capsys.readouterr().out
    monkeypatch.setenv("MEMLAYER_RERANKER_BIN", str(proj / "missing"))
    monkeypatch.setattr(retrieval, "SEARCH_WAIT_S", 0.0)
    features.set_retrieval_profile("advanced")
    assert memory.main(["search", "number2"]) == 0
    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert line.startswith("Retrieval profile: standard (preferred: advanced; fallback: reranker")
    assert "cross-encoder" not in line
    assert memory.main(["search", "number2", "--json"]) == 0
    assert isinstance(json.loads(capsys.readouterr().out), list)  # the plain list
    assert memory.main(["search", "number2", "--json", "--meta"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["retrieval"]["active"] == "standard" and out["results"]


def test_the_profile_command(proj: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert memory.main(["profile"]) == 0
    text = capsys.readouterr().out
    assert "Preferred profile  standard [default]" in text and "Fallback reason    none" in text
    assert memory.main(["profile", "lite", "--json"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["preferred"] == "lite" and st["active"] == "lite" and st["reranker"]
    assert memory.main(["profile", "default"]) == 0
    assert "standard [default]" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        memory.main(["profile", "turbo"])


def test_lite_and_standard_import_nothing_heavy() -> None:
    """The core stays standard-library only: the reranker is a process, not a dependency."""
    import ast

    src = Path(retrieval.__file__).parent
    for name in ("retrieval.py", "reranker.py", "memory.py"):
        tree = ast.parse((src / name).read_text(encoding="utf-8"))
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods.add(node.module.split(".")[0])
        heavy = {"torch", "onnxruntime", "numpy", "transformers", "sentence_transformers"}
        assert not mods & heavy, (name, mods & heavy)
    assert "reranker.py" in __import__("memlayer.installer").installer.CODE_FILES


def test_a_recall_rerank_inside_a_hook_leaves_a_trace(
    proj: Path, fake_reranker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    features.set_retrieval_profile("advanced")
    recs = [
        {"id": k, "kind": "observation", "date": "2026-12-20", "time": "", "title": "",
         "text": f"record {k}", "path": "x.md", "session": "QA"}
        for k in (1, 2)
    ]  # fmt: skip
    monkeypatch.setattr(context, "_find", lambda *a, **k: (list(recs), {1: 0.02, 2: 0.01}))
    monkeypatch.setattr(context, "_remember_given", lambda *a, **k: None)
    monkeypatch.setattr(context, "_replaced_by", lambda *a, **k: [])
    monkeypatch.setattr(context, "recall_item", lambda r, newer: f"- {r['text']}")
    q = "how many seconds is the billing timeout"
    context.recall(q, "QA")  # the helper is not up: the fused order, and that is counted
    assert common.read_state("QA")["counters"] == {"recall_rerank_fallbacks": 1}
    assert reranker.STOPPED in retrieval.last_recall["reason"]  # … and it was started
    assert reranker.ensure(20)[0]
    context.recall(q, "QA")
    assert common.read_state("QA")["counters"]["recall_reranked"] == 1
    features.set_retrieval_profile("standard")
    context.recall(q, "QA")
    assert common.read_state("QA")["counters"] == {
        "recall_rerank_fallbacks": 1,
        "recall_reranked": 1,
    }  # Standard asks nothing of the cross-encoder: nothing is counted


def test_a_look_only_status_writes_nothing(proj: Path, tmp_path: Path) -> None:
    features.set_retrieval_profile("advanced")
    dest = reranker.model_path()
    dest.parent.mkdir(parents=True)
    with dest.open("wb") as fh:
        fh.truncate(reranker.MODEL["size"])  # the right size, never verified
    os.environ["MEMLAYER_RERANKER_BIN"] = str(FAKE)
    try:
        before = sorted(p.as_posix() for p in reranker.cache_dir().parent.rglob("*"))
        st = retrieval.status(readonly=True)
        assert st["active"] == "standard" and reranker.NOT_CHECKED in st["fallback_reason"]
        assert st["reranker"]["ready"] is False
        assert sorted(p.as_posix() for p in reranker.cache_dir().parent.rglob("*")) == before
    finally:
        del os.environ["MEMLAYER_RERANKER_BIN"]


# ---------------------------------------------------------------- the helper process's life
def test_a_stale_record_never_blames_or_signals_another_process(fake_reranker: Path) -> None:
    """A record that outlived its supervisor, whose pid now belongs to something else:
    the reranker is simply not running, the other process is left alone, the record goes."""
    import subprocess

    other = subprocess.Popen(["/bin/sleep", "60"])  # noqa: S603
    try:
        record = {
            "supervisor": other.pid,
            "pid": other.pid,
            "port": 9,
            "model": str(reranker.model_path()),
            "started": time.time() - 3600,
        }
        reranker._state_file().write_text(json.dumps(record))
        assert reranker.state(readonly=True)[0] == reranker.STOPPED
        assert reranker._state_file().is_file()  # looking changes nothing
        assert reranker.stop() is False
        assert other.poll() is None  # not signalled: it is not ours
        assert not reranker._state_file().exists()
        assert reranker.ensure(20)[0]  # and a real helper starts
    finally:
        other.kill()
        other.wait()


def test_a_helper_whose_supervisor_was_killed_is_cleaned_up(fake_reranker: Path) -> None:
    """SIGKILL on the supervisor leaves llama-server running; the next look stops that
    one (it is provably ours: reranking, our model, our port) instead of starting a second."""
    import signal as sig

    assert reranker.ensure(20)[0]
    st = reranker._read_state()
    os.kill(st["supervisor"], sig.SIGKILL)
    for _ in range(50):
        if not reranker._supervisor_alive():
            break
        time.sleep(0.1)
    assert reranker._healthy(st["port"])  # the orphan still answers
    assert reranker.state()[0] == reranker.STOPPED
    for _ in range(50):
        if not reranker._healthy(st["port"]):
            break
        time.sleep(0.1)
    assert not reranker._healthy(st["port"]) and not reranker._state_file().exists()


def test_a_stop_straight_after_a_start_is_not_lost(fake_reranker: Path) -> None:
    """The supervisor has no lock and no record in its first moments; a stop asked
    then is left as a mark it reads before it starts the server."""
    reranker._spawn()
    assert reranker.stop() is True
    time.sleep(3)
    assert not reranker._supervisor_alive() and not reranker._read_state()
    assert reranker.ensure(20)[0]  # and the next start is not cancelled by that mark
    reranker.stop()
    _wait_stopped()


def test_loopback_calls_do_not_go_through_a_proxy(
    fake_reranker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With http_proxy set, the query and the passages still go only to the helper."""
    import socketserver
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen: list[str] = []

    class Proxy(BaseHTTPRequestHandler):
        def log_message(self, *a: object) -> None:
            pass

        def _any(self) -> None:
            seen.append(f"{self.command} {self.path}")
            body = b'{"results": [{"index": 0, "relevance_score": 99.0}]}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = _any  # noqa: N815

    class Loopback(HTTPServer):
        def server_bind(self) -> None:  # no reverse name lookup of 127.0.0.1 (see above)
            socketserver.TCPServer.server_bind(self)
            self.server_name, self.server_port = self.server_address[:2]

    srv = Loopback(("127.0.0.1", 0), Proxy)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        for k in ("http_proxy", "HTTP_PROXY", "all_proxy"):
            monkeypatch.setenv(k, f"http://127.0.0.1:{srv.server_address[1]}")
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.delenv("NO_PROXY", raising=False)
        scores, why = reranker.score(
            "private question", ["private question entry", "other"], wait_s=20
        )
        assert why == "" and scores == [2.0, 0.0]  # the stand-in's own scores, not the proxy's
        with pytest.raises(OSError):  # nothing listens there: refused, not proxied
            common.open_local("http://127.0.0.1:9/x", 1.0)
        assert seen == []
    finally:
        srv.shutdown()


def test_waiting_for_a_slow_start_does_not_eat_the_scoring_budget(
    fake_reranker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A helper that needs longer to start than the scoring budget still scores."""
    monkeypatch.setenv("FAKE_RERANK_START_SLEEP", "1.5")
    scores, why = reranker.score("question", ["question one", "two"], budget_s=1.0, wait_s=20)
    assert why == "" and scores == [1.0, 0.0]


def test_a_helper_that_dies_mid_answer_is_a_reason_not_a_crash(
    fake_reranker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """http.client errors are a fallback reason like any other."""
    monkeypatch.setenv("FAKE_RERANK_DIE", "1")
    scores, why = reranker.score("question", ["question one", "two"], wait_s=20)
    assert scores is None and why.startswith(reranker.ERROR)


def test_a_file_the_person_named_is_not_presented_as_the_pinned_model(
    fake_reranker: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pinned name and revision are shown only for the file that was verified."""
    rep = reranker.report(readonly=True)
    assert rep["custom_model"] is True and rep["model"] == "model.gguf"
    assert "gpustack" not in rep["artefact"] and "MEMLAYER_RERANKER_MODEL" in rep["artefact"]
    junk = tmp_path / "not-a-model.bin"
    junk.write_bytes(b"1234")
    monkeypatch.setenv("MEMLAYER_RERANKER_MODEL", str(junk))
    assert reranker.model_state() == reranker.MODEL_WRONG
