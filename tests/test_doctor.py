"""doctor: read-only checks, honest "not checked", fix kinds, machine-readable output."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import PACKAGE_DIR

from memlayer import activation, doctor, installer, memory, profile


def _probe(**kw: object) -> doctor.Probe:
    base = {
        "env": {},
        "python_version": (3, 9, 6),
        "fts5": lambda: (True, "SQLite test: unicode61 and trigram work"),
        "runtime_models": lambda: None,
        "which": lambda name: "/usr/local/bin/" + name,
    }
    base.update(kw)
    return doctor.Probe(**base)


def _by_id(checks: list) -> dict:
    return {c.id: c for c in checks}


def _snapshot(root: Path) -> dict:
    return {
        str(p.relative_to(root)): (p.stat().st_mtime_ns, p.stat().st_size)
        for p in sorted(root.rglob("*"))
    }


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project with the layer installed under a new profile; data in its own folder."""
    proj = tmp_path / "project"
    proj.mkdir()
    subprocess.run(["git", "init", "-q", str(proj)], check=True)
    rep = installer.install(proj)
    assert not rep.errors, rep.errors
    monkeypatch.setenv("MEMLAYER_CONFIG", str(proj / profile.CONFIG_REL))
    monkeypatch.setenv("MEMLAYER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(doctor.common, "main_root", lambda start=None: proj)
    for k in ("MEMLAYER_ENABLED", "CLAUDE_PLUGIN_ROOT"):
        monkeypatch.delenv(k, raising=False)
    return proj


def _turn_on(proj: Path, tmp_path: Path) -> Path:
    data = tmp_path / "data"
    data.mkdir(mode=0o700)
    (data / doctor.common.switch_file().name).write_text("")
    c = memory.connect(memory.MAIN)
    c.close()
    return data


def test_fresh_install_reports_what_is_missing_and_writes_nothing(
    project: Path, tmp_path: Path
) -> None:
    before = _snapshot(tmp_path)
    checks = doctor.run(_probe())
    assert _snapshot(tmp_path) == before  # no data directory, no index, no settings file created
    c = _by_id(checks)
    assert c["python"].ok and c["sqlite_fts5"].ok and c["profile"].ok and c["hooks"].ok
    assert c["switch"].ok is False and c["switch"].state == "never_set"
    assert c["switch"].fix == doctor.FIX_AUTO
    assert c["data_dir"].ok is False and c["index"].ok is False
    assert not doctor.healthy(checks)


def test_ready_install_is_healthy(project: Path, tmp_path: Path) -> None:
    _turn_on(project, tmp_path)
    checks = doctor.run(_probe())
    c = _by_id(checks)
    assert c["switch"].state == "on" and c["data_dir"].ok and c["index"].ok
    assert "0 record(s)" in c["index"].detail
    assert doctor.healthy(checks)
    assert c["statusline"].ok is False and not c["statusline"].required  # optional never blocks


def test_every_feature_has_a_row_with_setting_and_source(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _turn_on(project, tmp_path)
    monkeypatch.setenv("MEMLAYER_FEATURE_BOARD", "off")
    c = _by_id(doctor.run(_probe()))
    assert {f"feature_{n}" for n in profile.FEATURES} <= set(c)
    board = c["feature_board"]
    assert (board.setting, board.source, board.ok, board.state) == (
        "off",
        "environment",
        None,
        "off",
    )
    obs = c["feature_observation"]
    assert obs.setting == "on" and obs.source in ("default", "profile") and obs.ok is True
    assert "sign-in is not checked" in obs.detail  # found is not the same as signed in
    assert not any(x.required for x in c.values() if x.id.startswith("feature_"))


def test_a_feature_that_is_on_but_cannot_run_says_so(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    data = _turn_on(project, tmp_path)
    c = _by_id(doctor.run(_probe(which=lambda name: None)))
    for name in ("observation", "reflection"):
        row = c[f"feature_{name}"]
        assert row.setting == "on" and row.ok is False and row.fix == doctor.FIX_ASK
        assert "not found" in row.detail
    assert c["feature_output_compression"].ok is True  # needs no model
    # observer calls that keep failing: on, binary there, still not working
    state = doctor.common.data_file("state", "TEST")
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"observe_failures": 3}))
    row = _by_id(doctor.run(_probe()))["feature_observation"]
    assert row.ok is False and "3 observer call(s)" in row.detail and row.fix == doctor.FIX_PERSON
    assert _by_id(doctor.run(_probe()))["feature_reflection"].ok is True
    doctor.main([], _probe(which=lambda name: None))
    assert "[on, default; CANNOT RUN] Observations" in capsys.readouterr().out
    assert data.is_dir()


def test_features_without_their_hook_or_index_cannot_run(project: Path, tmp_path: Path) -> None:
    data = _turn_on(project, tmp_path)
    c = _by_id(doctor.run(_probe()))
    assert c["feature_context_recovery"].ok is True and c["feature_shared_memory"].ok is True
    (data / f"{memory.MAIN}.db").unlink()
    c = _by_id(doctor.run(_probe()))
    assert c["feature_shared_memory"].ok is False and "index" in c["feature_shared_memory"].detail
    (project / installer.SETTINGS_REL).write_text(json.dumps({"hooks": {}}), encoding="utf-8")
    c = _by_id(doctor.run(_probe()))
    for name in ("context_recovery", "output_compression", "observation", "session_log"):
        row = c[f"feature_{name}"]
        assert row.setting == "on" and row.ok is False and row.fix == doctor.FIX_AUTO, name


def test_retrieval_rows_default_standard(project: Path) -> None:
    c = _by_id(doctor.run(_probe()))
    assert set(doctor.RETRIEVAL_CHECKS) <= set(c)
    assert c["retrieval_profile"].ok is True and c["retrieval_profile"].state == "standard"
    assert "preferred standard (default), active standard" in c["retrieval_profile"].detail
    assert c["fallback"].ok is True
    assert c["reranker"].ok is None and c["reranker"].state == "not_used"  # never "ok" unseen


def test_lite_and_embedding_off_are_shown_as_preferred_active_and_reason(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_RETRIEVAL_PROFILE", "lite")
    c = _by_id(doctor.run(_probe()))
    assert c["retrieval_profile"].ok is True and c["retrieval_profile"].state == "lite"
    assert "(environment)" in c["retrieval_profile"].detail and c["fallback"].ok is True
    monkeypatch.setenv("MEMLAYER_RETRIEVAL_PROFILE", "standard")
    monkeypatch.setenv("MEMLAYER_EMBED", "off")
    c = _by_id(doctor.run(_probe()))
    assert c["retrieval_profile"].ok is False and c["retrieval_profile"].state == "lite"
    assert "preferred standard" in c["retrieval_profile"].detail
    assert c["fallback"].ok is False and "turned off" in c["fallback"].detail


def test_advanced_reranker_missing_present_and_unverified(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from memlayer import reranker

    monkeypatch.setenv("MEMLAYER_RETRIEVAL_PROFILE", "advanced")
    monkeypatch.setenv("MEMLAYER_RERANKER_BIN", str(tmp_path / "no-such-binary"))
    c = _by_id(doctor.run(_probe()))
    assert c["reranker"].ok is False and c["reranker"].fix == doctor.FIX_ASK
    assert c["retrieval_profile"].state == "standard" and c["retrieval_profile"].ok is False
    assert c["fallback"].ok is False and "reranker not ready" in c["fallback"].detail
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n")
    monkeypatch.setenv("MEMLAYER_RERANKER_BIN", str(binary))
    before = _snapshot(tmp_path)
    c = _by_id(doctor.run(_probe()))
    assert c["reranker"].ok is False and "model file missing" in c["reranker"].detail
    assert "download --yes" in c["reranker"].hint  # the download is the person's to approve
    assert _snapshot(tmp_path) == before  # looking wrote nothing, started nothing
    # a file with the pinned size but no verification note: present is not "ready"
    model = reranker.model_path()
    model.parent.mkdir(parents=True)
    with model.open("wb") as fh:
        fh.truncate(reranker.MODEL["size"])  # sparse: no real bytes
    c = _by_id(doctor.run(_probe()))
    assert c["reranker"].ok is None and "not verified" in c["reranker"].detail
    assert c["retrieval_profile"].ok is None and c["fallback"].ok is None
    assert not model.with_name(model.name + ".verified.json").exists()  # doctor did not verify
    st = model.stat()
    note = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": reranker.MODEL["sha256"]}
    model.with_name(model.name + ".verified.json").write_text(json.dumps(note))
    c = _by_id(doctor.run(_probe()))
    assert c["reranker"].ok is True and c["retrieval_profile"].state == "advanced"
    assert "rerank mode always" in c["retrieval_profile"].detail and c["fallback"].ok is True
    note["sha256"] = "0" * 64
    model.with_name(model.name + ".verified.json").write_text(json.dumps(note))
    assert _by_id(doctor.run(_probe()))["reranker"].ok is False
    own = tmp_path / "my-reranker.gguf"
    own.write_bytes(b"GGUF")
    monkeypatch.setenv("MEMLAYER_RERANKER_MODEL", str(own))
    assert _by_id(doctor.run(_probe()))["reranker"].ok is True  # theirs to vouch for


@pytest.mark.parametrize("how", ["env", "personal", "marker"])
def test_deliberate_opt_out_is_not_a_failure_and_has_no_automatic_fix(
    project: Path, tmp_path: Path, how: str
) -> None:
    data = _turn_on(project, tmp_path)
    env: dict = {}
    if how == "env":
        env = {"MEMLAYER_ENABLED": "0"}
    elif how == "personal":
        (data / doctor.common.switch_file().name).unlink()
        local = activation.settings_path(project)
        local.write_text(json.dumps({"env": {"MEMLAYER_ENABLED": "0"}}))
    else:
        (data / doctor.common.switch_file().name).unlink()
        activation.opt_out_marker(doctor.common.switch_file()).write_text("")
    checks = doctor.run(_probe(env=env))
    sw = _by_id(checks)["switch"]
    assert sw.ok is None and sw.state == "opted_out" and sw.fix == doctor.FIX_PERSON
    assert doctor.report(checks)["opted_out"] is True
    assert doctor.hook_text(checks) == ""  # never nags a person who closed it


def test_environment_one_beats_a_missing_switch_file(project: Path, tmp_path: Path) -> None:
    sw = _by_id(doctor.run(_probe(env={"MEMLAYER_ENABLED": "1"})))["switch"]
    assert sw.ok is True and "environment" in sw.detail


def test_python_and_sqlite_gaps_ask_first(project: Path) -> None:
    c = _by_id(
        doctor.run(
            _probe(python_version=(3, 8, 10), fts5=lambda: (False, "SQLite 3.30: no such module"))
        )
    )
    assert c["python"].ok is False and c["python"].fix == doctor.FIX_ASK
    assert c["sqlite_fts5"].ok is False and c["sqlite_fts5"].fix == doctor.FIX_ASK


def test_real_fts5_probe_runs_on_this_python() -> None:
    ok, detail = doctor.probe_fts5()
    assert ok, detail
    assert "unicode61" in detail


def test_another_index_version_is_named_and_not_touched(project: Path, tmp_path: Path) -> None:
    data = _turn_on(project, tmp_path)
    db = data / f"{memory.MAIN}.db"
    c = sqlite3.connect(db)
    c.execute(f"PRAGMA user_version={memory.INDEX_VERSION - 1}")
    c.commit()
    c.close()
    before = db.read_bytes()
    idx = _by_id(doctor.run(_probe()))["index"]
    assert idx.ok is False and "another index version" in idx.detail and idx.fix == doctor.FIX_AUTO
    assert db.read_bytes() == before


def test_unreadable_index_file_is_a_finding_not_a_crash(project: Path, tmp_path: Path) -> None:
    data = _turn_on(project, tmp_path)
    (data / f"{memory.MAIN}.db").write_bytes(b"this is not a database")
    idx = _by_id(doctor.run(_probe()))["index"]
    assert idx.ok is False


def test_index_facts_count_records_and_name_the_model(tmp_path: Path) -> None:
    db = tmp_path / "index.db"
    c = sqlite3.connect(db)
    c.executescript(
        "CREATE TABLE records(id INTEGER PRIMARY KEY, vector BLOB);"
        "CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);"
        "INSERT INTO records(vector) VALUES (NULL), (x'00');"
        "INSERT INTO meta VALUES ('model', 'bge-m3');"
    )
    c.commit()
    c.close()
    f = doctor.index_facts(db)
    assert (f["records"], f["without_vector"], f["model"]) == (2, 1, "bge-m3")
    assert doctor.index_facts(tmp_path / "absent.db") == {"exists": False}


def test_runtime_states(project: Path, tmp_path: Path) -> None:
    model = memory.embed_model(memory.MAIN)
    down = _by_id(doctor.run(_probe(runtime_models=lambda: None)))
    assert down["embed_runtime"].ok is False and not down["embed_runtime"].required
    assert down["embed_model"].ok is None  # not checked is not "installed"
    lacking = _by_id(doctor.run(_probe(runtime_models=lambda: ["some-other-model"])))
    assert lacking["embed_runtime"].ok is True
    assert lacking["embed_model"].ok is False and lacking["embed_model"].fix == doctor.FIX_ASK
    assert model.split(":")[0] in lacking["embed_model"].hint
    there = _by_id(doctor.run(_probe(runtime_models=lambda: [model.split(":")[0]])))
    assert there["embed_model"].ok is True


def test_embedding_turned_off_is_reported_as_off(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_EMBED", "off")
    called = []
    c = _by_id(doctor.run(_probe(runtime_models=lambda: called.append(1) or [])))
    assert c["embed_runtime"].state == "off" and c["embed_model"].ok is None
    assert not called  # the runtime is not even asked


def test_hooks_wired_missing_and_broken(project: Path) -> None:
    settings_file = project / installer.SETTINGS_REL
    assert _by_id(doctor.run(_probe()))["hooks"].state == "classic"
    # a plugin that is also installed is no "double": beside a classic install its hooks stay
    # silent (tests/test_doctor_plugin.py), and a classic doctor cannot see it anyway
    assert _by_id(doctor.run(_probe()))["executor"].state == "classic"
    settings_file.write_text(json.dumps({"hooks": {}}), encoding="utf-8")
    assert _by_id(doctor.run(_probe()))["hooks"].state == "none"
    settings_file.write_text("{ not json", encoding="utf-8")
    broken = _by_id(doctor.run(_probe()))["hooks"]
    assert broken.ok is False and broken.fix == doctor.FIX_PERSON


def test_own_status_line_is_left_alone(project: Path) -> None:
    local = activation.settings_path(project)
    local.write_text(json.dumps({"statusLine": {"type": "command", "command": "my-own-line"}}))
    sl = _by_id(doctor.run(_probe()))["statusline"]
    assert sl.ok is None and sl.state == "own" and not sl.fix


def test_status_line_ours_and_lookalike(project: Path) -> None:
    local = activation.settings_path(project)

    def line(command: str) -> doctor.Check:
        local.write_text(json.dumps({"statusLine": {"type": "command", "command": command}}))
        return _by_id(doctor.run(_probe()))["statusline"]

    assert line(activation.status_command()).ok is True
    # a person's own script with the same file name is theirs, not ours
    assert line("python3 ~/bin/statusline.py").state == "own"


def test_broken_personal_settings_is_named(project: Path) -> None:
    activation.settings_path(project).write_text("{ broken")
    c = _by_id(doctor.run(_probe()))
    assert c["personal_settings"].ok is False and c["personal_settings"].fix == doctor.FIX_PERSON


def test_json_report_and_exit_codes(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    assert doctor.main(["--json"], _probe()) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["version"] == doctor.REPORT_VERSION and rep["ok"] is False
    keys = {"id", "title", "ok", "required", "detail", "fix", "hint", "state", "setting", "source"}
    assert all(set(c) == keys for c in rep["checks"])
    assert {c["fix"] for c in rep["checks"]} <= {"", "automatic", "ask", "person"}
    _turn_on(project, tmp_path)
    assert doctor.main([], _probe()) == 0
    out = capsys.readouterr().out
    assert "Memory layer: ready." in out and "[not used] Reranker" in out


def test_hook_mode_is_silent_when_ready_and_never_fails(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    assert doctor.main(["--hook"], _probe()) == 0
    assert "not ready" in capsys.readouterr().out
    _turn_on(project, tmp_path)
    assert doctor.main(["--hook"], _probe()) == 0
    assert capsys.readouterr().out == ""


def test_observer_process_gets_nothing(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv("MEMLAYER_OBSERVER_PROCESS", "1")
    assert doctor.main([], _probe()) == 0
    assert capsys.readouterr().out == ""


def test_runs_by_path_in_isolated_mode(tmp_path: Path) -> None:
    """As a hook would start it: by path, ``-I``, from another directory."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMLAYER_")}
    env["MEMLAYER_DATA_DIR"] = str(tmp_path / "data")
    env["MEMLAYER_EMBED"] = "off"
    p = subprocess.run(
        [sys.executable, "-I", str(PACKAGE_DIR / "doctor.py"), "--json"],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
    )
    assert p.returncode in (0, 1), p.stderr
    rep = json.loads(p.stdout)
    assert rep["version"] == doctor.REPORT_VERSION
    assert not (tmp_path / "data").exists()  # still nothing written
