"""doctor when the Claude Code plugin's launcher runs it: hooks come from the plugin, the switch
is "on by default in a project", there is no status line to check, and the report names who
executes (plugin / classic install) and on which runtime (bundled / system)."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest
from conftest import INSTALLED

from memlayer import common, doctor, installer, plugin

pytestmark = pytest.mark.skipif(
    INSTALLED, reason="the plugin tree is not part of an installed copy"
)
TEMPLATE = Path(__file__).resolve().parent.parent / "plugin" / "memlayer"


def _by_id(checks: list) -> dict:
    return {c.id: c for c in checks}


def _probe() -> doctor.Probe:
    return doctor.Probe(
        python_version=(3, 13, 1),
        fts5=lambda: (True, "SQLite test: unicode61 and trigram work"),
        runtime_models=lambda: None,
        which=lambda name: "/usr/local/bin/" + name,
    )


def _snapshot(root: Path) -> dict:
    return {
        str(p.relative_to(root)): (p.stat().st_mtime_ns, p.stat().st_size)
        for p in sorted(root.rglob("*"))
    }


@pytest.fixture
def proj(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project the plugin was started in: no settings file, no classic install, no data yet."""
    keep = {"MEMLAYER_MODEL_CACHE"}
    for k in list(os.environ):
        if k.startswith(("MEMLAYER_", "CLAUDE_")) and k not in keep:
            monkeypatch.delenv(k)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MEMLAYER_EMBED", "off")
    root = tmp_path / "plugin-root"
    shutil.copytree(TEMPLATE, root)
    monkeypatch.setenv("MEMLAYER_PLUGIN_ROOT", str(root))
    p = tmp_path / "my project"
    (p / ".git").mkdir(parents=True)
    plugin.prepare(p)  # what the launcher's entry point does before any command
    return p


def test_plugin_mode_reads_hooks_from_the_plugin_not_from_a_settings_file(proj: Path) -> None:
    before = _snapshot(proj.parent)
    c = _by_id(doctor.run(_probe()))
    assert _snapshot(proj.parent) == before  # nothing written, no data root made
    assert c["executor"].state == "plugin" and plugin.__version__ in c["executor"].detail
    assert c["hooks"].ok is True and c["hooks"].state == "plugin"
    assert "hooks/hooks.json" in c["hooks"].detail and "settings file" in c["hooks"].detail
    assert c["switch"].ok is True and "on by default in a project" in c["switch"].detail
    assert c["statusline"].ok is None and c["statusline"].state == "not_available"
    assert "personal_settings" not in c
    # features: the plugin's own hooks count as wired
    for name in ("context_recovery", "output_compression", "session_log"):
        assert c[f"feature_{name}"].ok is True, c[f"feature_{name}"]
    assert c["feature_observation"].ok is True
    # every way out names a plugin command, never a file of a classic install
    for row in c.values():
        assert "memory.py" not in row.hint + row.detail, row
        assert "install <project>" not in row.hint, row
    assert "/memlayer:reindex" in c["index"].hint
    out = doctor.human_text(list(c.values()))
    assert "[not available] Status line" in out and "[ok] Executor: plugin" in out


def test_runtime_row_says_bundled_or_system(proj: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    c = _by_id(doctor.run(_probe()))
    assert c["runtime"].state == "system" and c["runtime"].ok is False
    assert c["runtime"].required is False and "bundled runtime is missing" in c["runtime"].detail
    # a system python that passes the Python and SQLite checks still runs: a note, not a stop
    assert c["python"].ok is True and c["sqlite_fts5"].ok is True
    # the same interpreter, seen from a plugin folder that contains it
    monkeypatch.setenv("MEMLAYER_PLUGIN_ROOT", str(Path(sys.executable).resolve().parents[1]))
    rt = _by_id(doctor._executor(proj))["runtime"]
    assert rt.ok is True and rt.state == "bundled" and "bundled with the plugin" in rt.detail


def test_sqlite_row_is_a_real_query_on_this_runtime(proj: Path) -> None:
    c = _by_id(doctor.run(doctor.Probe(runtime_models=lambda: None)))
    assert c["sqlite_fts5"].ok is True and "trigram" in c["sqlite_fts5"].detail
    bad = _by_id(doctor.run(doctor.Probe(fts5=lambda: (False, "no such module: fts5"))))
    assert bad["sqlite_fts5"].ok is False and "reinstall the plugin" in bad["sqlite_fts5"].hint


def test_switch_follows_the_disabled_marker_and_the_environment(
    proj: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    plugin.disable(proj)
    c = _by_id(doctor.run(_probe()))
    assert c["switch"].ok is None and c["switch"].state == "opted_out"
    assert "/memlayer:enable" in c["switch"].hint and c["switch"].fix == doctor.FIX_PERSON
    assert doctor.report(list(c.values()))["opted_out"] is True
    assert doctor.hook_text(list(c.values())) == ""  # an opt-out is never nagged about
    plugin.enable(proj)
    c = _by_id(doctor.run(_probe()))
    assert c["switch"].ok is True and "turned on in this project" in c["switch"].detail
    monkeypatch.setenv("MEMLAYER_ENABLED", "0")
    c = _by_id(doctor.run(_probe()))
    assert c["switch"].state == "opted_out" and "environment" in c["switch"].detail


def test_home_is_not_a_project_so_memory_is_off_there(proj: Path) -> None:
    plugin.prepare(Path.home())
    c = _by_id(doctor.run(_probe()))
    assert c["switch"].ok is None and c["switch"].state == "off"
    assert "not a project" in c["switch"].detail and c["switch"].hint == "/memlayer:enable"


def test_a_broken_plugin_folder_is_said_plainly(
    proj: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = Path(os.environ["MEMLAYER_PLUGIN_ROOT"])
    hooks_file = root / "hooks" / "hooks.json"
    whole = json.loads(hooks_file.read_text(encoding="utf-8"))
    less = json.loads(json.dumps(whole))
    del less["hooks"]["Stop"]
    hooks_file.write_text(json.dumps(less), encoding="utf-8")
    c = _by_id(doctor.run(_probe()))
    assert c["hooks"].ok is False and "Stop" in c["hooks"].detail
    assert c["hooks"].state == "plugin_broken" and c["hooks"].hint == "reinstall the plugin"
    assert c["feature_observation"].ok is False  # no Stop hook: the observer is never started
    assert c["feature_context_recovery"].ok is True
    hooks_file.write_text("{ not json", encoding="utf-8")
    assert _by_id(doctor.run(_probe()))["hooks"].ok is False
    hooks_file.write_text(json.dumps(whole), encoding="utf-8")
    (root / "bin" / "memlayer").chmod(0o644)
    c = _by_id(doctor.run(_probe()))
    assert c["hooks"].ok is False and "cannot be executed" in c["hooks"].detail
    monkeypatch.delenv("MEMLAYER_PLUGIN_ROOT")
    c = _by_id(doctor.run(_probe()))
    assert c["hooks"].ok is False and "MEMLAYER_PLUGIN_ROOT" in c["hooks"].detail


def test_beside_a_classic_install_the_classic_hooks_are_the_ones_checked(
    proj: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MEMLAYER_PROJECT")  # the installer runs from its source, not the plugin
    rep = installer.install(proj)
    assert not rep.errors, rep.errors
    plugin.prepare(proj)
    monkeypatch.setenv("MEMLAYER_CONFIG", str(proj / ".claude" / "memlayer.json"))
    c = _by_id(doctor.run(_probe()))
    assert c["executor"].state == "classic" and "stay silent" in c["executor"].detail
    assert c["hooks"].ok is True and c["hooks"].state == "classic"
    assert "one executor" in c["hooks"].detail
    assert c["statusline"].state != "not_available"  # the classic install has a status line
    # the classic install is per person and nobody turned it on here: not "on by default"
    assert c["switch"].ok is False and c["switch"].state == "never_set"
    # the classic code is there but its hooks were taken out: it runs nothing, so the plugin
    # is the executor (decided by what is wired, not by a file lying there)
    (proj / installer.SETTINGS_REL).write_text(json.dumps({"hooks": {}}), encoding="utf-8")
    c = _by_id(doctor.run(_probe()))
    assert c["executor"].state != "classic"
    assert c["hooks"].state != "nobody" and c["hooks"].state != "classic"


def test_the_plugin_command_reaches_this_doctor(
    proj: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(proj)
    rc = plugin.main(["doctor", "--json"])
    rep = json.loads(capsys.readouterr().out)
    ids = [c["id"] for c in rep["checks"]]
    assert ids[:2] == ["executor", "runtime"] and "hooks" in ids
    assert rc in (0, 1) and common.plugin_mode()
