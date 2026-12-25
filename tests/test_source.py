"""The memlayer repo as the single source: adopting a copy that no install recorded,
a dry run, the source record, the optional parts a profile picks, and ``install.py``.

* ``adopt``: files and hooks byte for byte what this source writes are recorded as ours (so a
  later update replaces them, uninstall takes them back); a file that differs is kept and named
  unless ``force``; the project's own hooks and event lists stay.
* ``dry_run``: everything is computed, nothing is written.
* The record names the source (version; commit for a clone).
* ``install.py <project>`` (stdlib only) does what ``memory.py install`` does.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import FULL_PROFILE

from memlayer import installer

SOURCE = installer.source_root()
INSTALL_PY = SOURCE / "install.py"
# the four recording parts off
PLAIN_PROFILE = {
    "version": 2,
    "enable_var": "MEMLAYER_ENABLED",
    "board": False,
    "session_names": False,
    "progress_notes": False,
    "session_log": False,
    "decisions_dir": "",
    "team_file": "docs/memlayer/knowledge.md",
    "extra_sources": [],
}
OWN_HOOK = {"hooks": [{"type": "command", "command": "echo own", "timeout": 3}]}


def _project(tmp_path: Path, name: str = "project") -> Path:
    p = tmp_path / name
    (p / ".claude").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(p)], check=True)
    return p


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(f.relative_to(root)): f.read_bytes()
        for f in sorted(root.rglob("*"))
        if f.is_file() and ".git" not in f.relative_to(root).parts and "__pycache__" not in f.parts
    }


def _settings(p: Path) -> dict:
    return json.loads((p / ".claude" / "settings.json").read_text())


def _copied_by_hand(tmp_path: Path, profile: dict) -> Path:
    """A project the layer was copied into by hand: the code, the hooks wired exactly as install
    wires them, the project's own hook too, no install record."""
    p = _project(tmp_path)
    (p / ".claude" / "memlayer.json").write_text(json.dumps(profile))
    for rel, data in installer._payload(profile).items():
        f = p / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
    s = {"autoCompactWindow": 300_000, "hooks": {"SessionStart": [copy.deepcopy(OWN_HOOK)]}}
    merged, _ = installer.merge_settings(
        s, profile["enable_var"], profile.get("session_log") is True
    )
    (p / ".claude" / "settings.json").write_text(json.dumps(merged, indent=2) + "\n")
    (p / ".gitignore").write_text("/.memlayer/\n.claude/settings.local.json\n")
    return p


# ---------------------------------------------------------------- adopt
def test_adopt_takes_over_an_identical_copy_without_changing_a_byte(tmp_path: Path) -> None:
    p = _copied_by_hand(tmp_path, FULL_PROFILE)
    before = _snapshot(p)
    assert installer.install(p).errors  # refused without adopt
    rep = installer.install(p, adopt=True)
    assert not rep.errors and not rep.skipped, (rep.errors, rep.skipped)
    after = _snapshot(p)
    record = json.loads(after.pop(".claude/memlayer-install.json"))
    assert after == before  # only the record is new
    assert set(record["files"]) == set(installer._payload(FULL_PROFILE))
    assert len(record["hooks"]) == len(installer.hook_specs("MEMLAYER_ENABLED", True))
    assert all(h["created_event"] is False and h["previous"] is None for h in record["hooks"])
    again = installer.install(p, adopt=True)
    assert not again.changed and _snapshot(p) == {
        **before,
        ".claude/memlayer-install.json": (p / ".claude" / "memlayer-install.json").read_bytes(),
    }
    assert not installer.install(p).changed  # recorded now: a plain install finds nothing to do


def test_adopt_keeps_and_names_a_file_that_differs_force_writes_it(tmp_path: Path) -> None:
    p = _copied_by_hand(tmp_path, FULL_PROFILE)
    local = p / "tools" / "memlayer" / "common.py"
    local.write_text("# changed by hand\n")
    rep = installer.install(p, adopt=True)
    assert rep.skipped == ["tools/memlayer/common.py"]
    assert local.read_text() == "# changed by hand\n"
    rep = installer.install(p, adopt=True, force=True)
    assert not rep.skipped and local.read_bytes() == (installer.HERE / "common.py").read_bytes()


def test_an_update_after_adopt_replaces_the_recorded_files(tmp_path: Path) -> None:
    """The point of adopting: the next source version is written without --force."""
    p = _copied_by_hand(tmp_path, FULL_PROFILE)
    installer.install(p, adopt=True)
    rec_p = p / ".claude" / "memlayer-install.json"
    rec = json.loads(rec_p.read_text())
    recorded = b"# another source version\n"  # as if an install from that version wrote it
    (p / "tools" / "memlayer" / "compression.py").write_bytes(recorded)
    rec["files"]["tools/memlayer/compression.py"] = installer._sha(recorded)
    rec_p.write_text(json.dumps(rec))
    rep = installer.install(p)
    assert not rep.skipped and "tools/memlayer/compression.py" in rep.added
    assert (p / "tools" / "memlayer" / "compression.py").read_bytes() == (
        installer.HERE / "compression.py"
    ).read_bytes()


def test_uninstall_after_adopt_leaves_the_projects_own_hook_and_event_lists(
    tmp_path: Path,
) -> None:
    p = _copied_by_hand(tmp_path, FULL_PROFILE)
    installer.install(p, adopt=True)
    rep = installer.uninstall(p)
    assert not rep.errors, rep.errors
    s = _settings(p)
    assert s["hooks"]["SessionStart"] == [OWN_HOOK]
    for ev in ("UserPromptSubmit", "Stop", "PreCompact", "PostCompact", "SessionEnd"):
        assert s["hooks"][ev] == []  # the project's lists: emptied, never deleted
    assert s["autoCompactWindow"] == 300_000  # it was the project's, not ours
    assert not (p / "tools" / "memlayer" / "hooks.py").exists()


def test_adopt_into_a_fresh_project_is_a_plain_install(tmp_path: Path) -> None:
    p = _project(tmp_path)
    a = installer.install(p, adopt=True)
    q = _project(tmp_path, "second")
    b = installer.install(q)
    assert not a.errors and not b.errors and a.adopted == []
    assert sorted(_snapshot(p)) == sorted(_snapshot(q))


# ---------------------------------------------------------------- dry run
def test_dry_run_writes_nothing_and_names_what_it_would_write(tmp_path: Path) -> None:
    p = _project(tmp_path)
    (p / ".claude" / "settings.json").write_text(json.dumps({"hooks": {"Stop": [OWN_HOOK]}}))
    before = _snapshot(p)
    rep = installer.install(p, dry_run=True)
    assert not rep.errors and rep.changed and rep.dry_run
    assert ".claude/settings.json" in rep.added and "tools/memlayer/hooks.py" in rep.added
    assert _snapshot(p) == before
    real = installer.install(p)
    assert sorted(real.added) == sorted(rep.added)


# ---------------------------------------------------------------- source record, profile parts
def test_the_record_names_the_source(tmp_path: Path) -> None:
    p = _project(tmp_path)
    installer.install(p)
    src = json.loads((p / ".claude" / "memlayer-install.json").read_text())["source"]
    assert src["name"] == "memlayer" and src["version"] == installer.__version__
    if (SOURCE / ".git").exists():  # a clone: the commit too
        head = subprocess.run(
            ["git", "-C", str(SOURCE), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        assert src["commit"] == head


def test_a_new_project_gets_the_session_log_and_no_tests(tmp_path: Path) -> None:
    p = _project(tmp_path)
    installer.install(p)
    assert (p / "tools" / "memlayer" / "session_log.py").is_file()  # on by default
    assert not (p / "tools" / "memlayer" / "tests").exists()
    cmds = [h["command"] for lst in _settings(p)["hooks"].values() for e in lst for h in e["hooks"]]
    assert sum("session_log.py" in c for c in cmds) == 3
    assert "SessionEnd" in _settings(p)["hooks"]
    for sk in installer.SKILLS:
        assert (p / ".claude" / "skills" / sk / "SKILL.md").is_file()
    assert json.loads((p / ".claude" / "memlayer.json").read_text()) == {"version": 2}


def test_a_profile_with_the_session_log_off_gets_no_session_log(tmp_path: Path) -> None:
    """The project's own profile file is never rewritten: the part stays off."""
    p = _project(tmp_path)
    (p / ".claude" / "memlayer.json").write_text(json.dumps(PLAIN_PROFILE))
    assert not installer.install(p).errors
    assert not (p / "tools" / "memlayer" / "session_log.py").exists()
    cmds = [h["command"] for lst in _settings(p)["hooks"].values() for e in lst for h in e["hooks"]]
    assert not any("session_log.py" in c for c in cmds)
    assert "SessionEnd" not in _settings(p)["hooks"]
    assert json.loads((p / ".claude" / "memlayer.json").read_text()) == PLAIN_PROFILE


def test_profile_skills_pick_only_our_own_names(tmp_path: Path) -> None:
    p = _project(tmp_path)
    prof = {**PLAIN_PROFILE, "skills": ["memory-search", "../../outside", "another"]}
    (p / ".claude" / "memlayer.json").write_text(json.dumps(prof))
    installer.install(p)
    assert (p / ".claude" / "skills" / "memory-search" / "SKILL.md").is_file()
    assert not (p / ".claude" / "skills" / "memory-setup").exists()
    assert sorted(x.name for x in (p / ".claude" / "skills").iterdir()) == ["memory-search"]
    assert not (tmp_path / "outside").exists()


def test_installed_tests_carry_no_cache_files(tmp_path: Path) -> None:
    payload = installer._payload(FULL_PROFILE)
    tests = [k for k in payload if k.startswith("tools/memlayer/tests/")]
    assert "tools/memlayer/tests/conftest.py" in tests
    assert not any("__pycache__" in k or k.endswith(".pyc") for k in payload)


def test_session_log_hooks_merge_once_and_replace_a_plain_command(tmp_path: Path) -> None:
    plain = 'python3 "$CLAUDE_PROJECT_DIR/tools/memlayer/session_log.py" close'
    s = {"hooks": {"SessionEnd": [{"hooks": [{"type": "command", "command": plain}]}]}}
    merged, changes = installer.merge_settings(copy.deepcopy(s), "MEMLAYER_ENABLED", True)
    end = merged["hooks"]["SessionEnd"]
    assert len(end) == 1 and end[0]["hooks"][0]["command"] == installer.session_log_command("close")
    (ch,) = [c for c in changes if c["event"] == "SessionEnd"]
    assert ch["previous"] == plain
    again, more = installer.merge_settings(copy.deepcopy(merged), "MEMLAYER_ENABLED", True)
    assert again == merged and more == []
    back, warns = installer.unmerge_settings(copy.deepcopy(merged), changes, hooks_created=False)
    assert back["hooks"]["SessionEnd"] == s["hooks"]["SessionEnd"] and not warns


# ---------------------------------------------------------------- install.py
def _cli(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMLAYER_")}
    return subprocess.run(
        [sys.executable, "-I", str(INSTALL_PY), *args],
        capture_output=True,
        text=True,
        cwd=cwd,
        env=env,
        timeout=60,
    )


def test_install_py_installs_updates_and_uninstalls(tmp_path: Path) -> None:
    if not INSTALL_PY.is_file():
        pytest.skip("an installed copy carries no installer (only the source does)")
    p = _project(tmp_path)
    (p / ".claude" / "settings.json").write_text(json.dumps({"hooks": {"Stop": [OWN_HOOK]}}))
    before = _snapshot(p)
    r = _cli(str(p), cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (p / "tools" / "memlayer" / "hooks.py").is_file()
    again = _cli("install", str(p), cwd=tmp_path)
    assert again.returncode == 0 and "No change" in again.stdout
    v = _cli("version", cwd=tmp_path)
    assert v.returncode == 0 and installer.__version__ in v.stdout
    out = _cli("uninstall", str(p), cwd=tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr
    assert _snapshot(p) == before


def test_install_py_refuses_the_source_itself(tmp_path: Path) -> None:
    if not INSTALL_PY.is_file():
        pytest.skip("an installed copy carries no installer (only the source does)")
    r = _cli(str(SOURCE), cwd=tmp_path)
    assert r.returncode == 1 and "own repository" in r.stdout
