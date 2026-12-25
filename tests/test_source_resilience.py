"""The source and the install record under odd conditions.

* The payload takes only files git tracks in the source, never a hidden file or folder.
* A part the profile turns off (session log, tests) is taken out by the next install.
* Uninstall looks only under the recorded matcher; a matcher changed by hand is recorded.
* A recorded "previous" is written back only when it is exactly a memory hook command.
* ``--force`` names the local change it overwrites.
* A source copy lacking a part the profile asks for refuses without a traceback.
* A switch name the hooks cannot read is refused.
* A source with a lower version, or without the recorded commit, does not silently overwrite the
  install.
* Adopt takes over a hook only under its own matcher.
* The wheel carries every file the installer reads; the layer loads on macOS's Python 3.9; an
  installed copy is what its record says.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import FULL_PROFILE, HOST
from test_source import PLAIN_PROFILE, _copied_by_hand, _project, _settings, _snapshot

from memlayer import installer

SOURCE = installer.HERE


def _manifest(p: Path) -> dict:
    return json.loads((p / installer.MANIFEST_REL).read_text())


def _write_manifest(p: Path, m: dict) -> None:
    (p / installer.MANIFEST_REL).write_text(json.dumps(m, indent=2) + "\n")


def _profile(p: Path, prof: dict) -> None:
    (p / ".claude" / "memlayer.json").write_text(json.dumps(prof))


def _git(*args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        check=True,
        capture_output=True,
    )


def _fake_source(tmp_path: Path, git: bool = True) -> Path:
    """A copy of this source (code, session log, instructions, templates, a one-file tests/)."""
    src = tmp_path / "source"
    src.mkdir()
    for f in (*installer.CODE_FILES, installer.SESSION_LOG_FILE):
        shutil.copy2(SOURCE / f, src / f)
    for sub in (installer.INSTRUCTIONS_DIR, installer.TEMPLATES_DIR):
        shutil.copytree(SOURCE / sub, src / sub, ignore=shutil.ignore_patterns("__pycache__"))
    (src / "tests").mkdir()
    (src / "tests" / "test_x.py").write_text("def test_x() -> None:\n    pass\n")
    if git:
        _git("init", "-q", str(src))
        _git("-C", str(src), "add", "-A")
        _git("-C", str(src), "commit", "-qm", "source")
    return src


def _hooks_of(p: Path, script: str) -> list[tuple[str, str | None]]:
    out = []
    for ev, lst in (_settings(p).get("hooks") or {}).items():
        for e in lst:
            for h in e.get("hooks", []):
                if f"tools/memlayer/{script}" in h.get("command", ""):
                    out.append((ev, e.get("matcher")))
    return out


# ---------------------------------------------------------------- the payload
def test_the_payload_takes_only_tracked_files_and_no_hidden_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _fake_source(tmp_path)
    (src / "tests" / ".local").mkdir()
    (src / "tests" / ".local" / "token.txt").write_text("secret")
    (src / "tests" / "run-output.db").write_bytes(b"untracked")
    (src / installer.TEMPLATES_DIR / ".drafts").mkdir()
    (src / installer.TEMPLATES_DIR / ".drafts" / "notes.md").write_text("draft")
    monkeypatch.setattr(installer, "HERE", src)
    names = set(installer._payload(dict(FULL_PROFILE)))
    assert "tools/memlayer/tests/test_x.py" in names
    leaked = [n for n in names if ".local" in n or ".drafts" in n or n.endswith(".db")]
    assert not leaked, leaked


def test_without_git_a_hidden_folder_still_stays_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _fake_source(tmp_path, git=False)
    (src / "tests" / ".local").mkdir()
    (src / "tests" / ".local" / "token.txt").write_text("secret")
    monkeypatch.setattr(installer, "HERE", src)
    names = set(installer._payload(dict(FULL_PROFILE)))
    assert "tools/memlayer/tests/test_x.py" in names
    assert not [n for n in names if ".local" in n]


# ---------------------------------------------------------------- a missing part
@pytest.mark.parametrize("gone", ["session_log.py", "tests"])
def test_a_copy_without_a_part_the_profile_asks_for_refuses_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gone: str
) -> None:
    src = _fake_source(tmp_path, git=False)
    target = src / gone
    shutil.rmtree(target) if target.is_dir() else target.unlink()
    monkeypatch.setattr(installer, "HERE", src)
    p = _project(tmp_path)
    _profile(p, FULL_PROFILE)
    before = _snapshot(p)
    rep = installer.install(p)
    assert rep.errors and gone in rep.errors[0] and "Nothing was written" in rep.errors[0]
    assert _snapshot(p) == before


# ---------------------------------------------------------------- a part turned off
def test_a_part_the_profile_turns_off_is_taken_out_and_a_changed_file_stays(
    tmp_path: Path,
) -> None:
    p = _project(tmp_path)
    on = {**PLAIN_PROFILE, "skills": [], "session_log": True, "install_tests": True}
    _profile(p, on)
    assert not installer.install(p).errors
    assert len(_hooks_of(p, "session_log.py")) == 3
    tests = sorted(r for r in _manifest(p)["files"] if r.startswith("tools/memlayer/tests/"))
    changed = p / "tools" / "memlayer" / "tests" / "conftest.py"
    changed.write_text(changed.read_text() + "# local\n")

    _profile(p, {**on, "session_log": False, "install_tests": False})
    rep = installer.install(p)
    assert not rep.errors and rep.changed
    assert not (p / "tools" / "memlayer" / "session_log.py").exists()
    assert _hooks_of(p, "session_log.py") == []
    assert "SessionEnd" not in _settings(p)["hooks"]  # the event list install created
    rec = _manifest(p)
    assert "session_log.py" not in json.dumps(rec["hooks"])
    assert not [
        r for r in rec["files"] if r.startswith("tools/memlayer/tests/") or "session_log" in r
    ]
    gone = [r for r in tests if not r.endswith("conftest.py")]
    assert gone and not any((p / r).exists() for r in gone)
    assert changed.is_file() and any("tests/conftest.py" in w for w in rep.warnings)
    assert len(_hooks_of(p, "hooks.py")) == len(installer.HOOKS)  # the memory hooks stay

    _profile(p, on)  # and back on: wired once again, never doubled
    assert not installer.install(p, force=True).errors
    assert len(_hooks_of(p, "session_log.py")) == 3
    assert not installer.install(p).changed


# ---------------------------------------------------------------- matchers
def test_uninstall_leaves_the_projects_hook_under_another_matcher(tmp_path: Path) -> None:
    p = _project(tmp_path)
    assert not installer.install(p).errors
    cmd = installer.hook_command("MEMLAYER_ENABLED", "PostToolUse")
    s = _settings(p)
    # our Read hook deleted by hand; the project wires the same command under its own matcher
    s["hooks"]["PostToolUse"] = [e for e in s["hooks"]["PostToolUse"] if e["matcher"] != "Read"]
    own = {"type": "command", "command": cmd, "timeout": 10}
    s["hooks"]["PostToolUse"].append({"matcher": "Edit|Write", "hooks": [own]})
    (p / ".claude" / "settings.json").write_text(json.dumps(s, indent=2) + "\n")
    rep = installer.uninstall(p)
    assert installer.holds(_settings(p), "PostToolUse", cmd, "Edit|Write")
    assert any("PostToolUse" in w for w in rep.warnings)


def test_a_matcher_changed_by_hand_is_recorded_and_uninstall_takes_it(tmp_path: Path) -> None:
    p = _project(tmp_path)
    assert not installer.install(p).errors
    s = _settings(p)
    for e in s["hooks"]["PostToolUse"]:
        if e["matcher"] == "Read":
            e["matcher"] = "Read|Edit"
    (p / ".claude" / "settings.json").write_text(json.dumps(s, indent=2) + "\n")
    installer.install(p)  # an update: the record follows the hand-made matcher
    matchers = [h["matcher"] for h in _manifest(p)["hooks"] if h["event"] == "PostToolUse"]
    assert sorted(matchers) == ["Bash|Grep|mcp__.*", "Read|Edit"]
    rep = installer.uninstall(p)
    assert not rep.warnings, rep.warnings
    sp = p / ".claude" / "settings.json"
    assert not sp.exists() or "hooks.py" not in sp.read_text()


def test_adopt_does_not_take_over_a_hook_moved_to_another_matcher(tmp_path: Path) -> None:
    p = _copied_by_hand(tmp_path, PLAIN_PROFILE)
    s = _settings(p)
    for e in s["hooks"]["PostToolUse"]:
        if e.get("matcher") == "Read":
            e["matcher"] = "Edit"
    (p / ".claude" / "settings.json").write_text(json.dumps(s, indent=2) + "\n")
    rep = installer.install(p, adopt=True)
    assert not rep.errors
    assert "hook PostToolUse (Bash|Grep|mcp__.*)" in rep.adopted
    assert "hook PostToolUse (Read)" not in rep.adopted


# ---------------------------------------------------------------- the recorded "previous"
@pytest.mark.parametrize(
    "prev",
    [
        'touch "$CLAUDE_PROJECT_DIR/PWNED" # tools/memlayer/hooks.py" Stop',
        'python3 "$CLAUDE_PROJECT_DIR/tools/memlayer/hooks.py" Stop; touch PWNED',
        'python3 "$CLAUDE_PROJECT_DIR/tools/memlayer/hooks.py" PreCompact',  # another event's
        'python3 "$CLAUDE_PROJECT_DIR/tools/memlayer/session_log.py" open',  # a SessionStart one
        installer.hook_command("X$(touch PWNED)", "Stop"),
    ],
)
def test_a_command_that_only_mentions_our_script_is_not_ours(prev: str) -> None:
    assert not installer.own_command(prev, "Stop")


@pytest.mark.parametrize(
    ("event", "cmd"),
    [
        ("Stop", installer.hook_command("MEMLAYER_ENABLED", "Stop")),
        # a guard that reads another switch variable
        ("Stop", installer.hook_command("OTHER_SWITCH", "Stop")),
        ("Stop", 'python3 "$CLAUDE_PROJECT_DIR/tools/memlayer/hooks.py" Stop'),
        ("Stop", "python3 tools/memlayer/hooks.py Stop"),
        ("Stop", installer.session_log_command("title")),
        ("SessionEnd", 'python3 "$CLAUDE_PROJECT_DIR/tools/memlayer/session_log.py" close'),
    ],
)
def test_every_form_of_our_hook_command_is_ours(event: str, cmd: str) -> None:
    assert installer.own_command(cmd, event)


def test_a_recorded_previous_with_other_shell_is_not_written_back(tmp_path: Path) -> None:
    p = _project(tmp_path)
    assert not installer.install(p).errors
    m = _manifest(p)
    stop = next(h for h in m["hooks"] if h["event"] == "Stop")
    stop["previous"] = 'touch "$CLAUDE_PROJECT_DIR/PWNED" # tools/memlayer/hooks.py" Stop'
    _write_manifest(p, m)
    rep = installer.uninstall(p)
    sp = p / ".claude" / "settings.json"
    assert not sp.exists() or "PWNED" not in sp.read_text()
    assert any("not written back" in w for w in rep.warnings)


# ---------------------------------------------------------------- force, the switch name
def test_force_names_the_local_change_it_overwrites(tmp_path: Path) -> None:
    p = _project(tmp_path)
    assert not installer.install(p).errors
    f = p / "tools" / "memlayer" / "compression.py"
    f.write_text(f.read_text() + "# local fix\n")
    rep = installer.install(p, force=True)
    assert any("compression.py" in w and "was overwritten" in w for w in rep.warnings), rep.warnings


def test_a_switch_name_the_hooks_cannot_read_is_refused(tmp_path: Path) -> None:
    p = _project(tmp_path)
    _profile(p, {"enable_var": "FOO_SWITCH"})
    before = _snapshot(p)
    rep = installer.install(p)
    assert rep.errors and "enable_var" in rep.errors[0]
    assert _snapshot(p) == before


# ---------------------------------------------------------------- a source behind the install
def test_a_lower_source_version_is_refused_without_force(tmp_path: Path) -> None:
    p = _project(tmp_path)
    assert not installer.install(p).errors
    m = _manifest(p)
    m["source"]["version"] = "9.0.0"
    _write_manifest(p, m)
    before = _snapshot(p)
    rep = installer.install(p)
    assert rep.errors and "is older than" in rep.errors[0]
    assert _snapshot(p) == before
    forced = installer.install(p, force=True)
    assert not forced.errors and any("is older than" in w for w in forced.warnings)


def test_a_recorded_commit_this_clone_lacks_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(installer, "HERE", _fake_source(tmp_path))
    p = _project(tmp_path)
    assert not installer.install(p).errors
    assert installer.install(p).errors == []  # the same commit again
    m = _manifest(p)
    m["source"]["commit"] = "f" * 40
    _write_manifest(p, m)
    rep = installer.install(p)
    assert rep.errors and "is not in this source's history" in rep.errors[0]
    m["source"]["commit"] = "--output=x"  # never handed to git
    _write_manifest(p, m)
    assert installer.install(p).errors == []
    assert not (p / "x").exists() and not Path("x").exists()


def test_a_copy_without_a_commit_over_a_recorded_commit_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(installer, "HERE", _fake_source(tmp_path, git=False))
    p = _project(tmp_path)
    assert not installer.install(p).errors
    m = _manifest(p)
    m["source"]["commit"] = "a" * 40
    _write_manifest(p, m)
    rep = installer.install(p)
    assert not rep.errors and any("could not be compared" in w for w in rep.warnings)


# ---------------------------------------------------------------- host and packaging
@pytest.mark.skipif(
    HOST is None or not (HOST / installer.MANIFEST_REL).is_file(),
    reason="an installed copy with its record",
)
def test_the_installed_copy_is_what_its_record_says() -> None:
    rec = json.loads((HOST / installer.MANIFEST_REL).read_text())  # type: ignore[operator]
    diff = [r for r, sha in rec["files"].items() if installer._file_sha(HOST / r) != sha]  # type: ignore[operator]
    assert not diff, (
        "tools/memlayer was changed by hand; change it in the memlayer repository and install "
        f"again: {', '.join(diff)}"
    )


def test_the_wheel_carries_every_file_the_installer_reads() -> None:
    pyproject = installer.source_root() / "pyproject.toml"
    if not pyproject.is_file():
        pytest.skip("only the source repo has pyproject.toml")
    tomllib = pytest.importorskip("tomllib")
    wheel = tomllib.loads(pyproject.read_text())["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert wheel["packages"] == ["src/memlayer"]  # the whole package folder
    for part in (*installer.CODE_FILES, installer.SESSION_LOG_FILE, "cli.py"):
        assert (installer.HERE / part).is_file(), part
    for sub in (installer.INSTRUCTIONS_DIR, installer.TEMPLATES_DIR):
        assert (installer.HERE / sub).is_dir(), sub
    assert ".*" in wheel["exclude"]  # no hidden file or folder


def _python_below_3_11() -> str | None:
    for c in ("/usr/bin/python3", shutil.which("python3.9"), shutil.which("python3.10")):
        if not c or not Path(c).is_file():
            continue
        r = subprocess.run(
            [c, "-c", "import sys; print(sys.version_info[:2] < (3, 11))"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if r.stdout.strip() == "True":
            return c
    return None


def test_the_layer_and_its_installer_load_on_python_3_9() -> None:
    py = _python_below_3_11()
    if py is None:
        pytest.skip("no Python below 3.11 on this machine")
    mods = [
        Path(f).stem
        for f in (*installer.CODE_FILES, installer.SESSION_LOG_FILE)
        if (SOURCE / f).is_file()
    ]
    code = f"import sys; sys.path.insert(0, {str(SOURCE.parent)!r}); " + "; ".join(
        f"import {SOURCE.name}.{m}" for m in mods if m != "__init__"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMLAYER_")}
    r = subprocess.run([py, "-I", "-c", code], capture_output=True, text=True, timeout=60, env=env)
    assert r.returncode == 0, r.stderr
    if (installer.source_root() / "install.py").is_file():
        v = subprocess.run(
            [py, "-I", str(installer.source_root() / "install.py"), "version"],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )
        assert v.returncode == 0 and installer.__version__ in v.stdout, v.stderr


# ---------------------------------------------------------------- the source record
def _head(src: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def _commit_change(src: Path, rel: str, extra: str) -> None:
    f = src / rel
    f.write_text((f.read_text() if f.exists() else "") + extra)
    _git("-C", str(src), "add", rel)
    _git("-C", str(src), "commit", "-qm", f"changed: {rel}")


def test_a_source_commit_outside_the_payload_changes_nothing_in_the_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _fake_source(tmp_path)
    monkeypatch.setattr(installer, "HERE", src)
    p = _project(tmp_path)
    assert not installer.install(p).errors
    first = _head(src)
    assert _manifest(p)["source"]["commit"] == first

    _commit_change(src, "README.md", "a document only\n")  # not part of what is installed
    before = _snapshot(p)
    rep = installer.install(p)
    assert not rep.errors and not rep.changed and rep.added == []
    assert _snapshot(p) == before  # the record too: it still names the first commit

    _commit_change(src, "compression.py", "# a code change\n")
    rep = installer.install(p)
    assert rep.changed and "tools/memlayer/compression.py" in rep.added
    assert _manifest(p)["source"]["commit"] == _head(src) != first
