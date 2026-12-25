"""Installing the memory layer into another project and taking it out again.

* Hooks are MERGED into the project's ``.claude/settings.json``: other hooks and keys stay, a
  second install changes nothing, a memory hook of ours in another form is replaced in place
  (never doubled).
* ``autoCompactWindow`` is written only when missing.
* Uninstall takes back exactly what install added (a file changed since is kept and named).
* End to end: the installed hook runs in the new project, ``search`` finds a Markdown document
  of an extra source, uninstall leaves the project as it was.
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

from memlayer import installer, profile

REPO = profile.code_root()  # the checkout these tests run in (memlayer repo or the host project)
SOURCE = installer.HERE
EVENTS = ["SessionStart", "UserPromptSubmit", "PostToolUse", "Stop", "PreCompact", "PostCompact"]


def _project(tmp_path: Path, settings: dict | None = None, gitignore: str | None = None) -> Path:
    p = tmp_path / "project"
    (p / ".claude").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(p)], check=True)
    if settings is not None:
        (p / ".claude" / "settings.json").write_text(json.dumps(settings, indent=2))
    if gitignore is not None:
        (p / ".gitignore").write_text(gitignore)
    return p


def _settings(p: Path) -> dict:
    return json.loads((p / ".claude" / "settings.json").read_text())


def _memory_hooks(s: dict, event: str) -> list[str]:
    return [
        h["command"]
        for e in s.get("hooks", {}).get(event, [])
        for h in e.get("hooks", [])
        if "tools/memlayer/hooks.py" in h.get("command", "")
    ]


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(f.relative_to(root)): f.read_bytes()
        for f in sorted(root.rglob("*"))
        if f.is_file() and ".git" not in f.relative_to(root).parts
    }


OTHER = {
    "permissions": {"allow": ["Bash(ls:*)"]},
    "statusLine": {"type": "command", "command": "my-line"},
    "hooks": {
        "Stop": [{"hooks": [{"type": "command", "command": "echo other"}]}],
        "PostToolUse": [
            {"matcher": "Bash", "hooks": [{"type": "command", "command": "lint-hook"}]}
        ],
    },
}


# ---------------------------------------------------------------- install
def test_install_into_an_empty_project(tmp_path: Path) -> None:
    p = _project(tmp_path)
    rep = installer.install(p)
    assert not rep.errors, rep.errors
    for f in ("hooks.py", "common.py", "profile.py", "memory.py", "context.py", "observer.py"):
        assert (p / "tools" / "memlayer" / f).is_file(), f
    assert (p / "tools" / "memlayer" / "instructions" / "observer.md").is_file()
    assert not (p / "tools" / "memlayer" / "tests").exists()
    assert (p / "tools" / "memlayer" / "session_log.py").is_file()  # on by default
    for skill in ("memory-search", "memory-setup"):
        assert (p / ".claude" / "skills" / skill / "SKILL.md").is_file()
    s = _settings(p)
    for ev in EVENTS:
        assert _memory_hooks(s, ev), ev
    assert len(_memory_hooks(s, "PostToolUse")) == 2  # Bash|Grep|mcp and Read
    assert all("MEMLAYER_ENABLED" in c for ev in EVENTS for c in _memory_hooks(s, ev))
    assert s["autoCompactWindow"] == 300_000
    cfg = json.loads((p / ".claude" / "memlayer.json").read_text())
    assert cfg == {"version": 2}  # nothing nobody chose: a missing key is its default
    assert "/.memlayer/" in (p / ".gitignore").read_text().splitlines()
    assert (p / installer.MANIFEST_REL).is_file()


def test_install_keeps_other_hooks_and_keys(tmp_path: Path) -> None:
    p = _project(tmp_path, settings={**copy.deepcopy(OTHER), "autoCompactWindow": 200_000})
    installer.install(p)
    s = _settings(p)
    assert s["permissions"] == OTHER["permissions"]
    assert s["statusLine"] == OTHER["statusLine"]
    assert s["autoCompactWindow"] == 200_000  # present: untouched
    assert s["hooks"]["Stop"][0] == OTHER["hooks"]["Stop"][0]
    assert s["hooks"]["PostToolUse"][0] == OTHER["hooks"]["PostToolUse"][0]
    assert _memory_hooks(s, "Stop")


def test_second_install_changes_nothing(tmp_path: Path) -> None:
    p = _project(tmp_path, settings=copy.deepcopy(OTHER), gitignore="node_modules/\n")
    installer.install(p)
    before = _snapshot(p)
    rep = installer.install(p)
    assert _snapshot(p) == before
    assert not rep.changed


def test_a_plain_memory_hook_is_replaced_not_doubled_and_restored_on_uninstall(
    tmp_path: Path,
) -> None:
    plain = 'python3 "$CLAUDE_PROJECT_DIR/tools/memlayer/hooks.py" Stop'
    s0 = {"hooks": {"Stop": [{"hooks": [{"type": "command", "command": plain, "timeout": 10}]}]}}
    p = _project(tmp_path, settings=copy.deepcopy(s0))
    installer.install(p)
    cmds = _memory_hooks(_settings(p), "Stop")
    assert len(cmds) == 1 and cmds[0] != plain
    installer.uninstall(p)
    assert _settings(p) == s0


def test_install_refuses_broken_settings_and_writes_nothing(tmp_path: Path) -> None:
    p = _project(tmp_path)
    (p / ".claude" / "settings.json").write_text("{ // a comment\n }")
    before = _snapshot(p)
    rep = installer.install(p)
    assert rep.errors and "settings.json" in rep.errors[0]
    assert _snapshot(p) == before


def test_install_refuses_its_own_checkout(tmp_path: Path) -> None:
    rep = installer.install(REPO)
    assert rep.errors and not rep.changed


def test_install_refuses_a_path_leading_outside_the_project(tmp_path: Path) -> None:
    p = _project(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (p / "tools").symlink_to(outside, target_is_directory=True)
    rep = installer.install(p)
    assert rep.errors
    assert list(outside.iterdir()) == []


def test_full_profile_wiring(tmp_path: Path) -> None:
    """A fresh project with the full profile gets its hooks: the entry point first in every
    event, the session log's three hooks after it, nothing doubled on a second run."""
    p = _project(tmp_path)
    (p / ".claude" / "memlayer.json").write_text(json.dumps(FULL_PROFILE))
    rep = installer.install(p)
    assert not rep.errors, rep.errors
    s = _settings(p)
    for ev in EVENTS:
        assert s["hooks"][ev][0]["hooks"][0]["command"] == installer.hook_command(
            "MEMLAYER_ENABLED", ev
        )
    log = [
        (ev, e.get("matcher"), h["command"])
        for ev, lst in s["hooks"].items()
        for e in lst
        for h in e["hooks"]
        if "session_log.py" in h["command"]
    ]
    assert log == [
        ("SessionStart", "startup|resume", installer.session_log_command("open")),
        ("Stop", None, installer.session_log_command("title")),
        ("SessionEnd", None, installer.session_log_command("close")),
    ]
    assert (p / "tools" / "memlayer" / "session_log.py").is_file()
    assert (p / "tools" / "memlayer" / "tests" / "conftest.py").is_file()
    assert not (p / ".claude" / "skills").exists()  # the full profile lists no skills
    before = _snapshot(p)
    again = installer.install(p)
    assert not again.changed and _snapshot(p) == before


# ---------------------------------------------------------------- uninstall
def test_uninstall_takes_back_exactly_what_install_added(tmp_path: Path) -> None:
    p = _project(tmp_path, settings=copy.deepcopy(OTHER), gitignore="node_modules/\n")
    before = _snapshot(p)
    installer.install(p)
    notes = p / ".memlayer" / "observations" / "TEST"  # memory data written meanwhile
    notes.mkdir(parents=True)
    (notes / "observations.md").write_text("* note\n")
    rep = installer.uninstall(p)
    assert not rep.errors, rep.errors
    after = _snapshot(p)
    # data is never removed
    assert after.pop(".memlayer/observations/TEST/observations.md") == b"* note\n"
    assert {k: json.loads(v) if k.endswith(".json") else v for k, v in after.items()} == {
        k: json.loads(v) if k.endswith(".json") else v for k, v in before.items()
    }
    assert not (p / "tools").exists() and not (p / ".claude" / "skills").exists()
    assert any("Memory data was not deleted" in n and ".memlayer" in n for n in rep.notes)


def test_uninstall_keeps_files_changed_since(tmp_path: Path) -> None:
    p = _project(tmp_path)
    installer.install(p)
    skill = p / ".claude" / "skills" / "memory-search" / "SKILL.md"
    skill.write_text(skill.read_text() + "\nteam note\n")
    cfg = p / ".claude" / "memlayer.json"
    cfg.write_text(json.dumps({**profile.NEW_PROFILE, "extra_sources": ["docs/guide"]}))
    rep = installer.uninstall(p)
    assert skill.is_file() and cfg.is_file()
    assert any("SKILL.md" in w for w in rep.warnings) and any(
        "memlayer.json" in w for w in rep.warnings
    )
    assert not (p / "tools" / "memlayer" / "hooks.py").exists()


def test_uninstall_leaves_a_hook_someone_changed(tmp_path: Path) -> None:
    p = _project(tmp_path)
    installer.install(p)
    s = _settings(p)
    s["hooks"]["Stop"][0]["hooks"][0]["timeout"] = 99  # same command, changed by hand: still ours
    s["hooks"]["Stop"].append({"hooks": [{"type": "command", "command": "added-later"}]})
    (p / ".claude" / "settings.json").write_text(json.dumps(s))
    installer.uninstall(p)
    after = _settings(p)
    assert _memory_hooks(after, "Stop") == []
    assert after["hooks"]["Stop"] == [{"hooks": [{"type": "command", "command": "added-later"}]}]


def test_uninstall_keeps_a_changed_auto_compact_window(tmp_path: Path) -> None:
    p = _project(tmp_path)
    installer.install(p)
    s = _settings(p)
    s["autoCompactWindow"] = 250_000
    (p / ".claude" / "settings.json").write_text(json.dumps(s))
    installer.uninstall(p)
    assert _settings(p)["autoCompactWindow"] == 250_000


def test_uninstall_without_install_does_nothing(tmp_path: Path) -> None:
    p = _project(tmp_path, settings=copy.deepcopy(OTHER))
    before = _snapshot(p)
    rep = installer.uninstall(p)
    assert rep.errors and _snapshot(p) == before


# ---------------------------------------------------------------- end to end
def _clean_env(**extra: str) -> dict[str, str]:
    e = {k: v for k, v in os.environ.items() if not k.startswith("MEMLAYER_")}
    e.pop("CLAUDE_JOB_DIR", None)
    e.update(extra)
    return e


def _hook(p: Path, event: str, payload: dict, env: dict[str, str]) -> subprocess.CompletedProcess:
    s = _settings(p)
    (cmd,) = [c for c in _memory_hooks(s, event)][:1]
    return subprocess.run(
        ["sh", "-c", cmd],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env={**env, "CLAUDE_PROJECT_DIR": str(p)},
        timeout=60,
    )


def test_end_to_end_install_hook_search_uninstall(tmp_path: Path) -> None:
    p = _project(tmp_path, settings=copy.deepcopy(OTHER), gitignore="node_modules/\n")
    before = _snapshot(p)
    py = sys.executable
    out = subprocess.run(
        [py, str(SOURCE / "memory.py"), "install", str(p)],
        capture_output=True,
        text=True,
        env=_clean_env(),
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    env = _clean_env(MEMLAYER_EMBED="off")
    cli = [py, str(p / "tools" / "memlayer" / "memory.py")]
    # off until the person turns it on: the hook exits before python
    off = _hook(p, "SessionStart", {"session_id": "abc12345", "source": "startup"}, env)
    assert off.returncode == 0 and off.stdout == ""
    on = subprocess.run([*cli, "on"], capture_output=True, text=True, env=env, timeout=30)
    assert on.returncode == 0, on.stderr
    local = json.loads((p / ".claude" / "settings.local.json").read_text())
    assert local["env"] == {"MEMLAYER_ENABLED": "1"}
    assert "statusline.py" in local["statusLine"]["command"]
    started = _hook(
        p, "SessionStart", {"session_id": "abc12345", "source": "startup"}, {**env, **local["env"]}
    )
    assert started.returncode == 0, started.stderr
    ctx = json.loads(started.stdout)["hookSpecificOutput"]["additionalContext"]
    assert "session s-abc12345" in ctx and "memory-search" in ctx
    # an extra source with a sample domain document
    (p / "docs" / "guide").mkdir(parents=True)
    (p / "docs" / "guide" / "product.md").write_text(
        "# Product rules\n\n## Stock\n\nA sold-out product shows stock 0 and a badge.\n"
    )
    cfg = p / ".claude" / "memlayer.json"
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "extra_sources": ["docs/guide"]}))
    found = subprocess.run(
        [*cli, "search", "stock badge"], capture_output=True, text=True, env=env, timeout=60
    )
    assert found.returncode == 0, found.stderr
    assert (
        "[document ·" in found.stdout and str(p / "docs" / "guide" / "product.md") in found.stdout
    )
    # take it out again: the person's switch and status line first, then the project
    gone = subprocess.run(
        [py, str(SOURCE / "memory.py"), "uninstall", str(p)],
        capture_output=True,
        text=True,
        env=_clean_env(),
        timeout=60,
    )
    assert gone.returncode == 0, gone.stderr
    after = _snapshot(p)
    for k in list(after):
        if k.startswith((".memlayer/", "docs/")):
            after.pop(k)
    assert after.pop(".claude/memlayer.json", None) is not None  # changed by hand: kept
    assert {k: json.loads(v) if k.endswith(".json") else v for k, v in after.items()} == {
        k: json.loads(v) if k.endswith(".json") else v for k, v in before.items()
    }


def test_activation_takes_on_and_off_and_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from memlayer import activation

    local = tmp_path / ".claude" / "settings.local.json"
    switch = tmp_path / "data" / "enabled"
    monkeypatch.setattr(activation, "settings_path", lambda root=None: local)
    monkeypatch.setattr(activation.common, "switch_file", lambda: switch)
    assert activation.main(["on"]) == 0
    assert "Memory layer on:" in capsys.readouterr().out
    assert switch.is_file() and "Memory layer on" in switch.read_text()
    assert activation.main(["off"]) == 0
    assert "Memory layer off:" in capsys.readouterr().out
    assert not switch.is_file() and (switch.parent / "disabled").is_file()
    assert activation.main(["open"]) == 2
    assert "usage: activation.py on|off" in capsys.readouterr().err


# ---------------------------------------------------------------- whose status line
def _local(tmp_path: Path, command: str) -> Path:
    local = tmp_path / ".claude" / "settings.local.json"
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(json.dumps({"statusLine": {"type": "command", "command": command}}))
    return local


@pytest.mark.parametrize(
    "command",
    [
        "python3 ~/bin/statusline.py --mine",  # the person's own script with our file's name
        # our path inside a longer command: theirs
        'python3 "$CLAUDE_PROJECT_DIR/tools/memlayer/statusline.py" | ~/bin/colours',
        'python3 "$CLAUDE_PROJECT_DIR/tools/memlayer/statusline.py"; ~/bin/more',
        'python3  "$CLAUDE_PROJECT_DIR/tools/memlayer/statusline.py"',  # not byte for byte ours
    ],
)
def test_a_status_line_of_the_person_survives_turn_on_and_remove(
    tmp_path: Path, command: str
) -> None:
    from memlayer import activation

    local = _local(tmp_path, command)
    switch = tmp_path / "data" / "enabled"
    activation.turn_on(local, switch, "MEMLAYER_ENABLED")
    d = json.loads(local.read_text())
    assert d["statusLine"] == {"type": "command", "command": command}
    assert d["env"] == {"MEMLAYER_ENABLED": "1"}
    assert activation.remove(local) is True  # the switch goes, the status line stays
    assert json.loads(local.read_text()) == {"statusLine": {"type": "command", "command": command}}
    assert activation.remove(local) is False


def test_our_status_line_is_removed_by_remove_and_uninstall(tmp_path: Path) -> None:
    from memlayer import activation

    command = activation.status_command()
    local = _local(tmp_path, command)
    assert activation.remove(local) is True
    assert not local.exists()  # nothing else was in the file
    # through uninstall, with a key of the person's own next to it
    p = _project(tmp_path / "proj")
    installer.install(p)
    mine = {"permissions": {"allow": ["Bash(ls:*)"]}}
    local = p / ".claude" / "settings.local.json"
    local.write_text(json.dumps({**mine, "statusLine": {"type": "command", "command": command}}))
    rep = installer.uninstall(p)
    assert not rep.errors and json.loads(local.read_text()) == mine
