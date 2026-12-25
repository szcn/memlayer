"""The Claude Code plugin: which project a call belongs to, when memory is on, one executor, and
the package as it is built (launcher, bundled runtime, hooks, the thirteen commands)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import fake_embed

from memlayer import __version__, common, plugin

REPO = Path(__file__).resolve().parent.parent
TEMPLATE = REPO / "plugin"
COMMANDS = (
    "setup", "status", "search", "settings", "profile", "sessions", "board", "progress", "recall",
    "reindex", "doctor", "enable", "disable",
)  # fmt: skip


@pytest.fixture
def bare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No memlayer variable, a home of the test's own, and a place for projects."""
    keep = {"MEMLAYER_MODEL_CACHE"}
    for k in list(os.environ):
        if k.startswith(("MEMLAYER_", "CLAUDE_")) and k not in keep:
            monkeypatch.delenv(k)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MEMLAYER_EMBED", "off")
    return tmp_path


def _project(base: Path, name: str = "proj", git: bool = True) -> Path:
    p = base / name
    p.mkdir(parents=True)
    if git:
        (p / ".git").mkdir()
    return p


def _hook(event: str, inp: dict, capsys: pytest.CaptureFixture[str]) -> str:
    import io

    old = sys.stdin
    sys.stdin = io.StringIO(json.dumps(inp))
    try:
        assert plugin.main(["hook", event]) == 0
    finally:
        sys.stdin = old
    return capsys.readouterr().out


# ---------------------------------------------------------------- which project
def test_a_subfolder_belongs_to_its_project(bare: Path) -> None:
    p = _project(bare, "my project")  # a space in the path
    deep = p / "src" / "a b"
    deep.mkdir(parents=True)
    assert plugin.find_project(deep) == (p.resolve(), True)


def test_a_worktree_belongs_to_its_main_checkout(bare: Path) -> None:
    main = _project(bare, "main")
    wt = bare / "wt"
    (main / ".git" / "worktrees" / "wt").mkdir(parents=True)
    wt.mkdir()
    (wt / ".git").write_text(f"gitdir: {main / '.git' / 'worktrees' / 'wt'}\n")
    assert plugin.find_project(wt / ".")[0] == main
    plugin.prepare(wt)
    assert common.data_dir() == main / ".memlayer"  # one memory for the checkout and its worktrees


def test_a_folder_without_git_is_its_own_project(bare: Path) -> None:
    p = _project(bare, "notes", git=False)
    assert plugin.find_project(p) == (p.resolve(), True)
    (p / ".memlayer").mkdir()
    sub = p / "x"
    sub.mkdir()
    assert plugin.find_project(sub) == (p.resolve(), True)  # its data root marks it from then on


def test_a_link_to_a_project_is_that_project(bare: Path) -> None:
    p = _project(bare, "real")
    link = bare / "link"
    link.symlink_to(p)
    assert plugin.find_project(link)[0] == p.resolve()


def test_home_and_root_are_never_a_project_by_themselves(bare: Path) -> None:
    home = Path.home()
    (home / ".git").mkdir()  # even a home under git (dotfiles)
    assert plugin.find_project(home) == (home.resolve(), False)
    assert plugin.find_project(Path("/"))[1] is False
    plugin.prepare(home)
    assert common.enabled() is False
    assert plugin.enabled_why()[1].startswith("this folder is not a project")
    assert not (home / ".memlayer").exists()
    print(plugin.enable(home.resolve()))  # the person's own step turns it on even there
    assert common.enabled() is True


def test_two_projects_keep_two_memories(bare: Path) -> None:
    a, b = _project(bare, "a"), _project(bare, "b")
    plugin.prepare(a)
    from memlayer import features

    features.progress_add("QA", "only in a")
    assert (a / ".memlayer" / "progress" / "QA.md").is_file()
    plugin.prepare(b)
    assert common.data_dir() == b / ".memlayer"
    assert features.progress_list() == [] and not (b / ".memlayer" / "progress").exists()


# ---------------------------------------------------------------- on / off
def test_memory_is_on_by_default_and_the_first_start_prepares_the_data_root(
    bare: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    p = _project(bare)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(p))
    out = json.loads(
        _hook("SessionStart", {"session_id": "11111111-aaaa", "source": "startup"}, capsys)
    )
    assert out["systemMessage"].startswith("[Memory layer · first use")  # said before recording
    data = p / ".memlayer"
    assert (data / "layout").read_text() == "2\n" and (data / ".gitignore").read_text() == "*\n"
    assert not (p / ".claude").exists()  # no settings file, no profile file written unasked
    assert plugin.status(p)["enabled_reason"].startswith("on by default")


def test_disable_stops_everything_and_deletes_nothing(
    bare: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    p = _project(bare)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(p))
    monkeypatch.chdir(p)
    assert plugin.main(["progress", "add", "a line that stays"]) == 0
    assert plugin.main(["disable"]) == 0
    assert "Nothing was deleted" in capsys.readouterr().out
    before = sorted(str(f.relative_to(p)) for f in (p / ".memlayer").rglob("*"))
    for event in plugin.HOOK_EVENTS:
        assert _hook(event, {"session_id": "11111111-aaaa", "source": "startup"}, capsys) == ""
    for event in plugin.LOG_EVENTS:
        assert plugin.main(["hook-log", event]) == 0
    assert sorted(str(f.relative_to(p)) for f in (p / ".memlayer").rglob("*")) == before
    assert "a line that stays" in (p / ".memlayer" / "progress").glob("*.md").__next__().read_text()
    st = plugin.status(p)
    assert st["enabled"] is False and "on purpose" in st["enabled_reason"]
    assert plugin.main(["enable"]) == 0  # and back, by the person's own step only
    assert plugin.status(p)["enabled"] is True


def test_the_environment_can_turn_it_off(bare: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = _project(bare)
    monkeypatch.setenv("MEMLAYER_ENABLED", "0")
    plugin.prepare(p)
    assert common.enabled() is False
    assert "MEMLAYER_ENABLED=0" in plugin.enabled_why()[1]


# ---------------------------------------------------------------- one executor
def test_a_classic_install_keeps_the_plugin_hooks_silent(
    bare: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from memlayer import installer

    p = _project(bare)
    (p / "tools" / "memlayer").mkdir(parents=True)
    (p / "tools" / "memlayer" / "hooks.py").write_text("# the classic install's entry point\n")
    wired = {
        "hooks": {
            "Stop": [
                {"hooks": [{"type": "command", "command": installer.hook_command("X", "Stop")}]}
            ]
        }
    }
    (p / ".claude").mkdir(exist_ok=True)
    (p / installer.SETTINGS_REL).write_text(json.dumps(wired))
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(p))
    for event in (*plugin.HOOK_EVENTS, *plugin.LOG_EVENTS):
        kind = "hook-log" if event in plugin.LOG_EVENTS else "hook"
        assert plugin.main([kind, event]) == 0
    assert capsys.readouterr().out == ""  # no second context, no second observation
    assert not (p / ".memlayer").exists()
    st = plugin.status(p)
    assert st["executor"] == "classic install" and "one executor" in plugin.status_text(st)
    # that install is off until this person switches it on — status must not say "on"
    assert st["enabled"] is False and "not switched on for you" in st["enabled_reason"]


def test_classic_files_without_hooks_do_not_silence_the_plugin(
    bare: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A copy of the classic code that nothing is wired to runs nothing; the plugin
    is then the executor, or the project would have none."""
    p = _project(bare)
    (p / "tools" / "memlayer").mkdir(parents=True)
    (p / "tools" / "memlayer" / "hooks.py").write_text("# left behind, no hooks wired\n")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(p))
    assert plugin.main(["hook", "SessionStart"]) == 0
    assert (p / ".memlayer").is_dir()  # the plugin worked
    st = plugin.status(p)
    assert st["executor"] == "plugin" and plugin.classic_files(p) == "tools/memlayer/hooks.py"


def test_disable_wins_over_an_environment_that_says_on(
    bare: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """After /memlayer:disable nothing is recorded, whatever MEMLAYER_ENABLED says."""
    from memlayer import common

    p = _project(bare)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(p))
    monkeypatch.setenv("MEMLAYER_ENABLED", "1")
    assert plugin.main(["disable"]) == 0
    capsys.readouterr()
    assert common.enabled() is False
    on, why = plugin.enabled_why()
    assert on is False and "on purpose" in why
    assert plugin.main(["hook", "SessionStart"]) == 0
    assert capsys.readouterr().out == ""
    assert not (p / ".memlayer" / "observations").exists()


def test_a_view_does_not_call_an_unreached_embedding_runtime_ready(
    bare: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing ever answered and no failure mark exists: that is not "ready"."""
    from memlayer import retrieval

    p = _project(bare)
    plugin.prepare(p)
    monkeypatch.setenv("MEMLAYER_EMBED", "on")
    monkeypatch.setattr(retrieval, "runtime_models", lambda timeout=1.0: None)
    st = retrieval.status(readonly=True)
    assert st["preferred"] == "standard" and st["active"] == "lite"
    assert st["embedding"]["ok"] is False and "not answering" in st["fallback_reason"]
    monkeypatch.setattr(retrieval, "runtime_models", lambda timeout=1.0: ["other:latest"])
    assert "is not installed" in retrieval.status(readonly=True)["fallback_reason"]
    monkeypatch.setattr(retrieval, "runtime_models", lambda timeout=1.0: ["bge-m3:latest"])
    st = retrieval.status(readonly=True)
    assert st["active"] == "standard" and st["embedding"]["ok"] is True


def test_setup_with_a_broken_profile_says_so(
    bare: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unreadable profile is named, not a KeyError."""
    p = _project(bare)
    (p / ".claude").mkdir(exist_ok=True)
    (p / ".claude" / "memlayer.json").write_text("{ not json")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(p))
    plugin.main(["setup"])
    out = capsys.readouterr()
    assert "KeyError" not in out.out + out.err
    assert "cannot be read" in out.out


# ---------------------------------------------------------------- never in the way
def test_a_hook_never_fails_the_session(
    bare: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    p = _project(bare)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(p))
    import io

    monkeypatch.setattr(sys, "stdin", io.StringIO("{ not json"))
    assert plugin.main(["hook", "UserPromptSubmit"]) == 0
    assert plugin.main(["hook", "NoSuchEvent"]) == 0
    assert plugin.main(["hook"]) == 0
    monkeypatch.setattr(plugin, "classic_install", lambda root: 1 / 0)
    assert plugin.main(["hook", "Stop"]) == 0
    assert capsys.readouterr().out == ""


def test_a_sqlite_without_search_pauses_memory_with_a_short_note(
    bare: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    p = _project(bare)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(p))
    monkeypatch.setattr(plugin, "sqlite_check", lambda: (False, "SQLite 3.8: no such module: fts5"))
    out = json.loads(_hook("SessionStart", {"session_id": "1", "source": "startup"}, capsys))
    paused = "Memlayer is paused: SQLite 3.8: no such module: fts5. Run /memlayer:doctor."
    assert out == {"systemMessage": paused}
    monkeypatch.chdir(p)
    assert plugin.main(["search", "x"]) == 3
    assert plugin.main(["setup"]) == 1 and "cannot run here" in capsys.readouterr().out


def test_this_runtimes_sqlite_really_searches() -> None:
    ok, detail = plugin.sqlite_check()
    assert ok and "unicode61 and trigram search work" in detail


# ---------------------------------------------------------------- commands
def test_commands_run_from_a_subfolder(
    bare: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    p = _project(bare)
    sub = p / "a" / "b"
    sub.mkdir(parents=True)
    monkeypatch.chdir(sub)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "22222222-bbbb")
    assert plugin.main(["status", "--json"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["project"] == str(p.resolve()) and st["plugin_version"] == __version__
    assert st["retrieval"]["preferred"] == "standard" and st["retrieval"]["active"] == "lite"
    assert "turned off by the person" in st["retrieval"]["fallback_reason"]
    assert plugin.main(["setup", "lite"]) == 0
    text = capsys.readouterr().out
    assert "Preferred: lite · active now: lite" in text and "lite      works now" in text
    assert json.loads((p / ".claude" / "memlayer.json").read_text())["retrieval_profile"] == "lite"
    assert plugin.main(["session", "QA"]) == 0
    assert plugin.main(["progress", "add", "query pipeline built"]) == 0
    assert plugin.main(["board", "post", "hello board"]) == 0
    assert plugin.main(["sessions"]) == 0 and "QA" in capsys.readouterr().out
    assert plugin.main(["settings", "reflection", "off"]) == 0
    assert plugin.main(["recall"]) == 0
    out = capsys.readouterr().out
    assert "query pipeline built" in out and "progress/QA.md" in out  # with its source
    assert "memlayer search" in out and "tools/memlayer" not in out  # the plugin's own command
    assert plugin.main(["recall", "what happened to the query pipeline?"]) == 0
    assert "/memlayer:search" in capsys.readouterr().out
    assert plugin.main(["reindex", "--seconds", "1"]) == 0
    out = capsys.readouterr().out
    assert "Index update:" in out and "preview" not in out  # Lite: no vectors to re-embed
    assert plugin.main(["nosuch"]) == 2 and plugin.main([]) == 0
    assert plugin.main(["setup", "turbo"]) == 2


# ---------------------------------------------------------------- the package's source
def test_the_manifest_hooks_and_skills_are_what_the_platform_reads() -> None:
    manifest = json.loads((TEMPLATE / "memlayer/.claude-plugin/plugin.json").read_text())
    assert manifest["name"] == "memlayer" and manifest["version"] == __version__
    assert manifest["license"] == "MIT"  # LICENSE at the root
    assert "Copyright (c) 2026 Sezai Can" in (REPO / "LICENSE").read_text()
    market = json.loads((TEMPLATE / "marketplace/.claude-plugin/marketplace.json").read_text())
    assert market["name"] == "szcn"
    assert market["plugins"] == [
        {
            "name": "memlayer",
            "source": "./plugins/memlayer",
            "description": market["plugins"][0]["description"],
            "version": __version__,
        }
    ]
    hooks = json.loads((TEMPLATE / "memlayer/hooks/hooks.json").read_text())["hooks"]
    seen = set()
    for event, groups in hooks.items():
        for g in groups:
            for h in g["hooks"]:
                assert (
                    h["type"] == "command" and h["command"] == "${CLAUDE_PLUGIN_ROOT}/bin/memlayer"
                )
                assert h["args"][0] in ("hook", "hook-log") and h["timeout"] <= 60
                seen.add((event, h["args"][0], h["args"][1]))
    from memlayer import installer

    classic = {(ev, "hook", ev) for ev, _, _ in installer.HOOKS}
    classic |= {(ev, "hook-log", arg) for ev, _, arg in installer.SESSION_LOG_HOOKS}
    assert seen == classic  # the same hook inventory as the classic install, nothing twice
    assert all(h[2] in (*plugin.HOOK_EVENTS, *plugin.LOG_EVENTS) for h in seen)


def _build_script():
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import build_plugin
    finally:
        sys.path.pop(0)
    return build_plugin


def test_the_repository_is_a_marketplace_that_points_at_this_versions_release_zip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/plugin marketplace add szcn/memlayer` reads the repository's own marketplace file: the
    same name as the local one, one entry, the release zip of this version pinned by SHA-256."""
    build_plugin = _build_script()
    catalog = json.loads((REPO / ".claude-plugin" / "marketplace.json").read_text())
    assert catalog["name"] == "szcn" and catalog["owner"] == {"name": "szcn"}
    (entry,) = catalog["plugins"]
    assert entry["name"] == "memlayer" and entry["version"] == __version__
    source = entry["source"]
    assert set(source) == {"source", "url", "sha256"} and source["source"] == "archive"
    assert source["url"] == build_plugin.archive_url(__version__)
    assert source["url"] == (
        "https://github.com/szcn/memlayer/releases/download/"
        f"v{__version__}/memlayer-{__version__}-macos-arm64.zip"
    )
    assert len(source["sha256"]) == 64 and set(source["sha256"]) <= set("0123456789abcdef")
    assert set(source["sha256"]) != {"0"}  # a real digest, not a placeholder
    # --pin rewrites exactly that entry, and nothing else of the file
    copy = tmp_path / "marketplace.json"
    copy.write_text(json.dumps(catalog))
    monkeypatch.setattr(build_plugin, "CATALOG", copy)
    monkeypatch.setattr(build_plugin, "REPO", tmp_path)
    build_plugin.pin("9.9.9", "ab" * 32)
    pinned = json.loads(copy.read_text())
    assert pinned["plugins"][0]["source"] == {
        "source": "archive",
        "url": build_plugin.archive_url("9.9.9"),
        "sha256": "ab" * 32,
    }
    assert pinned["plugins"][0]["version"] == "9.9.9"
    pinned["plugins"][0].update(source=source, version=__version__)
    assert pinned == catalog


def test_the_thirteen_commands_each_have_a_working_skill() -> None:
    skills = TEMPLATE / "memlayer" / "skills"
    assert sorted(d.name for d in skills.iterdir()) == sorted(COMMANDS)
    launcher = '"${CLAUDE_PLUGIN_ROOT}/bin/memlayer"'
    backend = {"sessions": ("sessions", "session"), "enable": ("enable", "notice")}
    for name in COMMANDS:
        text = (skills / name / "SKILL.md").read_text()
        head = text.split("---")[1]
        assert "description:" in head and f"allowed-tools: Bash({launcher} {name} *)" in head
        # only this skill's own subcommands are pre-approved, never "anything"
        assert (
            f"Bash({launcher} *)" not in head and "download" not in head.split("allowed-tools:")[1]
        )
        assert "\nname:" not in head  # only /memlayer:<name>: no bare command is claimed
        for word in backend.get(name, (name,)):
            assert f"{launcher} {word}" in text, (name, word)  # … and it calls a real command
            assert word in plugin.USAGE or word in plugin.PASS_THROUGH
    assert os.access(TEMPLATE / "memlayer" / "bin" / "memlayer", os.X_OK)


# ---------------------------------------------------------------- the built package
@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The package built for real, with the bundled runtime when its pinned archive is at hand
    (the build cache); a slim one otherwise."""
    build_plugin = _build_script()
    out = tmp_path_factory.mktemp("dist")
    tarball = REPO / ".build-cache" / build_plugin.RUNTIME["file"]
    market = build_plugin.build(out, tarball.is_file(), tarball, REPO / ".build-cache")
    return market / "plugins" / "memlayer"


def _run(package: Path, cwd: Path, home: Path, *args: str, stdin: str = "", **env: str):
    """The launcher in an environment with nothing but the system's own folders."""
    e = {"HOME": str(home), "PATH": "/usr/bin:/bin", **env}
    return subprocess.run(  # noqa: S603
        [str(package / "bin" / "memlayer"), *args],
        cwd=cwd, env=e, input=stdin, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip


def test_the_built_package_is_complete_and_checksummed(package: Path) -> None:
    import hashlib

    for rel in (
        ".claude-plugin/plugin.json", "hooks/hooks.json", "bin/memlayer", "lib/memlayer/plugin.py",
        "lib/memlayer/instructions", "THIRD-PARTY-NOTICES.md", "BUILD.json", "SHA256SUMS",
    ):  # fmt: skip
        assert (package / rel).exists(), rel
    assert (package.parent.parent / ".claude-plugin" / "marketplace.json").is_file()
    assert not list(package.rglob("__pycache__"))
    rows = (package / "SHA256SUMS").read_text().splitlines()
    listed = {r.split("  ", 1)[1] for r in rows}
    real = {
        p.relative_to(package).as_posix()
        for p in package.rglob("*")
        if p.is_file() and not p.is_symlink() and p.name != "SHA256SUMS"
    }
    assert listed == real
    for row in rows[:: max(1, len(rows) // 25)]:
        digest, rel = row.split("  ", 1)
        assert hashlib.sha256((package / rel).read_bytes()).hexdigest() == digest
    notices = (package / "THIRD-PARTY-NOTICES.md").read_text()
    assert "bge-reranker-v2-m3 (Apache-2.0)" in notices  # attribution for what is not bundled
    assert (package / "LICENSE").read_text() == (REPO / "LICENSE").read_text()


def test_lite_search_works_from_the_package_with_no_model_and_no_network(
    package: Path, tmp_path: Path
) -> None:
    """The acceptance case: a machine with no Python of its own to speak of, no Homebrew, no
    sqlite3 command, no Ollama; a read-only plugin folder; a project path with a space."""
    if not (package / "runtime" / "python" / "bin" / "python3").is_file():
        pytest.skip(
            "the pinned runtime archive is not in .build-cache (run scripts/build_plugin.py)"
        )
    home = tmp_path / "home"
    proj = tmp_path / "my project"
    (proj / ".git").mkdir(parents=True)
    (proj / "deep" / "er").mkdir(parents=True)
    home.mkdir()
    for p in [package, *package.rglob("*")]:
        if not p.is_symlink():
            p.chmod(p.stat().st_mode & ~0o222)  # a read-only cache
    try:
        before = sorted(p.as_posix() for p in package.rglob("*"))
        off = {
            "MEMLAYER_RETRIEVAL_PROFILE": "lite",
            "MEMLAYER_OLLAMA_URL": "http://127.0.0.1:9/api/embed",
        }
        r = _run(package, proj / "deep" / "er", home, "status", "--json", **off)
        assert r.returncode == 0, r.stderr
        st = json.loads(r.stdout)
        assert st["runtime"]["bundled"] is True and st["runtime"]["sqlite_ok"] is True
        assert st["runtime"]["python_path"].startswith(str(package.resolve()))
        assert st["project"] == str(proj.resolve()) and st["retrieval"]["active"] == "lite"
        obs = proj / ".memlayer" / "observations" / "QA"
        start = '{"session_id": "33333333-cccc", "source": "startup"}'
        r = _run(
            package,
            proj,
            home,
            "hook",
            "SessionStart",
            stdin=start,
            CLAUDE_PROJECT_DIR=str(proj),
            **off,
        )
        assert r.returncode == 0 and "first use" in json.loads(r.stdout)["systemMessage"]
        obs.mkdir(parents=True, exist_ok=True)
        (obs / "observations.md").write_text(
            "Date: 2026-12-20\n* 🔴 (10:00) Faturalama zaman aşımı 30 saniyeye çıkarıldı\n"
            "* 🔴 (10:01) get_user_by_id önbelleğe alındı\n",
            encoding="utf-8",
        )
        r = _run(package, proj / "deep", home, "search", "zaman aşımından", **off)
        assert r.returncode == 0, r.stderr
        assert "30 saniyeye" in r.stdout and "source:" in r.stdout
        assert "Retrieval profile: lite · ranked by rank fusion (RRF)" in r.stdout
        r = _run(package, proj, home, "search", "user_by", "--json", **off)
        assert "get_user_by_id" in json.loads(r.stdout)[0]["text"]
        assert sorted(p.as_posix() for p in package.rglob("*")) == before  # nothing written there
        r = _run(
            package, proj, home, "hook", "Stop", stdin="{ broken", CLAUDE_PROJECT_DIR=str(proj)
        )
        assert r.returncode == 0 and r.stdout == ""
    finally:
        for p in [package, *package.rglob("*")]:
            if not p.is_symlink():
                p.chmod(p.stat().st_mode | 0o200)


def test_the_launcher_works_through_links_and_without_a_path(package: Path, tmp_path: Path) -> None:
    if not (package / "runtime").exists():
        pytest.skip("needs the bundled runtime")
    home, proj, links = tmp_path / "home", tmp_path / "proj", tmp_path / "my links"
    for d in (home, proj / ".git", links):
        d.mkdir(parents=True)
    (links / "ml").symlink_to(package / "bin" / "memlayer")
    (links / "ml2").symlink_to("ml")  # a relative link to a link
    env = {"HOME": str(home), "PATH": ""}
    r = subprocess.run(  # noqa: S603
        [str(links / "ml2"), "status", "--json"],
        cwd=proj, env=env, capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["runtime"]["bundled"] is True


def test_an_updated_plugin_keeps_the_projects_memory(package: Path, tmp_path: Path) -> None:
    """The plugin folder changes with every version; the project's data does not live there."""
    import shutil

    home, proj = tmp_path / "home", tmp_path / "proj"
    (proj / ".git").mkdir(parents=True)
    home.mkdir()
    if not (package / "runtime").exists() and not shutil.which("python3"):
        pytest.skip("no runtime to run the slim package with")
    assert (
        _run(
            package, proj, home, "progress", "add", "a note of version one", "--session", "QA"
        ).returncode
        == 0
    )
    newer = tmp_path / "cache" / "memlayer" / "9.9.9"
    shutil.copytree(package, newer, symlinks=True)
    r = _run(newer, proj, home, "progress", "show", "--session", "QA")
    assert r.returncode == 0 and "a note of version one" in r.stdout
    assert _run(newer, proj, home, "disable").returncode == 0
    r = _run(package, proj, home, "status")  # the first copy reads the same switch
    assert "off — turned off in this project on purpose" in r.stdout


def test_plugin_mode_names_the_plugins_commands(
    tmp_path: Path, fresh: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """A person running the plugin has no memory.py to type: every hint names /memlayer:<name>."""
    from memlayer import common, features, plugin

    assert common.cli("settings observation off") == "memory.py settings observation off"
    monkeypatch.setenv("MEMLAYER_PLUGIN", "1")
    assert common.cli("on") == "/memlayer:enable" and common.cli("off") == "/memlayer:disable"
    assert common.cli("session <name>") == "/memlayer:sessions name <name>"
    texts = [features.notice()]
    for cmd in (["settings"], ["profile"], ["sessions"]):
        features.main(cmd)
        texts.append(capsys.readouterr().out)
    assert all("memory.py" not in t for t in texts), texts
    assert "/memlayer:settings <name> off" in texts[0] and "/memlayer:disable" in texts[0]
    assert "· recall ·" in plugin.recall("", "") or "Nothing is recorded" in plugin.recall("", "")
    from memlayer import memory, retrieval

    monkeypatch.setattr(retrieval, "meaning_on", lambda: True)
    monkeypatch.setattr(memory, "embed", fake_embed)
    plugin.reindex(1.0)
    out = capsys.readouterr()
    assert out.out.index("Re-embedding preview (nothing is") < out.out.index("Index update:")
    assert "error:" not in out.out + out.err  # the preview asks nothing it was not given


def test_a_bundled_python_that_cannot_start_falls_back(tmp_path: Path) -> None:
    """An interpreter file that is there but cannot be executed (another
    architecture, damaged) must not end in shell noise and exit 127."""
    import shutil

    root = tmp_path / "plug in"
    shutil.copytree(TEMPLATE / "memlayer", root)
    shutil.copytree(REPO / "src" / "memlayer", root / "lib" / "memlayer")
    broken = root / "runtime" / "python" / "bin"
    broken.mkdir(parents=True)
    (broken / "python3").write_bytes(b"\x00\x01not a program")
    (broken / "python3").chmod(0o755)
    proj = tmp_path / "proj"
    (proj / ".git").mkdir(parents=True)
    env = {
        "HOME": str(tmp_path / "home"),
        "PATH": os.path.dirname(sys.executable) + ":/usr/bin:/bin",
    }
    r = subprocess.run(  # noqa: S603
        [str(root / "bin" / "memlayer"), "version"],
        cwd=proj, env=env, capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    assert r.returncode == 0 and r.stdout.strip(), r.stderr
    hook = subprocess.run(  # noqa: S603
        [str(root / "bin" / "memlayer"), "hook", "Stop"],
        cwd=proj, env={**env, "PATH": ""}, input="{}", capture_output=True, text=True,
        timeout=60, check=False,
    )  # fmt: skip
    assert hook.returncode == 0  # a hook never fails the session, runtime or not


def test_a_package_that_came_as_a_zip_starts_the_versioned_interpreter(tmp_path: Path) -> None:
    """A zip extraction keeps the executable bit but may write a link as a small text file that
    holds the link's target. The launcher starts the real, versioned interpreter, whether the
    `python3` beside it is missing (the release zip) or such a text file."""
    import shutil

    root = tmp_path / "plug in"
    shutil.copytree(TEMPLATE / "memlayer", root)
    shutil.copytree(REPO / "src" / "memlayer", root / "lib" / "memlayer")
    folder = root / "runtime" / "python" / "bin"
    folder.mkdir(parents=True)
    mark = tmp_path / "ran-bundled"
    real = folder / "python3.13"
    real.write_text(f'#!/bin/sh\n: > "{mark}"\nexec "{sys.executable}" "$@"\n')
    real.chmod(0o755)
    proj = tmp_path / "proj"
    (proj / ".git").mkdir(parents=True)
    env = {"HOME": str(tmp_path / "home"), "PATH": "/usr/bin:/bin"}

    def version() -> subprocess.CompletedProcess:
        mark.unlink(missing_ok=True)
        return subprocess.run(  # noqa: S603
            [str(root / "bin" / "memlayer"), "version"],
            cwd=proj, env=env, capture_output=True, text=True, timeout=60, check=False,
        )  # fmt: skip

    r = version()  # no python3 beside it at all
    assert r.returncode == 0 and r.stdout.strip() == __version__ and mark.exists(), r.stderr
    (folder / "python3").write_text("python3.13")  # what the extraction leaves of a link
    (folder / "python3").chmod(0o755)
    r = version()
    assert r.returncode == 0 and r.stdout.strip() == __version__ and mark.exists(), r.stderr
    assert "not found" not in r.stderr


def test_the_build_is_repeatable_ships_only_tracked_files_and_can_be_verified(
    tmp_path: Path,
) -> None:
    """The same commit gives the same package, byte for byte; a stray file
    is not shipped; SHA256SUMS is something a person can check. Run in a scratch Git checkout
    made from this tree's files, so the tree the tests run in is never written to."""
    import shutil

    if not shutil.which("git"):
        pytest.skip("needs git")
    scratch = tmp_path / "checkout"
    for rel in ("src/memlayer", "plugin", "scripts"):
        shutil.copytree(
            REPO / rel, scratch / rel, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
    for rel in ("LICENSE", "README.md", "pyproject.toml"):
        shutil.copy2(REPO / rel, scratch / rel)

    def git(*args: str) -> None:
        subprocess.run(  # noqa: S603
            ["git", "-C", str(scratch), "-c", "user.name=t", "-c", "user.email=t@example.test",  # noqa: S607
             "-c", "commit.gpgsign=false", *args],
            capture_output=True, check=True,
        )  # fmt: skip

    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "scratch")
    build = [sys.executable, str(scratch / "scripts" / "build_plugin.py"), "--no-runtime"]

    def run(name: str) -> tuple[Path, str]:
        r = subprocess.run(  # noqa: S603
            [*build, "--out", str(tmp_path / name), "--release", str(tmp_path / name / "rel")],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
        return tmp_path / name / "szcn" / "plugins" / "memlayer", r.stdout

    a, _ = run("a")
    time.sleep(1.1)  # a clock-stamped build would differ here
    b, _ = run("b")
    info = json.loads((a / "BUILD.json").read_text())
    assert info["source_exact"] is True and info["source_commit"]
    assert (a / "SHA256SUMS").read_text() == (b / "SHA256SUMS").read_text()  # byte for byte
    (scratch / "NOTES.md").write_text("a commit that changes nothing of the package\n")
    git("add", "-A")
    git("commit", "-q", "-m", "elsewhere")
    later, _ = run("later")  # … so the package is the same one, from the same commit
    assert (later / "SHA256SUMS").read_text() == (a / "SHA256SUMS").read_text()
    assert json.loads((later / "BUILD.json").read_text()) == info
    _the_release_archives_are_repeatable_and_installable(tmp_path / "a" / "rel", tmp_path / "b")
    r = subprocess.run([*build, "--release", str(tmp_path / "p"), "--pin"], capture_output=True)  # noqa: S603
    assert r.returncode == 2  # a slim package is never what the marketplace file points at
    stray = scratch / "src" / "memlayer" / "zz_stray_note.py"
    stray.write_text("# not tracked: must not be packaged\n")
    c, out = run("c")
    assert not (c / "lib" / "memlayer" / stray.name).exists() and stray.name in out
    assert json.loads((c / "BUILD.json").read_text())["source_exact"] is False
    verify = [sys.executable, str(scratch / "scripts" / "build_plugin.py"), "--verify"]
    assert subprocess.run([*verify, str(a)], capture_output=True, check=False).returncode == 0  # noqa: S603
    (a / "lib" / "memlayer" / "common.py").write_text("# tampered\n")
    r = subprocess.run([*verify, str(a)], capture_output=True, text=True, check=False)  # noqa: S603
    assert r.returncode == 1 and "changed: lib/memlayer/common.py" in r.stdout
    r = subprocess.run([*verify, str(tmp_path)], capture_output=True, text=True, check=False)  # noqa: S603
    assert r.returncode == 1 and "no SHA256SUMS" in r.stdout and "Traceback" not in r.stderr


def _the_release_archives_are_repeatable_and_installable(rel: Path, again: Path) -> None:
    """The zip is the plugin folder itself (what an `archive` source installs), the tar is the
    marketplace folder `szcn/`; each has its `.sha256`, and a second build gives the same bytes."""
    import hashlib
    import tarfile
    import zipfile

    names = (
        f"memlayer-{__version__}-macos-arm64.zip",
        f"memlayer-{__version__}-macos-arm64.tar.gz",
    )
    for name in names:
        data = (rel / name).read_bytes()
        assert data == (again / "rel" / name).read_bytes(), name  # byte for byte
        digest = hashlib.sha256(data).hexdigest()
        assert (rel / (name + ".sha256")).read_text() == f"{digest}  {name}\n"
    with zipfile.ZipFile(rel / names[0]) as zf:
        infos = {i.filename: i for i in zf.infolist()}
        assert json.loads(zf.read(".claude-plugin/plugin.json"))["version"] == __version__
        assert {"hooks/hooks.json", "bin/memlayer", "lib/memlayer/plugin.py", "SHA256SUMS"} <= set(
            infos
        )
        modes = {name: i.external_attr >> 16 for name, i in infos.items()}
        assert modes["bin/memlayer"] == 0o100755 and modes["hooks/hooks.json"] == 0o100644
        assert all(m >> 12 in (0o10, 0o04) for m in modes.values())  # files and folders, no link
        listed = {r.split("  ", 1)[1] for r in zf.read("SHA256SUMS").decode().splitlines()}
        assert listed == {n for n in infos if not n.endswith("/")} - {"SHA256SUMS"}
    with tarfile.open(rel / names[1]) as tf:
        members = set(tf.getnames())
    assert "szcn/.claude-plugin/marketplace.json" in members
    assert "szcn/plugins/memlayer/bin/memlayer" in members


def test_off_on_purpose_wins_and_a_malformed_settings_entry_is_no_crash(
    bare: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Off on purpose wins for the classic executor too; a malformed settings entry is not a
    crash."""
    from memlayer import common

    p = _project(bare)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(p))
    (p / ".claude").mkdir(exist_ok=True)
    (p / ".claude" / "settings.json").write_text('{"hooks": {"Stop": [{"hooks": null}]}}')
    assert plugin.main(["status"]) == 0
    assert "TypeError" not in "".join(capsys.readouterr())
    assert plugin.main(["disable"]) == 0
    monkeypatch.delenv("MEMLAYER_PLUGIN")  # as the classic install's own hook process sees it
    monkeypatch.delenv("MEMLAYER_PLUGIN_AUTO", raising=False)
    monkeypatch.setenv("MEMLAYER_ENABLED", "1")  # what the classic ``on`` leaves in settings
    assert common.enabled() is False
