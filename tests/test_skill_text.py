"""The skill templates and the README describe what the code does: every command they name exists,
and they never tell a model that something missing is ready."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
from conftest import INSTALLED, PACKAGE_DIR

from memlayer import memory, profile, reranker, retrieval

SKILLS = PACKAGE_DIR / "templates" / "skills"
README = PACKAGE_DIR.parent.parent / "README.md"
_CMD = re.compile(r"memory\.py ([a-z]+)")


def _skill(name: str) -> str:
    return (SKILLS / name / "SKILL.md").read_text(encoding="utf-8")


def _commands() -> set:
    ap = memory._parser() if hasattr(memory, "_parser") else None
    if ap is not None:
        for action in ap._actions:
            if getattr(action, "choices", None):
                return set(action.choices)
    return set(memory._OTHER_COMMANDS) | {
        "search", "index", "slice", "session", "on", "off", "status", "install", "uninstall",
    }  # fmt: skip


@pytest.mark.parametrize("name", ["memory-search", "memory-setup"])
def test_every_command_a_skill_names_exists(name: str) -> None:
    named = set(_CMD.findall(_skill(name)))
    assert named and named <= _commands(), named - _commands()


def test_skills_describe_the_three_profiles_and_the_fallback() -> None:
    search, setup = _skill("memory-search"), _skill("memory-setup")
    for text in (search, setup):
        for word in retrieval.PROFILES:
            assert word in text.lower()
        assert "fallback reason" in text and "preferred" in text and "active" in text
    assert "Automatic recall" in search and "never brings an extra document" in search
    assert '"not checked" is not "ready"' in setup
    assert reranker.MODEL["name"] in search and reranker.MODEL["name"] in setup


def test_setup_asks_before_a_download_and_names_only_the_default_embedding_model() -> None:
    setup = _skill("memory-setup")
    assert "ollama pull bge-m3" in setup and "nomic" not in setup.lower()
    assert "memory.py reembed --model bge-m3" in setup  # an index of another model: preview first
    assert "reranker plan" in setup and "reranker download --yes" in setup
    assert setup.index("reranker plan") < setup.index("reranker download --yes")
    assert "If the person says no" in setup
    size_mb = round(reranker.MODEL["size"] / 1_000_000)
    assert f"≈{size_mb} MB" in setup  # the size the plan shows, not a guess


def test_skills_name_only_settings_that_exist() -> None:
    known = set(profile.SETTINGS)
    for name in ("memory-search", "memory-setup"):
        for key in re.findall(r"MEMLAYER_([A-Z_]+)\b", _skill(name)):
            if key.startswith("FEATURE_") or key in ("ENABLED", "CONFIG"):
                continue
            assert key in known, key


@pytest.mark.skipif(INSTALLED, reason="README.md is not part of an installed copy")
def test_readme_tells_the_same_story() -> None:
    text = README.read_text(encoding="utf-8")
    assert "### Retrieval profiles" in text and "ollama pull nomic" not in text
    assert "ollama pull bge-m3" in text and "reranker download --yes" in text
    assert set(_CMD.findall(text)) <= _commands()
    for feature in profile.FEATURES:
        assert f"`{feature}`" in text, feature


# ---------------------------------------------------------------- the built plugin's skills
REPO = PACKAGE_DIR.parent.parent
PLUGIN_COMMANDS = (
    "setup", "status", "search", "settings", "profile", "sessions", "board", "progress", "recall",
    "reindex", "doctor", "enable", "disable",
)  # fmt: skip
_LAUNCHER = '"${CLAUDE_PLUGIN_ROOT}/bin/memlayer"'
_RUN = re.compile(r'bin/memlayer" ([a-z-]+)(?: ([a-z-]+))?')
_SLASH = re.compile(r"/memlayer:([a-z-]+)")
needs_source = pytest.mark.skipif(INSTALLED, reason="the plugin is built from the source checkout")


@pytest.fixture(scope="module")
def built_skills(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The skills folder of the package as the build script writes it (no runtime: text only)."""
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import build_plugin
    finally:
        sys.path.pop(0)
    out = tmp_path_factory.mktemp("dist")
    market = build_plugin.build(out, False, None, REPO / ".build-cache")
    return market / "plugins" / "memlayer" / "skills"


def _launcher_commands() -> set:
    from memlayer import plugin

    own = set(re.findall(r'cmd (?:==|in) \(?"([a-z]+)"(?:, "([a-z]+)")?', _source(plugin)))
    flat = {w for pair in own for w in (pair if isinstance(pair, tuple) else (pair,)) if w}
    return flat | set(plugin.PASS_THROUGH)


def _source(module: object) -> str:
    return Path(module.__file__).read_text(encoding="utf-8")  # type: ignore[attr-defined]


@needs_source
def test_the_built_plugin_has_the_thirteen_skills_as_the_template_wrote_them(
    built_skills: Path,
) -> None:
    assert sorted(p.name for p in built_skills.iterdir()) == sorted(PLUGIN_COMMANDS)
    for name in PLUGIN_COMMANDS:
        built = (built_skills / name / "SKILL.md").read_bytes()
        assert built == (REPO / "plugin" / "memlayer" / "skills" / name / "SKILL.md").read_bytes()
        text = built.decode("utf-8")
        head = text.split("---", 2)[1]
        assert "description:" in head and f"allowed-tools: Bash({_LAUNCHER} {name} *)" in head
        # only this skill's own subcommands are pre-approved, never "anything"
        assert (
            f"Bash({_LAUNCHER} *)" not in head and "download" not in head.split("allowed-tools:")[1]
        ), name
        assert f"# /memlayer:{name}" in text and f"{_LAUNCHER} {name}" in text, name


@needs_source
def test_every_command_a_plugin_skill_names_is_a_real_command(built_skills: Path) -> None:
    from memlayer import plugin

    real = _launcher_commands()
    assert set(PLUGIN_COMMANDS) <= real, set(PLUGIN_COMMANDS) - real
    reranker_words = set(re.findall(r'cmd == "([a-z]+)"', _source(reranker)))
    seen = set()
    for name in PLUGIN_COMMANDS:
        text = (built_skills / name / "SKILL.md").read_text(encoding="utf-8")
        for cmd, sub in _RUN.findall(text):
            seen.add(cmd)
            assert cmd in real, f"{name}: memlayer {cmd}"
            if cmd == "reranker" and sub:
                assert sub in reranker_words, f"{name}: memlayer reranker {sub}"
        for slash in _SLASH.findall(text):
            assert slash in PLUGIN_COMMANDS, f"{name}: /memlayer:{slash}"
        # a command that the launcher's own usage text does not list is not promised to a person
        assert "memory.py" not in text and "tools/memlayer" not in text, name
        for key in re.findall(r"MEMLAYER_([A-Z_]+)\b", text):
            assert key in profile.SETTINGS or key in ("ENABLED", "CONFIG"), f"{name}: {key}"
    assert set(PLUGIN_COMMANDS) <= seen
    for cmd in PLUGIN_COMMANDS:
        assert re.search(rf"^  (\w+ \| )?{cmd}\b", plugin.USAGE, re.M), (
            cmd
        )  # and the usage text lists it


@needs_source
def test_plugin_skills_never_call_a_missing_model_ready_or_download_unasked(
    built_skills: Path,
) -> None:
    every = {
        n: (built_skills / n / "SKILL.md").read_text(encoding="utf-8") for n in PLUGIN_COMMANDS
    }
    for name, text in every.items():
        assert "do not call something ready that the output calls missing or a fallback" in text, (
            name
        )
        assert "ollama pull nomic" not in text, name
    setup, search = every["setup"], every["search"]
    assert "ollama pull bge-m3" in setup and "Do not recommend installing Nomic" in setup
    assert setup.index("reranker plan") < setup.index("reranker download --yes")
    assert "explicit yes" in setup and "If they decline" in setup
    assert "automatic recall" in setup.lower()
    for word in ("fallback", "document"):
        assert word in search.lower(), word
    # the commands that change something are never started by the model on its own
    for name in ("setup", "settings", "reindex", "enable", "disable"):
        assert "disable-model-invocation: true" in every[name].split("---", 2)[1], name
