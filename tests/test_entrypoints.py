"""The package and its scripts load from every place they are run from: by path (a project
install, the plugin cache), as ``memlayer.<module>`` (a clone, the uv tool), from a folder with
any name; run by path, a script's folder never shadows the standard library (``profile``)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import INSTALLED

from memlayer import installer

PKG = installer.HERE
ENTRY = (
    "activation.py",
    "doctor.py",
    "hooks.py",
    "memory.py",
    "observer.py",
    "plugin.py",
    "reembed.py",
    "reranker.py",
    "statusline.py",
)
START, END = "if not __package__:", '    __package__ = "memlayer"\n'
# cli.py (the ``memlayer`` command of a clone or the uv tool) is left out of the installed payload
# on purpose (``installer.CODE_FILES``): what needs it runs in the source checkout only
needs_cli = pytest.mark.skipif(
    INSTALLED and not (PKG / "cli.py").is_file(),
    reason="an installed copy has no cli.py (it is not part of the payload): source checkout only",
)


def _bootstrap(name: str) -> str:
    text = (PKG / name).read_text(encoding="utf-8")
    return text[text.index(START) : text.index(END) + len(END)]


def _copy(tmp_path: Path, folder: str) -> Path:
    dst = tmp_path / folder
    shutil.copytree(PKG, dst, ignore=shutil.ignore_patterns("__pycache__", "tests"))
    return dst


def _run(args: list[str], cwd: Path, stdin: str = "{}") -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-E", *args], input=stdin, capture_output=True, text=True, cwd=cwd
    )


def test_every_script_carries_the_same_bootstrap() -> None:
    blocks = {_bootstrap(n) for n in ENTRY}
    assert len(blocks) == 1
    for name in installer.CODE_FILES:
        text = (PKG / name).read_text(encoding="utf-8")
        assert "sys.path.insert" not in text, name  # nothing of ours is added to sys.path
        assert (START in text) == (name in ENTRY), name


@pytest.mark.parametrize("folder", ["memlayer", "tools memlayer copy", "engine"])
def test_scripts_run_by_path_from_any_folder_name(tmp_path: Path, folder: str) -> None:
    pkg = _copy(tmp_path, folder)
    r = _run([str(pkg / "statusline.py")], tmp_path)
    assert r.returncode == 0 and "memory off" in r.stdout, r.stderr
    r = _run([str(pkg / "hooks.py"), "Stop"], tmp_path)
    assert r.returncode == 0 and r.stdout == "", r.stderr
    r = _run([str(pkg / "memory.py"), "--help"], tmp_path)
    assert r.returncode == 0 and "search" in r.stdout, r.stderr
    r = _run([str(pkg / "observer.py"), "--help"], tmp_path)
    assert r.returncode == 0, r.stderr
    r = _run([str(pkg / "session_log.py"), "open"], tmp_path)
    assert r.returncode == 0 and r.stdout == "", r.stderr


def test_a_script_run_by_path_does_not_shadow_the_standard_library(tmp_path: Path) -> None:
    pkg = _copy(tmp_path, "memlayer")
    probe = pkg / "probe.py"
    probe.write_text(
        "import sys\nfrom pathlib import Path\n"
        + _bootstrap("hooks.py")
        + "import cProfile, profile\nfrom . import common, profile as ours\nimport json\n"
        "print(json.dumps([profile.__file__, ours.__file__, common.__file__, sys.path]))\n",
        encoding="utf-8",
    )
    r = _run([str(probe)], tmp_path)
    assert r.returncode == 0, r.stderr
    std, ours, common_file, path = json.loads(r.stdout)
    assert not Path(std).resolve().is_relative_to(pkg.resolve())  # the stdlib's profile
    assert Path(ours).resolve() == (pkg / "profile.py").resolve()
    assert Path(common_file).resolve() == (pkg / "common.py").resolve()
    assert all(Path(p or ".").resolve() != pkg.resolve() for p in path)


@needs_cli
def test_the_package_imports_as_memlayer_from_its_parent(tmp_path: Path) -> None:
    pkg = _copy(tmp_path / "site", "memlayer")
    code = (
        "import memlayer, memlayer.cli, memlayer.hooks, memlayer.memory, memlayer.installer;"
        "import profile; print(memlayer.__version__, profile.__name__)"
    )
    r = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            f"import sys; sys.path.insert(0, {str(pkg.parent)!r}); {code}",
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert r.returncode == 0 and r.stdout.split() == [installer.__version__, "profile"], r.stderr


@needs_cli
def test_install_py_and_the_module_cli_print_the_same_version(tmp_path: Path) -> None:
    root = installer.source_root()
    if not (root / "install.py").is_file():
        pytest.skip("an installed copy carries no installer script (only the source does)")
    a = _run(["-I", str(root / "install.py"), "version"], tmp_path)
    b = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(PKG.parent)!r});"
         "from memlayer.cli import main; sys.exit(main(['version']))"],
        capture_output=True, text=True, cwd=tmp_path,
    )  # fmt: skip
    assert a.returncode == 0 and b.returncode == 0, a.stderr + b.stderr
    assert a.stdout == b.stdout and installer.__version__ in a.stdout
