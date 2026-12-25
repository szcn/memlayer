"""Extra document sources: Markdown folders indexed as kind ``document``.

Guards: no symbolic links (to a file or a folder), nothing outside the folder, no hidden or
secret-named files, masked text, a size cap; a changed document is indexed again, a removed one
leaves the index.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from memlayer import common, memory, profile

DOC = """# Product entry rules

## Stock field

The stock field is required for a new product; a sold-out one gets 0 and a "sold out" badge.
"""


@pytest.fixture
def docs(env: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = env / "handbook"
    (d / "product").mkdir(parents=True)
    (d / "product" / "rules.md").write_text(DOC, encoding="utf-8")
    monkeypatch.setenv("MEMLAYER_EXTRA_SOURCES", str(d))
    return d


def _hits(q: str) -> list[dict]:
    return [r for r in memory.search(q, n=10) if r["kind"] == "document"]


def test_markdown_in_an_extra_source_is_found_as_a_document(docs: Path) -> None:
    res = _hits("stock badge")
    assert res, "the document must be found"
    assert res[0]["path"] == str(docs / "product" / "rules.md")
    assert res[0]["title"] == "Product entry rules · Stock field"  # document · section


def test_cli_shows_kind_and_path(docs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert memory.main(["search", "stock badge"]) == 0
    out = capsys.readouterr().out
    assert "[document ·" in out and f"source: {docs / 'product' / 'rules.md'}" in out


def test_several_sources_comma_separated_and_from_the_profile(
    env: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    a, b, c = env / "a", env / "b", env / "c"
    for d, word in ((a, "zebra"), (b, "tiger"), (c, "panther")):
        d.mkdir()
        (d / "x.md").write_text(f"# Title\n\nThe {word} entry is here.\n", encoding="utf-8")
    monkeypatch.setenv("MEMLAYER_EXTRA_SOURCES", f"{a}, {b}")
    cfg = tmp_path / "memlayer.json"
    base = json.loads(profile.config_path().read_text())  # the active profile (host's or fixture)
    # the shared profile names folders inside the project only: relative "c"
    cfg.write_text(json.dumps({**base, "extra_sources": ["c"]}), encoding="utf-8")
    monkeypatch.setenv("MEMLAYER_CONFIG", str(cfg))
    monkeypatch.setattr(common, "main_root", lambda *_a, **_k: env)
    assert common.extra_sources() == [a, b, c]
    for word in ("zebra", "tiger", "panther"):
        assert _hits(f"{word} entry"), word


def test_relative_source_is_relative_to_the_main_checkout(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_EXTRA_SOURCES", "docs/handbook")
    assert common.extra_sources() == [common.main_root() / "docs" / "handbook"]


def test_changed_document_is_indexed_again_and_removed_one_leaves(docs: Path) -> None:
    assert _hits("stock badge")
    f = docs / "product" / "rules.md"
    f.write_text("# Returns\n\nA refund lookup is free and needs an order number.\n")
    os.utime(f, (1_900_000_000, 1_900_000_000))
    assert _hits("refund lookup order")
    assert not _hits("stock badge")
    f.unlink()
    assert not _hits("refund lookup order")


def test_symlinked_file_and_folder_are_not_followed(docs: Path, env: Path) -> None:
    outside = env / "outside"
    outside.mkdir()
    (outside / "private.md").write_text("# Outside\n\nforeignfile content must not be read.\n")
    (docs / "link.md").symlink_to(outside / "private.md")
    (docs / "folder").symlink_to(outside, target_is_directory=True)
    paths = {str(p) for p, kind, _ in memory.sources() if kind == "document"}
    assert paths == {str(docs / "product" / "rules.md")}
    assert not _hits("foreignfile content")


def test_hidden_and_secret_named_files_stay_out(docs: Path) -> None:
    # "parolalar", "sifre": password words are recognised in Turkish names too
    for name in (".env.md", "secrets.md", "api-credentials.md", "parolalar.md", "sifre.md"):
        (docs / name).write_text("# x\n\nforbiddenword here.\n")
    (docs / ".hidden").mkdir()
    (docs / ".hidden" / "a.md").write_text("# x\n\nforbiddenword here.\n")
    (docs / "notes.txt").write_text("forbiddenword here")
    paths = {Path(p).name for p, kind, _ in memory.sources() if kind == "document"}
    assert paths == {"rules.md"}


def test_secrets_inside_a_document_are_masked(docs: Path) -> None:
    (docs / "setup.md").write_text(
        "# Setup\n\nThe test environment connection is postgresql://qa:Very-Secret-99@db/x with "
        "API_KEY=sk-ant-abcdefghijklmnop1234 set.\n",
        encoding="utf-8",
    )
    res = _hits("test environment connection")
    assert res
    text = res[0]["text"]
    assert "Very-Secret-99" not in text and "sk-ant-abcdefghijklmnop1234" not in text


def test_too_big_file_is_skipped(docs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory, "MAX_DOC_BYTES", 100)
    (docs / "big.md").write_text("# B\n\n" + "longline " * 50)
    paths = {Path(p).name for p, kind, _ in memory.sources() if kind == "document"}
    assert "big.md" not in paths


def test_missing_source_folder_is_harmless(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMLAYER_EXTRA_SOURCES", str(env / "missing"))
    assert [k for _, k, _ in memory.sources() if k == "document"] == []
    assert isinstance(memory.search("anything at all"), list)  # no error


def test_data_dir_inside_a_source_is_not_indexed_twice(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source folder that holds the data root must not index observations as documents (they
    are already indexed as observations, and hold conversation excerpts)."""
    f = common.session_file("observations", "TEST")
    f.write_text("* 🟡 (2026-11-24 08:00Z) a note\n")
    monkeypatch.setenv("MEMLAYER_EXTRA_SOURCES", str(env))
    found = [p for p, k, _ in memory.sources() if k == "document"]
    assert all(common.data_dir() not in p.parents for p in found)


def test_index_in_a_hook_is_bounded_per_call(docs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A large first index must not overrun a hook's timeout: a hook call indexes at most
    DOC_BATCH new documents, the CLI ``index`` all of them; nothing is dropped meanwhile."""
    monkeypatch.setattr(memory, "DOC_BATCH", 3)
    for i in range(7):
        (docs / f"d{i}.md").write_text(f"# D{i}\n\ndocument number{i} content.\n")
    c = memory.connect(memory.DOCS)  # documents live in documents.db
    memory.index_update(c, vector_budget_s=0)
    count = "SELECT count(DISTINCT path) FROM records WHERE kind='document'"
    assert c.execute(count).fetchone()[0] == 3
    memory.index_update(c, vector_budget_s=0, max_docs=None)
    assert c.execute(count).fetchone()[0] == 8
