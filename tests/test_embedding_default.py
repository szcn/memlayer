"""The meaning model: ``bge-m3`` for both indexes by default, automatic recall at z ≥ 1.5 with
it; an index that already holds another model's vectors stays on that model until the person
re-embeds it. Nothing here changes a model behind the person's back.

Cases: a clean root, a custom data path, a selected Nomic, an index made with Nomic, vectors
without a model record, a valid bge-m3 index, a half-made index and the explicit move.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from conftest import fake_embed

from memlayer import common, context, memory

NOMIC, BGE = "nomic-embed-text", "bge-m3"
LINES = [
    "* 🔴 (2026-12-24 09:00Z) the billing service timeout was raised to 30 seconds",
    "* 🟡 (2026-12-24 09:05Z) the report queue is emptied at 02:00 every night",
    "* 🟡 (2026-12-24 09:10Z) the search index is updated on every write",
]


class Calls:
    """An embedding double that says which model it was asked for, how many texts."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, int]] = []

    def __call__(self, texts: list[str], prefix: str, **kw: object) -> list[list[float]]:
        self.seen.append((str(kw.get("model")), len(texts)))
        return fake_embed(texts, prefix)

    def documents(self) -> int:
        """Texts embedded for records (a one-text call is the query or the probe)."""
        return sum(n for _, n in self.seen if n > 1)


@pytest.fixture
def calls(env: Path, monkeypatch: pytest.MonkeyPatch) -> Calls:
    c = Calls()
    monkeypatch.setattr(memory, "embed", c)
    return c


def _records(n: int = 3, session: str = "TEST") -> Path:
    p = common.session_file("observations", session)
    p.write_text("Date: 2026-12-24\n" + "\n".join(LINES[:n]) + "\n", encoding="utf-8")
    return p


def _index(model_setting: str | None, monkeypatch: pytest.MonkeyPatch) -> sqlite3.Connection:
    """An index built while the setting named ``model_setting`` (then the setting is gone)."""
    if model_setting:
        monkeypatch.setenv("MEMLAYER_EMBED_MODEL", model_setting)
    c = memory.connect()
    memory.index_update(c, vector_budget_s=5)
    monkeypatch.delenv("MEMLAYER_EMBED_MODEL", raising=False)
    return c


def _vectors(c: sqlite3.Connection) -> list[bytes]:
    return [v for (v,) in c.execute("SELECT vector FROM records ORDER BY id")]


# ---------------------------------------------------------------- the default
def test_a_clean_root_embeds_both_indexes_with_bge_m3(calls: Calls) -> None:
    assert memory.embed_model(memory.MAIN) == BGE == memory.embed_model(memory.DOCS)
    assert context.recall_min_z(memory.embed_model(memory.MAIN)) == 1.5
    _records()
    c = memory.connect()
    memory.index_update(c, vector_budget_s=5)
    assert memory._meta(c, "model") == BGE and all(_vectors(c))
    assert {m for m, _ in calls.seen} == {BGE}


def test_a_custom_data_path_is_no_different(
    calls: Calls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_DATA_DIR", str(tmp_path / "another place" / "records"))
    _records()
    c = memory.connect()
    memory.index_update(c, vector_budget_s=5)
    assert (tmp_path / "another place" / "records" / "memory.db").is_file()
    assert memory._meta(c, "model") == BGE and all(_vectors(c))


# ---------------------------------------------------------------- Nomic stays where it is
def test_a_selected_nomic_is_used_and_recalled_at_its_own_threshold(
    calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_EMBED_MODEL", NOMIC)
    assert memory.embed_model(memory.MAIN) == NOMIC and memory.embed_model(memory.DOCS) == BGE
    assert context.recall_min_z(NOMIC) == 1.0
    _records()
    c = memory.connect()
    memory.index_update(c, vector_budget_s=5)
    assert memory._meta(c, "model") == NOMIC and {m for m, _ in calls.seen} == {NOMIC}


def test_an_index_made_with_nomic_keeps_nomic_without_a_setting(
    calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    _records()
    c = _index(NOMIC, monkeypatch)
    before = _vectors(c)
    calls.seen.clear()
    assert memory.embed_model(memory.MAIN) == NOMIC  # the index's own model, not the default
    assert memory.model_matches(c)
    out = memory.index_store(memory.MAIN, 5)  # ``index``: nothing to adopt, nothing made again
    assert "model_changed" not in out and out["without_vector"] == 0
    assert _vectors(c) == before and calls.documents() == 0
    assert memory.search("billing service timeout", n=3)[0]["cosine"] > 0  # meaning search works


def test_vectors_without_a_model_record_are_made_again(
    calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whose vectors they are is unknown: they are dropped, never labelled as the configured
    model's, and made again with it."""
    _records()
    c = _index(NOMIC, monkeypatch)
    c.execute("DELETE FROM meta WHERE key='model'")
    c.commit()
    c.close()
    memory._index_models.clear()
    c = memory.connect()
    assert memory._meta(c, "model") == BGE and not any(_vectors(c))
    memory.index_update(c, vector_budget_s=5)
    assert memory.model_matches(c) and all(_vectors(c))


def test_a_valid_bge_index_is_left_alone(calls: Calls, monkeypatch: pytest.MonkeyPatch) -> None:
    _records()
    c = _index(None, monkeypatch)
    before = _vectors(c)
    calls.seen.clear()
    out = memory.index_store(memory.MAIN, 5)
    assert "model_changed" not in out and _vectors(c) == before and calls.documents() == 0


def test_a_half_made_index_is_completed_with_its_own_model(
    calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    _records()
    c = _index(NOMIC, monkeypatch)
    c.execute("UPDATE records SET vector=NULL WHERE id=(SELECT max(id) FROM records)")
    c.commit()
    calls.seen.clear()
    out = memory.index_store(memory.MAIN, 5)
    assert out["without_vector"] == 0 and "model_changed" not in out
    assert {m for m, n in calls.seen if n == 1 and m != "None"} <= {NOMIC}
    assert BGE not in {m for m, _ in calls.seen}


def test_an_index_whose_vectors_are_all_gone_takes_the_default(
    calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No vector to keep: nothing ties the index to that model."""
    _records()
    c = _index(NOMIC, monkeypatch)
    c.execute("UPDATE records SET vector=NULL")
    c.commit()
    c.close()
    memory._index_models.clear()
    assert memory.embed_model(memory.MAIN) == BGE


# ---------------------------------------------------------------- the explicit move
def test_naming_the_model_moves_the_index_and_it_stays_there(
    calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    _records()
    c = _index(NOMIC, monkeypatch)
    calls.seen.clear()
    out = memory.index_store(memory.MAIN, 5, model=BGE)  # what ``memory.py reembed`` calls
    assert out["model_changed"] == BGE and out["without_vector"] == 0
    assert memory._meta(c, "model") == BGE
    assert {m for m, n in calls.seen if n > 1} == {BGE} and calls.documents() == 3
    assert memory._MODEL_FOR == {}  # named for that call only
    assert memory.embed_model(memory.MAIN) == BGE  # no setting needed: the index says it
