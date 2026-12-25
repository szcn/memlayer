"""Meaning models by index and document (kind ``document``) handling.

Documents have their own index (documents.db) and model, one record per section without the
front matter, one place per document in each ranked list, and stay out of automatic recall.
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path

import pytest

from memlayer import common, context, memory

CARD = """---
id: rule.orders.report-scope
type: rule
title: "Order report scope rule"
sources:
  - repo: shop-api
    refs:
      - "src/Api/OrderReportController.cs:17-21"
---
# Order report scope rule

> Business rule · Team: product

## Rule

A representative only sees the entries of their own region.

A sales manager cannot close an entry.

## Decision table

| # | Case | Result |
|---|---|---|
| R1 | Representative, entry out of scope | 404 |
| R2 | Manager tries to close | 403 |
"""


@pytest.fixture
def docs(env: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = env / "kb"
    d.mkdir()
    (d / "scope.md").write_text(CARD, encoding="utf-8")
    monkeypatch.setenv("MEMLAYER_EXTRA_SOURCES", str(d))
    return d


def _doc_index() -> sqlite3.Connection:
    c = memory.connect(memory.DOCS)
    memory.index_update(c, vector_budget_s=5, max_docs=None)
    return c


def _records(c, path: Path) -> list[tuple[str, str]]:  # noqa: ANN001
    return c.execute(
        "SELECT title, text FROM records WHERE path=? ORDER BY position", (str(path),)
    ).fetchall()


def _null_vectors(c) -> int:  # noqa: ANN001
    return c.execute("SELECT count(*) FROM records WHERE vector IS NULL").fetchone()[0]


# ---------------------------------------------------------------- models
class _Resp(io.BytesIO):
    def __enter__(self):  # noqa: ANN204
        return self

    def __exit__(self, *_a: object) -> None:
        return None


def _capture(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    sent: list[dict] = []

    def fake_urlopen(req, timeout=0):  # noqa: ANN001, ANN202, ARG001
        body = json.loads(req.data)
        sent.append(body)
        return _Resp(json.dumps({"embeddings": [[0.1, 0.2]] * len(body["input"])}).encode())

    monkeypatch.setattr(common, "open_local", fake_urlopen)
    return sent


def test_a_selected_nomic_keeps_its_prefixes_and_2000_characters(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMLAYER_EMBED_MODEL", "nomic-embed-text")  # our index on Nomic
    sent = _capture(monkeypatch)
    assert memory.embed_model(memory.MAIN) == "nomic-embed-text"
    memory.embed_http(["b" * 5000], memory.QUERY)
    memory.embed_http(["c"], memory.DOCUMENT)
    assert sent[0]["model"] == "nomic-embed-text"
    assert sent[0]["input"] == ["search_query: " + "b" * 2000]
    assert sent[1]["input"] == ["search_document: c"]


def test_documents_use_bge_m3_without_prefix_and_4000_characters(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = _capture(monkeypatch)
    model = memory.embed_model(memory.DOCS)
    assert model == "bge-m3"
    assert memory.embed_http(["a" * 5000], memory.QUERY, model=model) is not None
    assert sent[0]["model"] == "bge-m3"
    assert sent[0]["input"] == ["a" * 4000]


def test_each_model_is_a_setting(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMLAYER_EMBED_MODEL", "bge-m3")
    monkeypatch.setenv("MEMLAYER_DOC_EMBED_MODEL", "nomic-embed-text:v1.5")
    assert memory.embed_model(memory.MAIN) == "bge-m3"
    assert memory.embed_model(memory.DOCS) == "nomic-embed-text:v1.5"
    sent = _capture(monkeypatch)
    memory.embed_http(["x"], memory.QUERY, model="nomic-embed-text:v1.5")
    assert sent[0]["input"] == ["search_query: x"]  # a tagged nomic keeps its prefix


def test_missing_model_is_marked_and_status_names_the_pull(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MEMLAYER_EMBED_MODEL", "nomic-embed-text")  # our index on Nomic
    calls: list[str] = []

    def not_found(req, timeout=0):  # noqa: ANN001, ANN202, ARG001
        calls.append(json.loads(req.data)["model"])
        raise urllib.error.HTTPError(req.full_url, 404, "not found", Message(), io.BytesIO(b"{}"))

    monkeypatch.setattr(common, "open_local", not_found)
    assert memory.embed_http(["x"], memory.QUERY, model="bge-m3") is None
    assert memory.missing_models() == {"bge-m3"}
    assert memory.embed_http(["x"], memory.QUERY, model="bge-m3") is None
    assert calls == ["bge-m3"]  # not asked again for a while
    assert not (common.data_dir() / "runtime" / "embed-down").exists()  # Ollama itself is up
    assert memory.embed_http(["x"], memory.QUERY) is None  # another model is still asked
    assert calls == ["bge-m3", "nomic-embed-text"]
    assert memory.status() == 0
    assert "ollama pull bge-m3" in capsys.readouterr().out


# ---------------------------------------------------------------- vectors follow the model
def test_a_new_model_takes_effect_with_index_only(
    env: Path, docs: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The data folder is shared by every checkout and session: a process whose setting names
    another model searches without meaning and writes no vectors; ``index`` adopts the model,
    drops the other model's vectors once and makes them again."""
    (env / "knowledge.md").write_text(
        "# Team\n\n- a durable knowledge line here\n", encoding="utf-8"
    )
    main = memory.connect()
    memory.index_update(main, vector_budget_s=5)
    dc = _doc_index()
    total = dc.execute("SELECT count(*) FROM records").fetchone()[0]
    assert total and _null_vectors(dc) == 0 and _null_vectors(main) == 0
    dc.close()
    monkeypatch.setenv("MEMLAYER_DOC_EMBED_MODEL", "nomic-embed-text")
    dc = memory.connect(memory.DOCS)
    assert _null_vectors(dc) == 0  # connecting changes nothing
    assert not memory.model_matches(dc)
    assert memory.ranked_lists("representative region", dc)[1] == {}  # no meaning list meanwhile
    dc.execute("UPDATE records SET vector=NULL WHERE id=(SELECT min(id) FROM records)")
    dc.commit()
    assert memory.vectorize(dc, budget_s=5) == 0  # no other model's vector beside the old ones
    assert memory.status() == 0
    assert "meaning search is off" in capsys.readouterr().out
    assert memory.main(["index", "--seconds", "5"]) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out[memory.DOCS]["model_changed"] == "nomic-embed-text"
    assert "model_changed" not in out  # our own index has its own model
    dc = memory.connect(memory.DOCS)
    assert memory.model_matches(dc) and _null_vectors(dc) == 0
    assert _null_vectors(main) == 0


def test_vectors_of_a_model_given_up_meanwhile_are_not_written(
    env: Path, docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slow vectorize of the old model must not write after ``index`` adopted another one."""
    dc = memory.connect(memory.DOCS)
    memory.index_update(dc, vector_budget_s=0, max_docs=None)
    real = memory.embed

    def adopt_meanwhile(texts, prefix, **kw):  # noqa: ANN001, ANN003, ANN202
        vs = real(texts, prefix, **kw)
        other = memory.connect(memory.DOCS)
        other.execute("UPDATE meta SET value='other-model' WHERE key='model'")
        other.commit()
        other.close()
        return vs

    monkeypatch.setattr(memory, "embed", adopt_meanwhile)
    assert memory.vectorize(dc, budget_s=5) == 0
    assert _null_vectors(dc) == dc.execute("SELECT count(*) FROM records").fetchone()[0]


def test_an_ollama_error_marks_it_slow(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def broken(req, timeout=0):  # noqa: ANN001, ANN202, ARG001
        calls.append(1)
        raise urllib.error.HTTPError(req.full_url, 500, "load", Message(), io.BytesIO(b"{}"))

    monkeypatch.setattr(common, "open_local", broken)
    assert memory.embed_http(["x"], memory.QUERY) is None
    assert memory.embed_http(["x"], memory.QUERY) is None
    assert calls == [1]  # not on every prompt
    assert (common.data_dir() / "runtime" / "embed-slow").exists()
    assert memory.missing_models() == set()


# ---------------------------------------------------------------- two indexes
def test_documents_live_in_their_own_index(docs: Path) -> None:
    res = [r for r in memory.search("representative entries of their own region", n=5)]
    assert res and res[0]["kind"] == "document"
    main = memory.connect()
    assert main.execute("SELECT count(*) FROM records WHERE kind='document'").fetchone()[0] == 0
    dc = memory.connect(memory.DOCS)
    assert dc.execute("SELECT count(*) FROM records WHERE kind='document'").fetchone()[0] > 0


def test_search_fuses_both_indexes_and_can_be_narrowed(env: Path, docs: Path) -> None:
    (env / "knowledge.md").write_text(
        "# Team\n\n- representative region rule of the team\n", encoding="utf-8"
    )
    kinds = {r["kind"] for r in memory.search("representative region", n=10)}
    assert kinds == {"team", "document"}
    assert {
        r["kind"] for r in memory.search("representative region", n=10, stores=(memory.DOCS,))
    } == {"document"}
    assert {
        r["kind"] for r in memory.search("representative region", n=10, stores=(memory.MAIN,))
    } == {"team"}


def test_cli_search_docs_flag(docs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert memory.main(["search", "--docs", "representative region"]) == 0
    out = capsys.readouterr().out
    assert "[document ·" in out and "(score " in out and "\n  source: " in out


def test_documents_stay_out_of_automatic_recall(
    env: Path, docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Documents are searched by hand only."""
    monkeypatch.setattr(context, "RECALL_STATS_MIN", 10**9)  # small-memory guards
    for _ in range(2):
        memory.search("A representative only sees the entries of their own region", n=3)
    out = context.recall("Does a representative only see the entries of their own region?", "TEST")
    assert "scope.md" not in out


# ---------------------------------------------------------------- one record per section
def test_document_front_matter_stays_out_and_a_section_is_one_record(docs: Path) -> None:
    recs = _records(_doc_index(), docs / "scope.md")
    text = "\n".join(b + "\n" + m for b, m in recs)
    assert "OrderReportController" not in text and "repo: shop-api" not in text
    titles = [b for b, _ in recs]
    assert "Order report scope rule · Rule" in titles
    assert "Order report scope rule · Decision table" in titles
    rule = dict(recs)["Order report scope rule · Rule"]
    assert "their own region" in rule and "cannot close" in rule  # two paragraphs, one record
    table = dict(recs)["Order report scope rule · Decision table"]
    assert "R1" in table and "R2" in table and "|---|" not in table


def test_a_long_section_is_split_at_the_record_limit(
    docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(memory, "RECORD_LIMIT", 200)
    (docs / "long.md").write_text(
        "# Long\n\n## Section\n\n" + "\n\n".join(f"paragraph{i} " * 8 for i in range(10)),
        encoding="utf-8",
    )
    recs = _records(_doc_index(), docs / "long.md")
    assert len(recs) > 1
    assert all(len(m) <= 200 for _, m in recs)
    assert all(b == "Long · Section" for b, _ in recs)
    joined = "".join(m for _, m in recs)
    assert all(f"paragraph{i}" in joined for i in range(10))  # nothing lost


def test_a_document_without_front_matter_takes_its_first_heading(docs: Path) -> None:
    (docs / "plain.md").write_text(
        "# Plain document\n\nOpening paragraph.\n\n## Sub\n\nSub text.\n"
    )
    titles = [b for b, _ in _records(_doc_index(), docs / "plain.md")]
    assert titles == ["Plain document", "Plain document · Sub"]


def test_a_hash_in_a_code_fence_is_not_a_heading(docs: Path) -> None:
    (docs / "code.md").write_text(
        "# Setup\n\n## Command\n\n```bash\n# comment line\nmake test\n```\n", encoding="utf-8"
    )
    recs = _records(_doc_index(), docs / "code.md")
    assert [b for b, _ in recs] == ["Setup · Command"]
    assert "# comment line" in recs[0][1]


def test_our_own_files_keep_their_records(env: Path) -> None:
    """One record per section is for documents: a decision's table rows stay separate records."""
    kd = Path(os.environ["MEMLAYER_DECISIONS_DIR"])
    kd.mkdir()
    (kd / "2026-11-25-return-window.md").write_text(
        "# Decision\n\n---\nid: not-front-matter\n---\n\n| Code | Decision |\n|---|---|\n"
        "| X1 | first |\n| X2 | second |\n",
        encoding="utf-8",
    )
    c = memory.connect()
    memory.index_update(c, vector_budget_s=0)
    rows = [m for (m,) in c.execute("SELECT text FROM records WHERE kind='decision'")]
    assert any(m.startswith("| X1") for m in rows) and any(m.startswith("| X2") for m in rows)


# ---------------------------------------------------------------- secret names
def test_a_password_topic_is_indexed_but_its_secrets_are_masked(docs: Path) -> None:
    d = docs / "password-change"
    d.mkdir()
    (d / "50-logout-and-password-change.md").write_text(
        "# Password change\n\n## Rule\n\nOther sign-ins close when it changes. "
        "Test account password: Hidden-Value-42\n",
        encoding="utf-8",
    )
    names = {Path(p).name for p, k, _ in memory.sources() if k == "document"}
    assert "50-logout-and-password-change.md" in names
    res = [
        r
        for r in memory.search("other sign-ins close when it changes", n=5)
        if r["kind"] == "document"
    ]
    assert res and "sign-ins close" in res[0]["text"]
    assert "Hidden-Value-42" not in res[0]["text"]


@pytest.mark.parametrize(
    "name",
    [
        "passwords.md",
        "password.md",
        "passwd.md",
        "şifreler.md",
        "parola.md",
        "qa-passwords.md",
        # password lists by any other name stay out too
        "uat-sifreleri.md",
        "test-hesap-sifre.md",
        "sifre-listesi.md",
        "qa-password.md",
        "admin-passwords-2024.md",
        "test_parola.md",
    ],
)
def test_a_file_named_as_passwords_stays_out(docs: Path, name: str) -> None:
    (docs / name).write_text("# x\n\nforbiddenword\n", encoding="utf-8")
    names = {Path(p).name for p, k, _ in memory.sources() if k == "document"}
    assert name not in names


@pytest.mark.parametrize(
    "name", ["sifre-yenileme.md", "password-reset-flow.md", "parola-politikasi.md"]
)
def test_a_password_topic_name_comes_in(docs: Path, name: str) -> None:
    (docs / name).write_text("# x\n\nrule text\n", encoding="utf-8")
    assert name in {Path(p).name for p, k, _ in memory.sources() if k == "document"}


def test_a_secret_at_a_cut_is_masked(docs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Masked before the section is cut: a value never loses its label."""
    monkeypatch.setattr(memory, "RECORD_LIMIT", 200)
    (docs / "cut.md").write_text(
        "# Cut\n\n## Section\n\n" + "a" * 190 + " password: SuperSecret123 tail\n",
        encoding="utf-8",
    )
    recs = _records(_doc_index(), docs / "cut.md")
    assert len(recs) > 1
    assert all("SuperSecret123" not in m for _, m in recs)


def test_a_password_named_folder_stays_out(docs: Path) -> None:
    (docs / "passwords").mkdir()
    (docs / "passwords" / "list.md").write_text("# x\n\nforbiddenword\n", encoding="utf-8")
    names = {Path(p).name for p, k, _ in memory.sources() if k == "document"}
    assert "list.md" not in names


# ---------------------------------------------------------------- one place per document
def test_a_document_takes_one_place_in_each_list(docs: Path) -> None:
    many = "\n\n".join(f"## Section {i}\n\nprice offer rule {i}" for i in range(8))
    (docs / "many.md").write_text("# Many sections\n\n" + many, encoding="utf-8")
    (docs / "single.md").write_text("# Single\n\n## Price\n\nprice offer rule alone\n")
    c = _doc_index()
    lists, _ = memory.ranked_lists("price offer rule", c)
    assert set(lists) == {"words", "parts", "meaning"}
    for name, lst in lists.items():
        paths = [c.execute("SELECT path FROM records WHERE id=?", (i,)).fetchone()[0] for i in lst]
        assert len(paths) == len(set(paths)), name
        assert str(docs / "single.md") in paths, name


def test_one_document_cannot_fill_a_list(docs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without one place per document, 40 matching sections of one card take all 30 places."""
    many = "\n\n".join(f"## Section {i}\n\ncampaign budget {i}" for i in range(40))
    (docs / "huge.md").write_text("# Huge\n\n" + many, encoding="utf-8")
    (docs / "small.md").write_text("# Small\n\n## Note\n\nthe campaign budget is here too\n")
    c = _doc_index()
    lists, _ = memory.ranked_lists("campaign budget", c)
    paths = {
        c.execute("SELECT path FROM records WHERE id=?", (i,)).fetchone()[0] for i in lists["words"]
    }
    assert str(docs / "small.md") in paths


def test_our_own_records_are_not_collapsed(env: Path) -> None:
    common.session_file("observations", "TEST").write_text(
        "Date: 2026-11-25\n\n* 🟡 (09:00) balloon decision one\n\n"
        "* 🟡 (09:01) balloon decision two\n",
        encoding="utf-8",
    )
    c = memory.connect()
    memory.index_update(c, vector_budget_s=5)
    lists, _ = memory.ranked_lists("balloon decision", c)
    assert len(lists["words"]) == 2


def test_decisions_collapse_only_when_asked(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kd = Path(os.environ["MEMLAYER_DECISIONS_DIR"])
    kd.mkdir()
    (kd / "2026-11-25-balloon.md").write_text(
        "# K\n\n| Code | Decision |\n|---|---|\n| Z1 | balloon one |\n| Z2 | balloon two |\n",
        encoding="utf-8",
    )
    c = memory.connect()
    memory.index_update(c, vector_budget_s=5)
    assert len(memory.ranked_lists("balloon", c)[0]["words"]) == 2
    monkeypatch.setenv("MEMLAYER_ONE_PER_FILE", "decision,observation")  # observations never are
    assert memory.collapse_kinds(memory.MAIN) == {"decision"}
    assert len(memory.ranked_lists("balloon", c)[0]["words"]) == 1


# ---------------------------------------------------------------- the same card twice
def test_the_same_card_in_two_sources_is_indexed_once(
    env: Path, docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = env / "copy"
    (copy / "sub").mkdir(parents=True)
    (copy / "scope.md").write_text(
        CARD.replace("representative", "copied representative"), encoding="utf-8"
    )
    (copy / "sub" / "only-here.md").write_text("# Only\n\nonly in the copy\n")
    (docs / "sub").mkdir()
    (docs / "sub" / "no-id.md").write_text("# No id\n\nmatched by its path\n")
    (copy / "sub" / "no-id.md").write_text("# No id copy\n\nmatched by its path, copy\n")
    monkeypatch.setenv("MEMLAYER_EXTRA_SOURCES", f"{docs},{copy}")
    got = {str(p) for p, k, _ in memory.sources() if k == "document"}
    assert got == {
        str(docs / "scope.md"),  # same id: the first source wins
        str(docs / "sub" / "no-id.md"),  # no id: same path inside its source
        str(copy / "sub" / "only-here.md"),  # only in the second: it comes in
    }
    assert memory.doc_skips().get("duplicate-card") == 2  # told, not silent


def test_two_documents_with_one_id_in_one_source_are_told(docs: Path) -> None:
    (docs / "b.md").write_text(CARD.replace("representative", "someone else"), encoding="utf-8")
    got = [p for p, k, _ in memory.sources() if k == "document"]
    assert len(got) == 1
    assert memory.doc_skips() == {"duplicate-card": 1}


# ---------------------------------------------------------------- index upkeep and file edges
def test_a_copy_that_lost_to_the_same_card_leaves_with_a_search(
    env: Path, docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bounded path (``search``) drops the losing copy too: a card never comes twice."""
    copy = env / "copy"
    copy.mkdir()
    (copy / "scope.md").write_text(CARD.replace("representative", "zebra"), encoding="utf-8")
    monkeypatch.setenv("MEMLAYER_EXTRA_SOURCES", str(copy))
    assert memory.search("zebra", n=5, stores=(memory.DOCS,))
    monkeypatch.setenv("MEMLAYER_EXTRA_SOURCES", f"{docs},{copy}")
    memory.search("representative", n=5, stores=(memory.DOCS,))
    dc = memory.connect(memory.DOCS)
    paths = {r[0] for r in dc.execute("SELECT DISTINCT path FROM records")}
    assert paths == {str(docs / "scope.md")}


def test_a_search_on_an_unfinished_document_index_says_so(
    docs: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A "nothing found" while documents still wait must say they wait."""
    for k in range(4):
        (docs / f"d{k}.md").write_text(f"# D{k}\n\nspecialword{k} text\n", encoding="utf-8")
    monkeypatch.setattr(memory, "DOC_BATCH", 1)
    assert memory.main(["search", "specialword3", "--docs"]) == 0
    out = capsys.readouterr().out
    assert "files not indexed yet: " in out and "memory.py index" in out
    memory.main(["index", "--seconds", "5"])
    capsys.readouterr()
    assert memory.main(["search", "specialword3", "--docs"]) == 0
    assert "document index is incomplete" not in capsys.readouterr().out


def test_a_document_first_everywhere_is_first_and_shown_once() -> None:
    """Fused by record, a document first in all lists with different sections would lose to one
    second in all lists, and show twice. Collapsed, one record holds its place everywhere."""
    file_of = {1: "a.md", 2: "a.md", 3: "b.md"}
    lists = {"words": [1, 3], "parts": [1, 3], "meaning": [2, 3]}
    got = memory._collapse(lists, file_of)
    assert got == {"words": [1, 3], "parts": [1, 3], "meaning": [1, 3]}
    scores = memory.rrf(list(got.values()))
    assert max(scores, key=scores.get) == 1


def test_a_long_document_does_not_fill_a_list_alone(docs: Path) -> None:
    """More matching sections than LIST_DEPTH still leave room for other files."""
    big = "# Big\n\n" + "".join(f"## B{k}\n\nsharedword {k}\n\n" for k in range(320))
    (docs / "big.md").write_text(big, encoding="utf-8")
    (docs / "small.md").write_text("# Small\n\nsharedword here too\n", encoding="utf-8")
    c = _doc_index()
    lists, _ = memory.ranked_lists("sharedword", c)
    sql = "SELECT path FROM records WHERE id=?"
    files = {c.execute(sql, (i,)).fetchone()[0] for i in lists["words"]}
    assert str(docs / "small.md") in files


def test_an_empty_id_line_does_not_take_the_next_line(docs: Path) -> None:
    """``id:`` with no value does not read the next line's word: two cards stay two."""
    for name, word in (("x.md", "lion"), ("y.md", "tiger")):
        (docs / name).write_text(
            f"---\nid:\ntitle: {word}\n---\n# {word}\n\n{word} text\n", encoding="utf-8"
        )
    got = {Path(p).name for p, k, _ in memory.sources() if k == "document"}
    assert {"x.md", "y.md"} <= got


def test_a_file_opening_with_a_rule_keeps_its_text(docs: Path) -> None:
    """A leading horizontal rule is not front matter."""
    f = docs / "ruler.md"
    f.write_text(
        "---\n# Return rule\n\nimportanttext returns take seven days\n\n---\n\n"
        "## More\n\nthe next section\n",
        encoding="utf-8",
    )
    texts = " ".join(m for _, m in _records(_doc_index(), f))
    assert "importanttext" in texts and "the next section" in texts


def test_a_byte_order_mark_and_a_long_front_matter_keep_the_id(docs: Path) -> None:
    """A BOM does not hide the front matter, and ``card_key`` finds an id past 4 000 characters:
    the front matter is read for FRONT_MATTER_LINES lines."""
    bom = docs / "bom.md"
    bom.write_text("﻿" + CARD.replace("representative", "marked"), encoding="utf-8")
    assert memory.card_key(bom, docs) == "id:rule.orders.report-scope"
    (docs / "scope.md").unlink()  # the same id: let the BOM copy be the one indexed
    recs = _records(_doc_index(), bom)
    assert recs and all("report-scope" not in m for _, m in recs)
    long = docs / "long.md"
    body = "".join(f"k{n}: {'x' * 40}\n" for n in range(120))
    long.write_text(f"---\n{body}id: long.card\n---\n# U\n\nu\n", encoding="utf-8")
    assert memory.card_key(long, docs) == "id:long.card"


def test_a_one_line_fence_does_not_swallow_headings(docs: Path) -> None:
    f = docs / "fence.md"
    f.write_text(
        "# Card\n\n## A\n\n```make test```\n\n## B\n\nb text\n\n## C\n\nc text\n", encoding="utf-8"
    )
    heads = [b for b, _ in _records(_doc_index(), f)]
    assert heads == ["Card · A", "Card · B", "Card · C"]


def test_a_slow_document_model_does_not_silence_recall(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bge-m3 timeout marks that model slow, not Ollama: nomic (recall) is still asked."""
    monkeypatch.setenv("MEMLAYER_EMBED_MODEL", "nomic-embed-text")  # our index on Nomic
    calls: list[str] = []

    def slow_bge(req, timeout=0):  # noqa: ANN001, ANN202, ARG001
        model = json.loads(req.data)["model"]
        calls.append(model)
        if model == "bge-m3":
            raise TimeoutError("timed out")
        return _Resp(json.dumps({"embeddings": [[0.1, 0.2]]}).encode())

    monkeypatch.setattr(common, "open_local", slow_bge)
    assert memory.embed_http(["x"], memory.QUERY, model="bge-m3") is None
    assert memory.embed_http(["x"], memory.QUERY, model="bge-m3") is None
    assert memory.embed_http(["x"], memory.QUERY) == [[0.1, 0.2]]
    assert calls == ["bge-m3", "nomic-embed-text"]


# ---------------------------------------------------------------- recall threshold by model
def test_recall_threshold_is_per_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """bge-m3 has a higher meaning threshold than nomic: its cosines are spread differently."""
    monkeypatch.delenv("MEMLAYER_RECALL_MIN_Z", raising=False)
    assert context.recall_min_z("nomic-embed-text") == context.RECALL_MIN_Z == 1.0
    assert context.recall_min_z("nomic-embed-text:latest") == 1.0
    assert context.recall_min_z("bge-m3") == 1.5
    assert context.recall_min_z("bge-m3:latest") == 1.5
    assert context.recall_min_z("other-model") == context.RECALL_MIN_Z
    monkeypatch.setenv("MEMLAYER_RECALL_MIN_Z", "2.25")
    assert context.recall_min_z("bge-m3") == 2.25
    monkeypatch.setenv("MEMLAYER_RECALL_MIN_Z", "abc")  # a bad setting is ignored
    assert context.recall_min_z("bge-m3") == 1.5


def test_find_uses_the_threshold_of_the_index_model(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def fake_z(model: str) -> float:
        seen.append(model)
        return 1.0

    monkeypatch.setattr(context, "recall_min_z", fake_z)
    monkeypatch.setattr(memory, "embed_model", lambda store=memory.MAIN: f"model-{store}")
    monkeypatch.setattr(
        memory, "ranked_lists", lambda q, c, timeout=2.0: ({"words": [], "parts": []}, {1: 0.5})
    )
    context._find(memory.connect(), "some message text", "TEST", False, None)
    assert seen == [f"model-{memory.MAIN}"]


def test_index_drops_vectors_of_another_size(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A vector of another size cannot be the index model's: ``index`` drops it and makes it
    again."""
    (env / "knowledge.md").write_text(
        "# Team\n\n- a durable knowledge line here\n\n- a second knowledge line here too\n",
        encoding="utf-8",
    )
    main = memory.connect()
    memory.index_update(main, vector_budget_s=5)
    assert _null_vectors(main) == 0
    sizes = {r[0] for r in main.execute("SELECT length(vector) FROM records")}
    main.execute(
        "UPDATE records SET vector=? WHERE id=(SELECT min(id) FROM records)",
        (memory._pack([0.5] * 7),),
    )
    main.commit()
    assert memory.main(["index", "--seconds", "5"]) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["foreign_vectors"] == 1
    assert {r[0] for r in main.execute("SELECT length(vector) FROM records")} == sizes
    assert _null_vectors(main) == 0


def test_vectorize_heals_a_vector_of_another_size(env: Path) -> None:
    """Between two ``index`` runs a new record (every observation) is enough."""
    (env / "knowledge.md").write_text(
        "# Team\n\n- a durable knowledge line here\n", encoding="utf-8"
    )
    main = memory.connect()
    memory.index_update(main, vector_budget_s=5)
    sizes = {r[0] for r in main.execute("SELECT length(vector) FROM records")}
    main.execute(
        "UPDATE records SET vector=? WHERE id=(SELECT min(id) FROM records)",
        (memory._pack([0.5] * 7),),
    )
    main.commit()
    (env / "knowledge.md").write_text(
        "# Team\n\n- a durable knowledge line here\n\n- one new observation line\n",
        encoding="utf-8",
    )
    memory.index_update(main, vector_budget_s=5)
    assert {r[0] for r in main.execute("SELECT length(vector) FROM records")} == sizes
    assert _null_vectors(main) == 0
