"""Tests of the benchmark's own parts: the metrics and the data set's integrity."""

import json
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
import metrics  # noqa: E402
import run  # noqa: E402

CATEGORIES = {
    "technical_decision",
    "superseded_decision",
    "team_rule",
    "similar_concept",
    "error_code",
    "short_phrase",
    "irrelevant",
}


def _load(name):
    return run.read_jsonl(BENCH / "dataset" / name)


def test_recall_precision_ndcg():
    ranked = ["a", "x", "b", "y", "z"]
    assert metrics.recall_at(ranked, ["a", "b"], 5) == 1.0
    assert metrics.recall_at(ranked, ["a", "q"], 5) == 0.5
    assert metrics.precision_at(ranked, ["a", "b"], 3) == 2 / 3
    assert metrics.precision_at(["a"], ["a"], 3) == 1 / 3  # empty slots are not correct results
    assert metrics.ndcg_at(["a", "b"], ["a", "b"], 5) == 1.0
    assert 0 < metrics.ndcg_at(["x", "a"], ["a"], 5) < 1


def test_acceptable_ids_are_neutral_for_precision():
    assert metrics.precision_at(["old", "new", "x"], ["new"], 3) == 1 / 3
    assert metrics.precision_at(["old", "new", "x", "y"], ["new"], 3, acceptable=["old"]) == 1 / 3
    assert metrics.precision_at(["new", "old"], ["new", "old"], 3, acceptable=["old"]) == 2 / 3


def test_unlabelled_query_is_excluded():
    assert metrics.recall_at(["a"], [], 5) is None
    assert metrics.precision_at(["a"], [], 3) is None
    assert metrics.ndcg_at(["a"], [], 5) is None
    assert metrics.mean([None, 1.0, 0.0]) == 0.5
    assert metrics.mean([None]) is None


def test_order_and_false_recall_and_percentile():
    assert metrics.order_respected(["new", "old"], [("new", "old")]) is True
    assert metrics.order_respected(["old", "new"], [("new", "old")]) is False
    assert metrics.order_respected(["new"], [("new", "old")]) is True
    assert metrics.order_respected(["old"], [("new", "old")]) is False
    assert metrics.order_respected(["a"], []) is None
    assert metrics.false_recall_rate([0, 2, 0, 0]) == 0.25
    assert metrics.false_recall_rate([]) is None
    assert metrics.percentile([1, 2, 3, 4], 50) == 2
    assert metrics.percentile([1, 2, 3, 4], 95) == 4
    assert metrics.percentile([], 50) is None
    assert metrics.dedupe(["a", "b", "a"]) == ["a", "b"]


def test_record_id_from_result_path():
    assert run.record_id("/tmp/p/docs/decisions/2026-01-08-d-cache-ttl-v1.md") == "d-cache-ttl-v1"


def test_dataset_is_consistent():
    records, queries = _load("records.jsonl"), _load("queries.jsonl")
    ids = [r["id"] for r in records]
    assert len(ids) == len(set(ids))
    assert len({q["id"] for q in queries}) == len(queries)
    by_id = {r["id"]: r for r in records}
    for r in records:
        assert r["lang"] in ("tr", "en") and r["title"] and r["text"]
        assert len(r["date"]) == 10
        for k in ("supersedes", "superseded_by"):
            if k in r:
                assert r[k] in by_id
        if "supersedes" in r:  # the newer record is really newer, and the link goes both ways
            assert r["date"] > by_id[r["supersedes"]]["date"]
            assert by_id[r["supersedes"]]["superseded_by"] == r["id"]
    for q in queries:
        assert q["category"] in CATEGORIES
        refs = list(q["relevant"]) + list(q.get("also_acceptable", []))
        refs += [i for pair in q.get("must_rank_above", []) for i in pair]
        assert all(i in by_id for i in refs), q["id"]
        assert (q["category"] == "irrelevant") == (not q["relevant"])
    for lang in ("tr", "en"):
        assert {q["category"] for q in queries if q["lang"] == lang} == CATEGORIES
        assert sum(1 for r in records if r["lang"] == lang) >= 15


def test_dataset_has_no_paths_or_secrets():
    text = (BENCH / "dataset" / "records.jsonl").read_text(encoding="utf-8")
    text += (BENCH / "dataset" / "queries.jsonl").read_text(encoding="utf-8")
    for needle in ("/Users/", "@", "http://", "https://", "password=", "token="):
        assert needle not in text


def test_adapter_lists_the_four_profiles():
    ad = json.loads((BENCH / "adapters" / "classic.json").read_text(encoding="utf-8"))
    assert set(ad["profiles"]) == {"lite", "standard", "advanced", "advanced_conditional"}
    for name, spec in ad["profiles"].items():
        assert spec["available"] or spec["reason"], name
    # the two Advanced arms need the real reranker and differ only in the rerank mode
    adv, cond = ad["profiles"]["advanced"], ad["profiles"]["advanced_conditional"]
    assert adv["requires_reranker"] and cond["requires_reranker"]
    assert (adv["env"]["MEMLAYER_RERANK_MODE"], cond["env"]["MEMLAYER_RERANK_MODE"]) == (
        "always",
        "uncertain",
    )
    assert "--meta" in ad["search"]  # the runner must see how each query was ranked
