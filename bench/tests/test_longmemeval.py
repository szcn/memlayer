"""The LongMemEval runner on a tiny file of the same shape (synthetic; the real dataset is not in
the repository): loading, sampling, scoring, and one real Lite run end to end."""

import csv
import json
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
import longmemeval as lme  # noqa: E402

TOPICS = [
    ("kettle", "I bought a copper kettle in Lisbon for my sister", "Where did I buy the kettle?"),
    ("marathon", "My marathon training starts on the third of March", "When does training start?"),
    ("parrot", "Our parrot is called Biber and hates carrots", "What is our parrot called?"),
    ("violin", "I rent a violin from the shop on Elm street", "Where do I rent my violin?"),
]  # fmt: skip
FILLER = [
    "Can you suggest a pasta recipe with lemon?",
    "Explain how tides work in simple words.",
    "Help me write a polite email about a late invoice.",
    "What is a good stretching routine for the morning?",
    "Summarise the plot of a classic detective novel.",
]


def _instance(i: int, kind: str, abstain: bool = False) -> dict:
    key, fact, question = TOPICS[i % len(TOPICS)]
    sessions, ids = [], []
    for j, text in enumerate(FILLER):
        ids.append(f"fill_{i}_{j}")
        sessions.append(
            [{"role": "user", "content": text}, {"role": "assistant", "content": "Sure."}]
        )
    ids.insert(2, f"answer_{key}_{i}")
    sessions.insert(
        2,
        [
            {"role": "user", "content": fact, "has_answer": True},
            {"role": "assistant", "content": "Noted, thank you."},
        ],
    )
    return {
        "question_id": f"q{i}" + ("_abs" if abstain else ""),
        "question_type": kind,
        "question": question,
        "answer": fact,
        "question_date": "2023/05/30 (Tue) 10:00",
        "haystack_session_ids": ids,
        "haystack_dates": [f"2023/05/{10 + j:02d} (Mon) 09:00" for j in range(len(ids))],
        "haystack_sessions": sessions,
        "answer_session_ids": [f"answer_{key}_{i}"],
    }


def _file(tmp_path: Path) -> Path:
    data = [_instance(i, "single-session-user" if i % 2 else "multi-session") for i in range(6)]
    data.append(_instance(6, "single-session-user", abstain=True))
    p = tmp_path / "tiny.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_score_any_all_ndcg_and_mrr():
    s = lme.score(["x", "a", "y", "b"], ["a", "b"])
    assert s["recall_any@1"] == 0.0 and s["recall_any@5"] == 1.0
    assert s["recall_all@1"] == 0.0 and s["recall_all@5"] == 1.0
    assert s["mrr"] == 0.5 and 0 < s["ndcg@10"] < 1
    none = lme.score([], ["a"])
    assert all(v == 0.0 for v in none.values())
    assert lme.score(["a"], ["a", "b"])["recall_all@10"] == 0.0  # one of two is not "all"


def test_abstention_questions_are_left_out_and_the_sample_is_stratified(tmp_path):
    data = lme.load(_file(tmp_path))
    usable = lme.answerable(data)
    assert len(data) == 7 and len(usable) == 6
    picked = lme.sample(usable, 2, seed=1)
    assert {q["question_type"] for q in picked} == {"single-session-user", "multi-session"}
    assert lme.sample(usable, 2, seed=1) == picked and lme.sample(usable, 0, seed=1) == usable


def test_bootstrap_interval_is_stable_and_empty_for_one_value():
    assert lme.ci95([1.0]) == ""
    assert lme.ci95([1.0, 0.0, 1.0, 1.0]) == lme.ci95([1.0, 0.0, 1.0, 1.0])
    lo, hi = (float(v) for v in lme.ci95([1.0] * 20).split("–"))
    assert lo == hi == 1.0


def test_haystack_files_map_back_to_session_ids(tmp_path):
    q = _instance(0, "multi-session")
    names = lme.write_haystack(tmp_path / "h", q)
    assert sorted(names.values()) == sorted(q["haystack_session_ids"])
    text = (tmp_path / "h" / "s002-answer_kettle_0.md").read_text(encoding="utf-8")
    assert "**User:** I bought a copper kettle" in text and text.startswith("# Conversation of")


def test_a_lite_run_end_to_end_finds_the_evidence_session(tmp_path):
    out = tmp_path / "out"
    assert (
        lme.main(
            [
                "--data",
                str(_file(tmp_path)),
                "--out",
                str(out),
                "--profiles",
                "lite",
                "--progress",
                "0",
            ]
        )
        == 0
    )
    rows = list(csv.DictReader((out / "results.csv").open(encoding="utf-8")))
    lite = next(r for r in rows if r["arm"] == "lite" and r["question_type"] == "all")
    assert lite["status"] == "measured" and lite["questions"] == "6"
    assert float(lite["recall_any@5"]) == 1.0 and float(lite["mrr"]) > 0.5
    none = next(r for r in rows if r["arm"] == "none")
    assert none["status"] == "by definition" and float(none["recall_any@10"]) == 0.0
    info = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert info["answerable"] == 6 and info["instances"] == 7 and len(info["dataset_sha256"]) == 64
    per = [
        json.loads(line)
        for line in (out / "per_question.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(per) == 6 and all(p["active"] in ("lite", "") for p in per)
