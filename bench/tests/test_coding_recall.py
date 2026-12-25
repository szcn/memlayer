"""The coding-recall trial's own parts (no model call): the facts, the messages, the grading."""

import importlib.util
import json
import re
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
# by path: bench/run.py is also a module named "run"
_spec = importlib.util.spec_from_file_location(
    "coding_recall_run", BENCH / "coding_recall" / "run.py"
)
trial = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(trial)

FACTS = json.loads((BENCH / "coding_recall" / "facts.json").read_text(encoding="utf-8"))["facts"]


def test_twenty_questions_in_four_sessions_each_with_a_pattern_that_compiles():
    asked = [f for f in FACTS if f["id"]]
    assert sorted(f["id"] for f in asked) == list(range(1, 21))
    assert {f["session"] for f in FACTS} == {1, 2, 3, 4}
    for f in asked:
        re.compile(f["accept"])
        assert f["question"].endswith("?")
        assert trial.grade(f["say"], f["accept"]) == "correct", f["id"]  # the fact answers itself
        assert trial.grade(f["question"], f["accept"]) != "correct", f[
            "id"
        ]  # the question does not


def test_a_replaced_value_is_not_accepted():
    by_id = {f["id"]: f for f in FACTS if f["id"]}
    assert trial.grade("The session timeout is 30 minutes.", by_id[11]["accept"]) == "wrong"
    assert trial.grade("It is 50 minutes now.", by_id[11]["accept"]) == "correct"
    assert trial.grade("12 minutes", by_id[20]["accept"]) == "wrong"


def test_grading_tells_abstained_from_wrong():
    assert trial.grade("unknown", r"\b17\b") == "abstained"
    assert trial.grade("I don't know that.", r"\b17\b") == "abstained"
    assert trial.grade("It is 15 minutes.", r"\b17\b") == "wrong"
    assert trial.grade("unknown, but maybe 17", r"\b17\b") == "correct"


def test_an_earlier_session_message_is_long_enough_for_an_idle_observation():
    for n in (1, 2, 3, 4):
        text = trial.session_message(n, [f for f in FACTS if f["session"] == n])
        assert len(text) >= 4000, (n, len(text))  # observer.IDLE_MIN_CHARS
        for f in FACTS:
            if f["session"] == n:
                assert f["say"] in text


def test_wilson_interval():
    assert trial.wilson(0, 0) == ""
    lo, hi = (float(v) for v in trial.wilson(10, 20).split("–"))
    assert 0.25 < lo < 0.5 < hi < 0.75
