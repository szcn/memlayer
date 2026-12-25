# ruff: noqa: E501
"""The end-to-end runner without a model: a stand-in ``claude`` on PATH and a judge file of the
same shape as the benchmark's (own wording; the real one is not in the repository)."""

import csv
import json
import os
import stat
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import longmemeval_qa as qa  # noqa: E402
from test_longmemeval import _file  # noqa: E402

JUDGE = """
def get_anscheck_prompt(task, question, answer, response, abstention=False):
    if not abstention:
        if task in ['single-session-user', 'single-session-assistant', 'multi-session']:
            template = "Q, a correct answer, R.\\n\\nQuestion: {}\\n\\nCorrect Answer: {}\\n\\nModel Response: {}\\n\\nyes or no."
            prompt = template.format(question, answer, response)
        elif task == 'temporal-reasoning':
            template = "Correct answer; off-by-one is fine. {} {} {}"
            prompt = template.format(question, answer, response)
        elif task == 'knowledge-update':
            template = "Correct answer; the updated answer counts. {} {} {}"
            prompt = template.format(question, answer, response)
        elif task == 'single-session-preference':
            template = "A rubric. {} {} {}"
            prompt = template.format(question, answer, response)
        else:
            raise NotImplementedError
    else:
        template = "An unanswerable question. {} {} {}"
        prompt = template.format(question, answer, response)
    return prompt
"""
# answers with the line of the history that holds the asked word, judges by overlap
FAKE = r"""#!/usr/bin/env python3
import json, re, sys
text = sys.stdin.read()
if text.startswith("An unanswerable"):
    out = "yes" if "do not know" in text else "no"
elif "Model Response:" in text:
    gold = text.split("Correct Answer:")[1].split("Model Response:")[0]
    said = text.split("Model Response:")[1]
    words = [w for w in re.findall(r"[a-z]{5,}", gold.lower())]
    out = "yes" if words and sum(w in said.lower() for w in words) >= len(words) / 2 else "no"
else:
    q = text.rsplit("Question:", 1)[1]
    keys = [w for w in re.findall(r"[a-z]{5,}", q.lower())]
    lines = [l for l in text.splitlines() if l.startswith("User:") and any(k in l.lower() for k in keys)]
    out = lines[0] if lines else "I do not know."
print(json.dumps({"result": out, "is_error": False}))
"""


@pytest.fixture()
def fake_claude(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "claude"
    exe.write_text(FAKE, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    judge = tmp_path / "evaluate_qa.py"
    judge.write_text(JUDGE, encoding="utf-8")
    return judge


def test_the_judge_templates_are_read_without_running_the_file(tmp_path):
    f = tmp_path / "evaluate_qa.py"
    f.write_text("raise SystemExit('this file must not run')\n" + JUDGE, encoding="utf-8")
    t = qa.judge_templates(f)
    assert list(t) == [b[0] for b in qa.BRANCHES]
    q = {"question_id": "q1", "question_type": "multi-session", "question": "Q?", "answer": "A"}
    assert "Question: Q?" in qa.judge_prompt(t, q, "R") and "Model Response: R" in qa.judge_prompt(
        t, q, "R"
    )
    assert "unanswerable" in qa.judge_prompt(t, {**q, "question_id": "q1_abs"}, "R")
    assert "updated answer" in qa.judge_prompt(t, {**q, "question_type": "knowledge-update"}, "R")
    f.write_text(
        "def get_anscheck_prompt():\n    template = 'only one {} {} {}'\n", encoding="utf-8"
    )
    with pytest.raises(SystemExit):
        qa.judge_templates(f)


def test_the_arm_without_memory_gets_no_history_and_the_other_gets_the_found_sessions(
    tmp_path, fake_claude
):
    out = tmp_path / "out"
    args = ["--data", str(_file(tmp_path)), "--judge-source", str(fake_claude), "--out", str(out)]
    assert qa.main([*args, "--sample", "0", "--profiles", "none,lite", "--top", "2"]) == 0
    rows = {r["arm"]: r for r in csv.DictReader((out / "qa_results.csv").open(encoding="utf-8"))
            if r["question_type"] == "all"}  # fmt: skip
    assert rows["none"]["status"] == rows["lite"]["status"] == "measured"
    assert int(rows["none"]["questions"]) == 7  # the abstention question is asked too
    assert int(rows["none"]["correct"]) == 1  # only "I do not know" to the unanswerable one
    assert int(rows["lite"]["correct"]) >= 6
    answers = [json.loads(line) for line in (out / "answers.jsonl").open(encoding="utf-8")]
    assert all(not a["given_sessions"] for a in answers if a["arm"] == "none")
    assert all(len(a["given_sessions"]) <= 2 for a in answers)
    info = json.loads((out / "qa_run.json").read_text(encoding="utf-8"))
    assert info["model_calls"] == 28 and info["abstention_in_sample"] == 1
    assert len(info["differs_from_the_paper"]) == 3
