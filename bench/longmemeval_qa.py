#!/usr/bin/env python3
"""End-to-end answers on LongMemEval: retrieve with the memory layer, answer with Claude, judge
with the benchmark's own judge prompt.

Per question and arm: the haystack is indexed and searched as in bench/longmemeval.py; the
sessions of the first --top results (in date order) are given to the answering model together
with the question and its date; a judge model says yes or no. Arms: "none" (the question alone,
no history: what a session without a memory layer has), lite, standard, advanced-always.

The judge prompt is not in this repository. It is read from the benchmark's own
``src/evaluation/evaluate_qa.py`` (--judge-source), as text: the file is parsed, never run. The
label rule is the benchmark's: the reply contains "yes".

What differs from the paper's set-up is written into qa_run.json and must be repeated wherever
a number from here is shown: a sample of the questions, Claude as both answering and judging
model (the paper judges with GPT-4o), raw session text retrieved by search (no observer, no
summaries).

Calls the model on the signed-in account: two calls per question and arm.

  python3 bench/longmemeval_qa.py --data <file> --judge-source <evaluate_qa.py> \\
      --sample 60 --profiles none,lite,standard,advanced-always --out bench/results/<name>
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import longmemeval as lme  # noqa: E402
from run import fill, installed_models, run  # noqa: E402

ARMS = ("none", "lite", "standard", "advanced-always", "advanced-uncertain")
# the order of the templates in get_anscheck_prompt, with a word each must contain
BRANCHES = (
    ("default", "correct answer"),
    ("temporal-reasoning", "off-by-one"),
    ("knowledge-update", "updated answer"),
    ("single-session-preference", "rubric"),
    ("abstention", "unanswerable"),
)
DEFAULT_TYPES = ("single-session-user", "single-session-assistant", "multi-session")


# ---------------------------------------------------------------- the judge
def judge_templates(path: Path) -> dict:
    """The five prompt templates of get_anscheck_prompt, read from the file's syntax tree."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn = next(
        (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and "anscheck" in n.name),
        None,
    )
    if fn is None:
        raise SystemExit(f"{path}: no judge prompt function (get_anscheck_prompt) in this file")
    found = [
        n.value.value
        for n in sorted(
            (n for n in ast.walk(fn) if isinstance(n, ast.Assign)), key=lambda n: n.lineno
        )
        if isinstance(n.value, ast.Constant)
        and isinstance(n.value.value, str)
        and n.value.value.count("{}") == 3
    ]
    if len(found) != len(BRANCHES):
        raise SystemExit(f"{path}: {len(found)} judge templates found, {len(BRANCHES)} expected")
    out = {}
    for (name, word), text in zip(BRANCHES, found):
        if word not in text.lower():
            raise SystemExit(f"{path}: the template for {name} is not where it was expected")
        out[name] = text
    return out


def judge_prompt(templates: dict, q: dict, response: str) -> str:
    if is_abstention(q):
        key = "abstention"
    elif q["question_type"] in DEFAULT_TYPES:
        key = "default"
    elif q["question_type"] in templates:
        key = q["question_type"]
    else:
        raise SystemExit(f"no judge prompt for question type {q['question_type']}")
    return templates[key].format(q["question"], q["answer"], response)


def is_abstention(q: dict) -> bool:
    return "_abs" in str(q["question_id"])


# ---------------------------------------------------------------- the model
def claude(prompt: str, model: str, cwd: Path, timeout: float = 600.0) -> tuple:
    """(text, error) of one print-mode call; the prompt goes in on standard input."""
    cmd = ["claude", "-p", "--model", model, "--output-format", "json", "--max-turns", "1",
           "--strict-mcp-config", "--setting-sources", "project,local"]  # fmt: skip
    try:
        p = subprocess.run(cmd, input=prompt, cwd=str(cwd), capture_output=True, text=True,
                           timeout=timeout, check=False)  # fmt: skip
        data = json.loads(p.stdout)
    except (subprocess.TimeoutExpired, ValueError) as e:
        return "", type(e).__name__
    if data.get("is_error"):
        return "", str(data.get("result") or data.get("subtype") or "error")[:200]
    return str(data.get("result") or ""), ""


def reader_prompt(q: dict, sessions: list) -> str:
    """sessions: (date, turns) in date order; empty for the arm without a memory layer."""
    parts = []
    if sessions:
        parts += ["Below are earlier conversations between you and the user, oldest first.", ""]
        for i, (date, turns) in enumerate(sessions, 1):
            parts += [f"### Conversation {i} ({date or 'date unknown'})", ""]
            for t in turns:
                who = "User" if t.get("role") == "user" else "Assistant"
                parts += [f"{who}: {str(t.get('content', '')).strip()}", ""]
        parts += ["Answer the question from these conversations."]
    else:
        parts += ["You have no record of earlier conversations with the user."]
    parts += [
        "If the information needed is not available, say that you do not know.",
        "Answer briefly, without using any tool.",
        "",
        f"Current date: {q.get('question_date', '')}",
        f"Question: {q['question']}",
    ]
    return "\n".join(parts)


# ---------------------------------------------------------------- retrieval
def retrieve(arm: str, q: dict, project: Path, work: Path, x: argparse.Namespace):
    """(session ids in rank order, why it failed). One question, its own data root."""
    qdir = work / "q"
    shutil.rmtree(qdir, ignore_errors=True)
    names = lme.write_haystack(qdir / "sessions", q)
    base = {k: v for k, v in os.environ.items() if not k.startswith("MEMLAYER_")}
    env = {**base, **lme.ARMS[arm], "MEMLAYER_ENABLED": "1",
           "MEMLAYER_DATA_DIR": str(qdir / "data"),
           "MEMLAYER_EXTRA_SOURCES": str(qdir / "sessions")}  # fmt: skip
    if arm == "lite":
        env["MEMLAYER_EMBED"] = "off"
    else:
        env["MEMLAYER_DOC_EMBED_MODEL"] = x.embed_model
    memory = [sys.executable, str(project / lme.TOOL)]
    p, _ = run([*memory, "index", "--seconds", str(x.index_seconds)], env, project,
               timeout=x.index_seconds + 120)  # fmt: skip
    if p.returncode != 0:
        return [], "index failed: " + (p.stderr or p.stdout)[-200:]
    parts, vectors = lme.index_facts(qdir / "data" / lme.DB)
    if arm != "lite" and vectors < parts:
        return [], f"{parts - vectors} of {parts} parts have no vector"
    cmd = [*memory, "search", q["question"], "--docs", "--json", "--meta", "-n", str(x.n)]
    p, _ = run(cmd, env, project, timeout=180.0)
    if p.returncode != 0:
        return [], "search failed: " + (p.stderr or p.stdout)[-200:]
    data = json.loads(p.stdout)
    info = data.get("retrieval") or {}
    want = lme.ARMS[arm]["MEMLAYER_RETRIEVAL_PROFILE"]
    if info.get("active") and info["active"] != want:
        return [], f"the search ran as {info['active']}, not {want}"
    if arm == "advanced-always" and info.get("ranked_by") != "cross-encoder":
        return [], f"ranked by {info.get('ranked_by')}, not the cross-encoder"
    stems = (Path(str(r.get("path", ""))).stem for r in data.get("results", []))
    ranked = [s for s in lme.metrics.dedupe(names.get(s, "") for s in stems) if s]
    return ranked, ""


def chosen_sessions(q: dict, ranked: list, top: int) -> list:
    keep = set(ranked[:top])
    dates = q.get("haystack_dates") or []
    out = []
    for i, (sid, turns) in enumerate(zip(q["haystack_session_ids"], q["haystack_sessions"])):
        if sid in keep:
            out.append((dates[i] if i < len(dates) else "", turns))
    return sorted(out, key=lambda s: s[0])


# ---------------------------------------------------------------- scoring
def wilson(k: int, n: int) -> str:
    if not n:
        return ""
    z, p = 1.96, k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{max(0.0, mid - half):.3f}–{min(1.0, mid + half):.3f}"


def summarise(arm: str, kind: str, rows: list) -> dict:
    k = sum(1 for r in rows if r["correct"])
    return {
        "arm": arm,
        "question_type": kind,
        "status": "measured",
        "questions": len(rows),
        "correct": k,
        "accuracy": round(k / len(rows), 4),
        "ci95": wilson(k, len(rows)),
        # the benchmark's rule is "the reply contains yes"; this counts only a reply that is the
        # word alone (a reply such as "yes is wrong; the answer is no" is not a yes)
        "correct_strict": sum(1 for r in rows if r["judge"].strip().lower().rstrip(".") == "yes"),
    }


def sample_all(questions: list, n: int, seed: int) -> list:
    """Stratified by question type; abstention questions stay in (the judge scores them too)."""
    return lme.sample(questions, n, seed) if n else list(questions)


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument(
        "--judge-source", type=Path, required=True, help="the benchmark's evaluate_qa.py"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", type=Path, default=HERE.parent)
    ap.add_argument("--profiles", default="none,lite")
    ap.add_argument("--sample", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--top", type=int, default=10, help="sessions given to the answering model")
    ap.add_argument("-n", type=int, default=60)
    ap.add_argument("--model", default="sonnet", help="the answering model")
    ap.add_argument("--judge-model", default="sonnet")
    ap.add_argument("--embed-model", default="bge-m3")
    ap.add_argument("--index-seconds", type=float, default=600.0)
    x = ap.parse_args(argv)
    arms = [a.strip() for a in x.profiles.split(",") if a.strip()]
    if [a for a in arms if a not in ARMS]:
        raise SystemExit("profiles: " + ", ".join(ARMS))
    if not shutil.which("claude"):
        raise SystemExit("the claude CLI is not on PATH")
    templates = judge_templates(x.judge_source)
    everything = lme.load(x.data)
    questions = sample_all(everything, x.sample, x.seed)
    random.Random(x.seed).shuffle(questions)
    x.out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="memlayer-lmeqa-"))
    summary, calls = [], 0
    log = (x.out / "answers.jsonl").open("w", encoding="utf-8")
    try:
        project, empty = work / "project", work / "empty"
        project.mkdir()
        empty.mkdir()
        subprocess.run(["git", "init", "-q", str(project)], check=True)
        cmd = fill(["{py}", "-I", "{source}/install.py", "install", "{project}"],
                   py=sys.executable, source=str(x.source), project=str(project))  # fmt: skip
        p, _ = run(cmd, dict(os.environ), work)
        if p.returncode != 0:
            raise SystemExit("install failed: " + (p.stderr or p.stdout)[-300:])
        for arm in arms:
            why, rows = "", []
            if (
                arm not in ("none", "lite")
                and x.embed_model.split(":")[0] not in installed_models()
            ):
                why = f"embedding model {x.embed_model} is not installed or the runtime is down"
            for i, q in enumerate(questions if not why else [], 1):
                ranked: list = []
                if arm != "none":
                    ranked, why = retrieve(arm, q, project, work, x)
                    if why:
                        why = f"{q['question_id']}: {why}"
                        break
                answer, err = claude(
                    reader_prompt(q, chosen_sessions(q, ranked, x.top)), x.model, empty
                )
                verdict, err2 = (
                    ("", err)
                    if err
                    else claude(judge_prompt(templates, q, answer), x.judge_model, empty)
                )
                calls += 1 if err else 2
                if err or err2:
                    why = f"{q['question_id']}: model call failed ({err or err2})"
                    break
                evidence = set(q.get("answer_session_ids") or [])
                row = {
                    "arm": arm,
                    "question_id": q["question_id"],
                    "question_type": q["question_type"],
                    "abstention": is_abstention(q),
                    "given_sessions": ranked[: x.top],
                    "evidence_given": bool(set(ranked[: x.top]) & evidence),
                    "answer": answer[:1500],
                    "judge": verdict[:40],
                    "correct": "yes" in verdict.lower(),
                }
                rows.append(row)
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                log.flush()
                if i % 10 == 0 or i == len(questions):
                    done = sum(1 for r in rows if r["correct"])
                    print(f"  {arm}: {i}/{len(questions)} · correct so far {done}", flush=True)
            if why:
                summary.append({"arm": arm, "question_type": "all", "status": "not measured",
                                "reason": why, "questions": len(rows)})  # fmt: skip
                print(f"  {arm}: not measured — {why}", flush=True)
                continue
            summary.append(summarise(arm, "all", rows))
            for kind in sorted({r["question_type"] for r in rows}):
                summary.append(
                    summarise(arm, kind, [r for r in rows if r["question_type"] == kind])
                )
        if any(a.startswith("advanced") for a in arms):
            run([sys.executable, str(project / lme.TOOL), "reranker", "stop"],
                dict(os.environ), project, timeout=60.0)  # fmt: skip
    finally:
        log.close()
        shutil.rmtree(work, ignore_errors=True)
    fields = [
        "arm",
        "question_type",
        "status",
        "reason",
        "questions",
        "correct",
        "accuracy",
        "ci95",
        "correct_strict",
    ]
    with (x.out / "qa_results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(summary)
    info = {
        "dataset_file": x.data.name, "dataset_sha256": lme.sha256(x.data),
        "judge_source_sha256": lme.sha256(x.judge_source),
        "instances": len(everything), "questions_run": len(questions), "seed": x.seed,
        "abstention_in_sample": sum(1 for q in questions if is_abstention(q)),
        "arms": arms, "sessions_given": x.top, "answering_model": x.model,
        "judge_model": x.judge_model, "model_calls": calls, "embed_model": x.embed_model,
        "differs_from_the_paper": [
            "a stratified sample, not the 500 questions",
            "Claude answers and judges (the paper's judge is GPT-4o)",
            "raw session text found by search; no observer, no summaries",
        ],
    }  # fmt: skip
    (x.out / "qa_run.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    for s in summary:
        if s["question_type"] == "all":
            head = f"{s['arm']:<16} {s['status']:<13} n={s['questions']}"
            print(f"{head} {s.get('accuracy', '')} {s.get('ci95', '')} {s.get('reason', '')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
