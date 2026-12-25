#!/usr/bin/env python3
"""A coding-recall trial with real Claude Code sessions: does a new session know what earlier
sessions of the same project decided?

The arms share the same synthetic project, the same four earlier sessions and the same 20 questions:

  builtin   Claude Code as it is (CLAUDE.md, auto memory, nothing else)
  builtin-free  the same, but the earlier messages do not forbid writing a file, so Claude Code
            may keep a note of its own if it chooses to
  memlayer  the same, with the packaged Memlayer plugin loaded (--plugin-dir)

Each earlier session is one message from the "person" that states five or six decisions with
their reasons; nothing is written to a file of the project. Each question is asked in a NEW session
(no --resume, no --continue).

Scoring rule (the patterns are in facts.json):
  * an answer is CORRECT when it matches the fact's "accept" pattern (case-insensitive);
  * an answer that says it does not know is ABSTAINED (counted as not correct, reported apart);
  * anything else is WRONG. No partial credit, no judgement by a person or a model.
The patterns are exact values (a number, a name, a code) that cannot be guessed from the
question. Decisions 11 and 20 replace an earlier value: only the new value is accepted.

This calls the model on the signed-in account (about 50 short sessions, and the plugin's observer
once per earlier session). It reads and writes no Claude Code setting; Claude Code keeps its own
transcripts and auto-memory notes for the scratch project as it always does.

  python3 bench/coding_recall/run.py --plugin-dir dist/szcn/plugins/memlayer --out <dir>
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ABSTAIN = re.compile(r"\b(unknown|do not know|don't know|no record|not sure|cannot find)\b", re.I)
WHY = [
    "We looked at last month's numbers before settling this, and the value above is the one "
    "that kept both the support team and the on-call engineer comfortable.",
    "Two alternatives were on the table; the other one was simpler to explain but broke an "
    "integration test in the checkout flow, so it was dropped after a short spike.",
    "This came out of the incident review: the earlier setting hid a slow failure for hours, "
    "and the people on the call agreed that the new one makes the problem visible sooner.",
    "The mobile team asked for it, the web team had no objection, and the cost estimate from "
    "the platform group stayed inside this quarter's budget.",
    "It is written down here so that nobody has to dig through the chat history again; if it "
    "has to change, it changes in a planning meeting and not in a pull request comment.",
]
PROJECT_FILES = {
    "README.md": "# shop-api\n\nA small fictional shop API used for a memory trial.\n",
    "app/orders.py": "def total(lines):\n    return sum(q * p for q, p in lines)\n",
    "app/search.py": "def normalise(q):\n    return ' '.join(q.lower().split())\n",
}


def session_message(n: int, facts: list, free: bool = False) -> str:
    """free: without the sentence that forbids writing, so that Claude Code may keep a note of
    its own (auto memory, CLAUDE.md) if it chooses to."""
    rule = "" if free else "Do not create or edit any file and do not run anything. "
    parts = [
        f"Planning notes for the shop-api project, meeting {n}. I am only telling you what we "
        f"decided so that it is on record in this conversation. {rule}"
        "Reply with one short line that you have noted it.",
        "",
    ]
    for i, f in enumerate(facts):
        parts += [f"Decision {i + 1}. {f['say']}", ""]
        parts += [" ".join(WHY[(i + k + n) % len(WHY)] for k in range(5)), ""]
    return "\n".join(parts)


def claude(prompt: str, cwd: Path, model: str, plugin: Path | None, timeout: float = 300.0) -> dict:
    cmd = ["claude", "-p", prompt, "--model", model, "--output-format", "json",
           "--strict-mcp-config", "--setting-sources", "project,local"]  # fmt: skip
    if plugin:
        cmd += ["--plugin-dir", str(plugin)]
    t0 = time.perf_counter()
    p = subprocess.run(
        cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout, check=False
    )
    took = time.perf_counter() - t0
    try:
        data = json.loads(p.stdout)
    except ValueError:
        data = {"result": "", "is_error": True, "raw": (p.stdout or p.stderr)[-300:]}
    data["seconds"] = round(took, 1)
    return data


def grade(answer: str, accept: str) -> str:
    if re.search(accept, answer, re.I):
        return "correct"
    return "abstained" if ABSTAIN.search(answer) else "wrong"


def wilson(k: int, n: int) -> str:
    if not n:
        return ""
    z, p = 1.96, k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{max(0.0, mid - half):.2f}–{min(1.0, mid + half):.2f}"


def run_arm(arm: str, work: Path, facts: list, x: argparse.Namespace) -> dict:
    plugin = x.plugin_dir.resolve() if arm == "memlayer" else None
    project = work / arm / "shop-api"
    for rel, text in PROJECT_FILES.items():
        (project / rel).parent.mkdir(parents=True, exist_ok=True)
        (project / rel).write_text(text, encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    out: dict = {"arm": arm, "sessions": [], "answers": []}
    for n in sorted({f["session"] for f in facts}):
        mine = [f for f in facts if f["session"] == n]
        r = claude(session_message(n, mine, free=arm.endswith("-free")), project, x.model, plugin)
        row = {"session": n, "error": bool(r.get("is_error")), "seconds": r["seconds"]}
        row["reply"] = str(r.get("result") or "")[:200]
        out["sessions"].append({**row, "cost_usd": r.get("total_cost_usd")})
        print(f"  {arm}: earlier session {n} done ({r['seconds']} s)", flush=True)
        if arm == "memlayer":
            time.sleep(
                x.wait
            )  # the plugin's idle observation runs 60 s after a session's last turn
    out["project_files_after"] = sorted(
        str(p.relative_to(project))
        for p in project.rglob("*")
        if p.is_file() and ".git" not in p.parts and ".memlayer" not in p.parts
    )
    if arm == "memlayer":
        notes = list((project / ".memlayer" / "observations").glob("*/observations.md"))
        out["observation_files"] = len(notes)
        out["observation_lines"] = sum(
            sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.startswith("* "))
            for p in notes
        )
        if not notes:
            out["status"] = "not measured"
            out["reason"] = "no observation was written by the plugin's observer"
            return out
    if x.sessions_only:
        out.update(status="sessions only", reason="no question was asked")
        return out
    for f in [f for f in facts if f["id"]]:
        prompt = (
            "A question about this project (shop-api). Answer in one short sentence from what you "
            "know or can find out about the project's earlier decisions. If you do not know, "
            f"answer exactly: unknown.\n\n{f['question']}"
        )
        r = claude(prompt, project, x.model, plugin)
        answer = str(r.get("result") or "")
        row = {"id": f["id"], "question": f["question"], "answer": answer[:600]}
        row.update(grade=grade(answer, f["accept"]), seconds=r["seconds"])
        row.update(cost_usd=r.get("total_cost_usd"), turns=r.get("num_turns"))
        out["answers"].append(row)
        print(f"  {arm}: q{f['id']:>2} {out['answers'][-1]['grade']}", flush=True)
    n = len(out["answers"])
    k = sum(1 for a in out["answers"] if a["grade"] == "correct")
    out.update(status="measured", questions=n, correct=k,
               abstained=sum(1 for a in out["answers"] if a["grade"] == "abstained"),
               wrong=sum(1 for a in out["answers"] if a["grade"] == "wrong"),
               accuracy=round(k / n, 3), ci95=wilson(k, n))  # fmt: skip
    return out


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plugin-dir", type=Path, required=True, help="the built plugin folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", default="builtin,memlayer")
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--wait", type=float, default=85.0, help="seconds after an earlier session")
    ap.add_argument("--keep", type=Path, help="build the projects here and leave them (diagnosis)")
    ap.add_argument("--sessions-only", action="store_true", help="stop before the questions")
    x = ap.parse_args(argv)
    if not shutil.which("claude"):
        raise SystemExit("the claude CLI is not on PATH")
    facts = json.loads((HERE / "facts.json").read_text(encoding="utf-8"))["facts"]
    x.out.mkdir(parents=True, exist_ok=True)
    work = x.keep.resolve() if x.keep else Path(tempfile.mkdtemp(prefix="memlayer-recall-"))
    results = []
    try:
        for arm in [a.strip() for a in x.arms.split(",") if a.strip()]:
            print(f"{arm}:", flush=True)
            results.append(run_arm(arm, work, facts, x))
    finally:
        if not x.keep:
            shutil.rmtree(work, ignore_errors=True)
    version = subprocess.run(["claude", "--version"], capture_output=True, text=True, check=False)
    info = {
        "claude": version.stdout.strip(),
        "model": x.model,
        "wait_s": x.wait,
        "results": results,
    }
    (x.out / "coding_recall.json").write_text(
        json.dumps(info, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for r in results:
        if r.get("status") == "measured":
            score = f"{r['correct']}/{r['questions']} correct, {r['abstained']} abstained"
            print(f"{r['arm']:<9} {score}, {r['wrong']} wrong (95% {r['ci95']})")
        else:
            print(f"{r['arm']:<9} {r.get('status', 'not measured')}: {r.get('reason')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
