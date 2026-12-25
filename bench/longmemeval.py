#!/usr/bin/env python3
"""Retrieval on LongMemEval (Wu et al., ICLR 2025) with the memory layer's search.

For each question the haystack sessions are written as Markdown documents, indexed in a data
root of their own, and searched with the question. A session counts as found when one of its
parts is among the results; ranks are per session (first part wins). Reported, per profile:
Recall@1/5/10 (any / all evidence sessions), nDCG@10, MRR, search time, by question type.

What this measures and what it does not:
- It measures the search engine on raw session text (the "document" path: ``extra_sources``,
  ``search --docs``). No observer or reflector runs, so no Claude call is made and the layer's
  own summaries are not what is searched.
- Abstention questions (id ending ``_abs``) have no evidence to find and are skipped, as in the
  benchmark's own retrieval evaluation.
- A profile whose model did not take part (no vectors, or a rerank that fell back to RRF) is
  "not measured": a fallback is never reported as that profile's result.
- "none" is the arm without a memory layer: nothing is retrieved, so every retrieval metric is 0
  by definition. It is printed for the comparison, not measured.

The dataset is not part of this repository. Get it yourself (see docs/benchmark.md for the
source, size and licence) and pass the file with --data.

  python3 bench/longmemeval.py --data .build-cache/longmemeval_s_cleaned.json \\
      --profiles lite --out bench/results/<label>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metrics  # noqa: E402
from run import fill, installed_models, run  # noqa: E402

KS = (1, 5, 10)
ARMS = {
    "lite": {"MEMLAYER_RETRIEVAL_PROFILE": "lite"},
    "standard": {"MEMLAYER_RETRIEVAL_PROFILE": "standard"},
    "advanced-always": {"MEMLAYER_RETRIEVAL_PROFILE": "advanced", "MEMLAYER_RERANK_MODE": "always"},
    "advanced-uncertain": {
        "MEMLAYER_RETRIEVAL_PROFILE": "advanced",
        "MEMLAYER_RERANK_MODE": "uncertain",
    },
}
TOOL = "tools/memlayer/memory.py"  # in the project Memlayer is installed into
DB = "documents.db"  # in the data root
METRICS = [f"recall_any@{k}" for k in KS] + [f"recall_all@{k}" for k in KS] + ["ndcg@10", "mrr"]
CSV_FIELDS = [
    "arm", "question_type", "status", "reason", "questions", *METRICS,
    *[f"{m}_ci95" for m in ("recall_any@5", "ndcg@10")],
    "search_p50_ms", "search_p95_ms", "index_s_mean", "parts_mean", "sessions_mean",
    "reranked_share", "fallbacks",
]  # fmt: skip
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


# ---------------------------------------------------------------- the dataset
def load(path: Path) -> list:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data or "haystack_sessions" not in data[0]:
        raise SystemExit(f"{path}: not a LongMemEval file (a list of question instances)")
    return data


def answerable(questions: list) -> list:
    return [
        q for q in questions
        if not str(q["question_id"]).endswith("_abs") and q.get("answer_session_ids")
    ]  # fmt: skip


def sample(questions: list, n: int, seed: int) -> list:
    """A stratified sample: each question type keeps its share (at least one each)."""
    if not n or n >= len(questions):
        return list(questions)
    rng = random.Random(seed)
    by_type: dict = {}
    for q in questions:
        by_type.setdefault(q["question_type"], []).append(q)
    out = []
    for kind in sorted(by_type):
        group = by_type[kind]
        take = max(1, round(n * len(group) / len(questions)))
        out += rng.sample(group, min(take, len(group)))
    return out


def session_markdown(session_id: str, date: str, turns: list) -> str:
    lines = [f"# Conversation of {date or 'unknown date'}", ""]
    for t in turns:
        who = "User" if t.get("role") == "user" else "Assistant"
        lines += [f"**{who}:** {str(t.get('content', '')).strip()}", ""]
    return "\n".join(lines)


def write_haystack(folder: Path, q: dict) -> dict:
    """One Markdown file per session; returns {file stem: session id}."""
    folder.mkdir(parents=True, exist_ok=True)
    names = {}
    dates = q.get("haystack_dates") or []
    for i, (sid, turns) in enumerate(zip(q["haystack_session_ids"], q["haystack_sessions"])):
        stem = f"s{i:03d}-{_SAFE.sub('-', str(sid))[:60]}"
        date = dates[i] if i < len(dates) else ""
        (folder / f"{stem}.md").write_text(session_markdown(sid, date, turns), encoding="utf-8")
        names[stem] = sid
    return names


# ---------------------------------------------------------------- metrics
def mrr(ranked: list, relevant: set) -> float:
    for i, r in enumerate(ranked, 1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def score(ranked: list, relevant: list) -> dict:
    rel = set(relevant)
    out = {}
    for k in KS:
        top = set(ranked[:k])
        out[f"recall_any@{k}"] = 1.0 if top & rel else 0.0
        out[f"recall_all@{k}"] = 1.0 if rel <= top else 0.0
    out["ndcg@10"] = metrics.ndcg_at(ranked, rel, 10) or 0.0
    out["mrr"] = mrr(ranked, rel)
    return out


def ci95(values: list, seed: int = 7, rounds: int = 2000) -> str:
    """Percentile bootstrap interval of the mean, as "lo–hi"; "" for fewer than two values."""
    if len(values) < 2:
        return ""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(rounds))
    return f"{means[int(0.025 * rounds)]:.3f}–{means[int(0.975 * rounds) - 1]:.3f}"


def summarise(arm: str, kind: str, rows: list) -> dict:
    out = {"arm": arm, "question_type": kind, "status": "measured", "questions": len(rows)}
    for m in METRICS:
        out[m] = round(sum(r[m] for r in rows) / len(rows), 3)
    for m in ("recall_any@5", "ndcg@10"):
        out[f"{m}_ci95"] = ci95([r[m] for r in rows])
    ms = [r["search_ms"] for r in rows]
    out["search_p50_ms"] = round(metrics.percentile(ms, 50), 1)
    out["search_p95_ms"] = round(metrics.percentile(ms, 95), 1)
    out["index_s_mean"] = round(sum(r["index_s"] for r in rows) / len(rows), 2)
    out["parts_mean"] = round(sum(r["parts"] for r in rows) / len(rows), 1)
    out["sessions_mean"] = round(sum(r["sessions"] for r in rows) / len(rows), 1)
    scored = [r["ranked_by"] == "cross-encoder" for r in rows]
    out["reranked_share"] = round(sum(scored) / len(rows), 3) if arm.startswith("advanced") else ""
    out["fallbacks"] = sum(1 for r in rows if r["fallback"])
    return out


# ---------------------------------------------------------------- one arm
def index_facts(db: Path) -> tuple:
    """(parts, parts with a vector) of the documents index; (0, 0) when there is none."""
    if not db.is_file():
        return 0, 0
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return tuple(c.execute("SELECT count(*), count(vector) FROM records").fetchone())
    except sqlite3.Error:
        return 0, 0
    finally:
        c.close()


def measure(arm: str, questions: list, work: Path, x: argparse.Namespace) -> tuple:
    """(per-question rows, why the arm is not measured — "" when it is)."""
    project = work / "project"
    base = {k: v for k, v in os.environ.items() if not k.startswith("MEMLAYER_")}
    env = {**base, **ARMS[arm], "MEMLAYER_ENABLED": "1"}
    needs_vectors = arm != "lite"
    if needs_vectors:
        env["MEMLAYER_DOC_EMBED_MODEL"] = x.embed_model
        if x.embed_model.split(":")[0] not in installed_models():
            return [], f"embedding model {x.embed_model} is not installed or the runtime is down"
    else:
        env["MEMLAYER_EMBED"] = "off"
    memory = [sys.executable, str(project / TOOL)]
    if arm.startswith("advanced"):
        p, _ = run([*memory, "reranker", "probe"], env, project, timeout=180.0)
        if p.returncode != 0:
            return [], "the reranker did not answer its probe: " + (p.stderr or p.stdout)[-200:]
    rows = []
    for i, q in enumerate(questions, 1):
        qdir = work / "q"
        shutil.rmtree(qdir, ignore_errors=True)
        names = write_haystack(qdir / "sessions", q)
        qenv = {
            **env,
            "MEMLAYER_DATA_DIR": str(qdir / "data"),
            "MEMLAYER_EXTRA_SOURCES": str(qdir / "sessions"),
        }
        t0 = time.perf_counter()
        p, _ = run(
            [*memory, "index", "--seconds", str(x.index_seconds)],
            qenv,
            project,
            timeout=x.index_seconds + 120,
        )
        index_s = time.perf_counter() - t0
        if p.returncode != 0:
            return rows, f"index failed on {q['question_id']}: " + (p.stderr or p.stdout)[-200:]
        parts, vectors = index_facts(qdir / "data" / DB)
        if needs_vectors and vectors < parts:
            return rows, (
                f"{parts - vectors} of {parts} parts of {q['question_id']} have no vector after "
                f"{x.index_seconds} s: the search would be the fallback, not this profile"
            )
        cmd = [*memory, "search", q["question"], "--docs", "--json", "--meta", "-n", str(x.n)]
        p, ms = run(cmd, qenv, project, timeout=120.0)
        if p.returncode != 0:
            return rows, f"search failed on {q['question_id']}: " + (p.stderr or p.stdout)[-200:]
        data = json.loads(p.stdout)
        info = data.get("retrieval") or {}
        ranked = metrics.dedupe(
            names.get(Path(str(r.get("path", ""))).stem, "") for r in data.get("results", [])
        )
        ranked = [r for r in ranked if r]
        row = {
            "question_id": q["question_id"],
            "question_type": q["question_type"],
            "evidence": list(q["answer_session_ids"]),
            "ranked": ranked[:10],
            "search_ms": round(ms, 1),
            "index_s": round(index_s, 2),
            "parts": parts,
            "sessions": len(names),
            "active": info.get("active", ""),
            "ranked_by": info.get("ranked_by", ""),
            "fallback": bool(info.get("fallback")) or bool(info.get("fallback_reason")),
            "reason": str(info.get("reason") or info.get("fallback_reason") or ""),
            **score(ranked, q["answer_session_ids"]),
        }
        rows.append(row)
        if x.progress and (i % x.progress == 0 or i == len(questions)):
            mean = sum(r["recall_any@5"] for r in rows) / len(rows)
            print(f"  {arm}: {i}/{len(questions)} · recall_any@5 so far {mean:.3f}", flush=True)
    shutil.rmtree(work / "q", ignore_errors=True)
    want = ARMS[arm]["MEMLAYER_RETRIEVAL_PROFILE"]
    fell = [r for r in rows if r["active"] and r["active"] != want]
    if fell:
        return rows, (
            f"{len(fell)} of {len(rows)} searches ran as {fell[0]['active']} "
            f"({fell[0]['reason'] or 'no reason given'}): not a {arm} result"
        )
    if arm.startswith("advanced"):
        bad = [r for r in rows if r["fallback"] and r["ranked_by"] != "cross-encoder"]
        if bad or not any(r["ranked_by"] == "cross-encoder" for r in rows):
            why = bad[0]["reason"] if bad else "no query was scored by the cross-encoder"
            return rows, f"{len(bad)} of {len(rows)} queries fell back to RRF ({why})"
    return rows, ""


# ---------------------------------------------------------------- run
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, required=True, help="a LongMemEval JSON file")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", type=Path, default=HERE.parent, help="the memlayer checkout")
    ap.add_argument("--profiles", default="lite", help="comma separated: " + ", ".join(ARMS))
    ap.add_argument("--sample", type=int, default=0, help="questions (stratified); 0 = all")
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("-n", type=int, default=60, help="parts asked of each search")
    ap.add_argument("--index-seconds", type=float, default=600.0)
    ap.add_argument("--embed-model", default="bge-m3")
    ap.add_argument("--progress", type=int, default=25)
    x = ap.parse_args(argv)
    arms = [a.strip() for a in x.profiles.split(",") if a.strip()]
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        raise SystemExit(f"unknown profile(s): {', '.join(unknown)}")
    everything = load(x.data)
    usable = answerable(everything)
    questions = sample(usable, x.sample, x.seed)
    x.out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="memlayer-lme-"))
    summary, per_question = [], {}
    try:
        project = work / "project"
        project.mkdir()
        subprocess.run(["git", "init", "-q", str(project)], check=True)
        p, _ = run(
            fill(
                ["{py}", "-I", "{source}/install.py", "install", "{project}"],
                py=sys.executable,
                source=str(x.source),
                project=str(project),
            ),
            dict(os.environ),
            work,
        )
        if p.returncode != 0:
            raise SystemExit("install failed: " + (p.stderr or p.stdout)[-300:])
        for arm in arms:
            print(f"{arm}: {len(questions)} questions", flush=True)
            rows, why = measure(arm, questions, work, x)
            per_question[arm] = rows
            if why:
                summary.append(
                    {
                        "arm": arm,
                        "question_type": "all",
                        "status": "not measured",
                        "reason": why,
                        "questions": len(rows),
                    }
                )
                print(f"  {arm}: not measured — {why}", flush=True)
                continue
            summary.append(summarise(arm, "all", rows))
            for kind in sorted({r["question_type"] for r in rows}):
                summary.append(
                    summarise(arm, kind, [r for r in rows if r["question_type"] == kind])
                )
        if any(a.startswith("advanced") for a in arms):
            memory = [sys.executable, str(project / TOOL)]
            run([*memory, "reranker", "stop"], dict(os.environ), project, timeout=60.0)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    none = {
        "arm": "none",
        "question_type": "all",
        "status": "by definition",
        "questions": len(questions),
        "reason": "no memory layer: nothing is retrieved",
        **dict.fromkeys(METRICS, 0.0),
    }
    summary.append(none)
    with (x.out / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(summary)
    with (x.out / "per_question.jsonl").open("w", encoding="utf-8") as fh:
        for arm, rows in per_question.items():
            for r in rows:
                fh.write(json.dumps({"arm": arm, **r}, ensure_ascii=False) + "\n")
    info = {
        "dataset_file": x.data.name,
        "dataset_sha256": sha256(x.data),
        "instances": len(everything),
        "answerable": len(usable),
        "questions_run": len(questions),
        "sample": x.sample or "all",
        "seed": x.seed,
        "types": {
            k: sum(1 for q in questions if q["question_type"] == k)
            for k in sorted({q["question_type"] for q in questions})
        },
        "arms": arms,
        "parts_asked": x.n,
        "embed_model": x.embed_model,
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "machine": f"{platform.system()} {platform.machine()}",
        "indexed_as": "documents (extra_sources): one Markdown file per haystack session",
    }
    (x.out / "run.json").write_text(
        json.dumps(info, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for s in summary:
        if s["question_type"] == "all":
            shown = " ".join(
                f"{m}={s.get(m)}"
                for m in ("recall_any@5", "recall_any@10", "ndcg@10", "mrr")
                if m in s
            )
            print(
                f"{s['arm']:<20} {s['status']:<13} n={s['questions']} {shown} {s.get('reason', '')}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
