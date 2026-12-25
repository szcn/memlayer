#!/usr/bin/env python3
"""Memlayer retrieval benchmark runner. Standard library only, Python 3.9+.

    python3 bench/run.py --source . --out bench/results/<name>     # every available profile
    python3 bench/run.py --source . --profiles lite --repeats 5

What it does, per profile: builds a temporary project, installs Memlayer into it with the
adapter's install command, writes the synthetic corpus as one file per record, indexes, then runs
every query through the real search command (and, where the profile has automatic recall, through
the real UserPromptSubmit hook). Nothing outside the temporary directory and --out is written.

A profile is measured only when it can really run: a profile the source does not implement, or
whose model is not installed, is reported as "not measured" with the reason. A fallback result is
never reported under the name of the profile that fell back.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metrics  # noqa: E402

OLLAMA = "http://127.0.0.1:11434"
CSV_FIELDS = [
    "profile",
    "status",
    "reason",
    "queries",
    "labelled_queries",
    "repeats",
    "recall_at_5",
    "precision_at_3",
    "ndcg_at_5",
    "top1_rate",
    "newer_first_rate",
    "semantic_list_share",
    "false_auto_recall_rate",
    "auto_recall_hit_rate",
    "cold_p50_ms",
    "cold_p95_ms",
    "warm_p50_ms",
    "warm_p95_ms",
    "index_seconds",
    "records_indexed",
    "records_without_vector",
    "peak_child_rss_mb",
    "context_chars_mean",
    "context_tokens",
    "model",
    "model_disk_bytes",
    "reranked_share",
    "rerank_fallbacks",
    "rerank_p50_ms",
    "reranker_start_ms",
]


def read_jsonl(p: Path) -> list:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def fill(template: list, **kw: str) -> list:
    return [str(part).format(**kw) for part in template]


def installed_models() -> dict:
    """{name without tag: size in bytes} of the local Ollama, {} when it does not answer."""
    try:
        with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=3) as r:
            data = json.load(r)
    except Exception:  # noqa: BLE001 - "not reachable" is a result, not an error
        return {}
    out = {}
    for m in data.get("models", []):
        out[str(m.get("name", "")).split(":")[0]] = int(m.get("size") or 0)
    return out


def run(cmd: list, env: dict, cwd: Path, stdin: str = "", timeout: float = 600.0):
    t0 = time.perf_counter()
    p = subprocess.run(
        cmd, env=env, cwd=str(cwd), input=stdin, capture_output=True, text=True, timeout=timeout
    )
    return p, (time.perf_counter() - t0) * 1000.0


def peak_child_rss_mb() -> float:
    v = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return (
        v / (1024 * 1024) if sys.platform == "darwin" else v / 1024
    )  # bytes on macOS, KiB on Linux


def write_corpus(project: Path, corpus_dir: str, records: list) -> None:
    d = project / corpus_dir
    d.mkdir(parents=True, exist_ok=True)
    for r in records:
        body = "# {title} ({date})\n\n{text}\n".format(**r)
        (d / "{date}-{id}.md".format(**r)).write_text(body, encoding="utf-8")


def record_id(path: str) -> str:
    """'<dir>/2026-01-08-d-cache-ttl-v1.md' -> 'd-cache-ttl-v1'."""
    return Path(path).stem[11:]


def measure(
    name: str,
    spec: dict,
    ad: dict,
    source: Path,
    records: list,
    queries: list,
    repeats: int,
    index_seconds: int,
    keep: bool,
) -> tuple:
    row = {k: "" for k in CSV_FIELDS}
    row.update(profile=name, queries=len(queries), repeats=repeats)
    detail: list = []
    if not spec.get("available"):
        row.update(status="not measured", reason=spec.get("reason", "not available"))
        return row, detail
    model = spec.get("requires_model")
    if model:
        models = installed_models()
        if model not in models:
            row.update(
                status="not measured",
                model=model,
                reason=f"model '{model}' is not installed in the local runtime",
            )
            return row, detail
        row.update(model=model, model_disk_bytes=models[model])
    tmp = Path(tempfile.mkdtemp(prefix="memlayer-bench-"))
    try:
        project = tmp / "project"
        project.mkdir()
        subprocess.run(["git", "init", "-q", str(project)], check=True)
        kw = dict(source=str(source), project=str(project), index_seconds=str(index_seconds))
        env = {k: v for k, v in os.environ.items() if not k.startswith("MEMLAYER_")}
        env.update(ad["base_env"])
        env.update(spec.get("env", {}))
        env[ad["data_dir_env"]] = str(tmp / "data")
        p, _ = run(fill(ad["install"], **kw), env, project)
        if p.returncode != 0:
            row.update(status="failed", reason="install: " + (p.stderr or p.stdout).strip()[-200:])
            return row, detail
        prof = project / ad["profile_file"]
        cfg = json.loads(prof.read_text(encoding="utf-8"))
        cfg.update(ad["profile_set"])
        prof.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        write_corpus(project, ad["corpus_dir"], records)
        p, ms = run(fill(ad["index"], **kw), env, project)
        if p.returncode != 0:
            row.update(status="failed", reason="index: " + (p.stderr or p.stdout).strip()[-200:])
            return row, detail
        row["index_seconds"] = round(ms / 1000.0, 2)
        try:
            out = json.loads(p.stdout.strip().splitlines()[-1])
            row["records_indexed"] = out.get("total", "")
            row["records_without_vector"] = out.get("without_vector", "")
        except (ValueError, IndexError):
            pass
        if model and row["records_without_vector"] not in ("", 0):
            # vectors are missing: what would run is the word search, i.e. another profile
            row.update(
                status="not measured",
                reason="{} record(s) have no vector after indexing; the result would be "
                "the fallback, not this profile".format(row["records_without_vector"]),
            )
            return row, detail
        reranker = bool(spec.get("requires_reranker"))
        if reranker:
            # the helper is started and probed BEFORE the queries: a search that meets a helper
            # that is still starting keeps the RRF order, which would be a fallback, not a result
            p, ms = run(fill(ad["reranker_start"], **kw), env, project, timeout=180.0)
            row["reranker_start_ms"] = round(ms, 0)
            if p.returncode != 0:
                row.update(
                    status="not measured",
                    reason="reranker not ready: " + (p.stdout or p.stderr).strip()[-160:],
                )
                return row, detail
        cold, warm, rec5, prec3, ndcg5, newer, sem, top1 = [], [], [], [], [], [], [], []
        by_ce, fallbacks, rerank_ms, fallback_why = [], 0, [], ""
        how = ""
        for q in queries:
            ranked: list = []
            for rep in range(repeats):
                p, ms = run(fill(ad["search"], query=q["text"], n="5", **kw), env, project)
                (cold if rep == 0 else warm).append(ms)
                if rep == 0:
                    try:
                        res = json.loads(p.stdout or "[]")
                    except ValueError:
                        res = []
                    info: dict = {}
                    if isinstance(res, dict):  # search --meta: {"results": [...], "retrieval": {…}}
                        info = res.get("retrieval") or {}
                        res = res.get("results") or []
                    how = str(info.get("ranked_by") or "")
                    if how and info.get("reason"):
                        how += ": " + str(info["reason"])
                    if reranker:
                        scored = info.get("ranked_by") == "cross-encoder"
                        by_ce.append(1.0 if scored else 0.0)
                        if scored:
                            rerank_ms.append(float(info.get("ms") or 0))
                        if info.get("fallback"):
                            fallbacks += 1
                            fallback_why = fallback_why or str(info.get("reason") or "")
                    ranked = metrics.dedupe(record_id(r[ad["result_path_field"]]) for r in res)
                    if q["relevant"]:
                        lists = [r.get(ad["result_lists_field"], []) for r in res]
                        sem.append(
                            1.0 if any(ad["semantic_list_name"] in x for x in lists) else 0.0
                        )
            rec5.append(metrics.recall_at(ranked, q["relevant"], 5))
            if q["relevant"]:
                top1.append(1.0 if ranked[:1] and ranked[0] in q["relevant"] else 0.0)
            prec3.append(
                metrics.precision_at(ranked, q["relevant"], 3, q.get("also_acceptable", ()))
            )
            ndcg5.append(metrics.ndcg_at(ranked, q["relevant"], 5))
            o = metrics.order_respected(ranked, q.get("must_rank_above", ()))
            newer.append(None if o is None else float(o))
            detail.append(
                {
                    "profile": name,
                    "query": q["id"],
                    "category": q["category"],
                    "lang": q["lang"],
                    "ranked": ranked,
                    "relevant": q["relevant"],
                    "ranked_how": how,
                }
            )
        if model and not any(sem):
            row.update(
                status="not measured",
                reason="no result came from the semantic list; the embedding model did "
                f"not take part (fallback), so this is not a {name} result",
            )
            return row, detail
        if reranker:
            row.update(
                reranked_share=_r(metrics.mean(by_ce)),
                rerank_fallbacks=fallbacks,
                rerank_p50_ms=_r(metrics.percentile(rerank_ms, 50), 1) if rerank_ms else "",
            )
            if fallbacks or not any(by_ce):
                # a query the cross-encoder did not score because it could not is ranked by RRF:
                # that is the Standard result, never reported as this profile's
                why = fallback_why or "no query was scored by the cross-encoder"
                row.update(
                    status="not measured",
                    reason=f"{fallbacks} of {len(by_ce)} queries fell back to RRF ({why}); "
                    f"this is not a {name} result",
                )
                return row, detail
        row.update(
            status="measured",
            labelled_queries=sum(1 for q in queries if q["relevant"]),
            recall_at_5=_r(metrics.mean(rec5)),
            precision_at_3=_r(metrics.mean(prec3)),
            ndcg_at_5=_r(metrics.mean(ndcg5)),
            top1_rate=_r(metrics.mean(top1)),
            newer_first_rate=_r(metrics.mean(newer)),
            semantic_list_share=_r(metrics.mean(sem)),
            cold_p50_ms=_r(metrics.percentile(cold, 50), 1),
            cold_p95_ms=_r(metrics.percentile(cold, 95), 1),
            warm_p50_ms=_r(metrics.percentile(warm, 50), 1),
            warm_p95_ms=_r(metrics.percentile(warm, 95), 1),
        )
        if spec.get("auto_recall"):
            false_counts, hits, chars = [], [], []
            for n, q in enumerate(queries):
                inp = {
                    "session_id": f"bench-{name}-{n}",
                    "hook_event_name": "UserPromptSubmit",
                    "prompt": q["text"],
                }
                p, _ = run(fill(ad["hook_prompt"], **kw), env, project, stdin=json.dumps(inp))
                ctx = ""
                try:
                    ctx = json.loads(p.stdout)["hookSpecificOutput"]["additionalContext"]
                except (ValueError, KeyError, TypeError):
                    ctx = p.stdout if p.stdout and not p.stdout.lstrip().startswith("{") else ""
                items = sum(1 for x in ctx.splitlines() if x.startswith(ad["recall_item_prefix"]))
                if q["category"] == "irrelevant":
                    false_counts.append(items)
                else:
                    hits.append(1.0 if items else 0.0)
                    if items:
                        chars.append(float(len(ctx)))
            row.update(
                false_auto_recall_rate=_r(metrics.false_recall_rate(false_counts)),
                auto_recall_hit_rate=_r(metrics.mean(hits)),
                context_chars_mean=_r(metrics.mean(chars), 0),
            )
        else:
            row.update(
                false_auto_recall_rate="N/A", auto_recall_hit_rate="N/A", context_chars_mean="N/A"
            )
        row["context_tokens"] = "not measured"
        row["peak_child_rss_mb"] = round(peak_child_rss_mb(), 1)
        return row, detail
    finally:
        if spec.get("requires_reranker") and ad.get("reranker_stop"):
            with contextlib.suppress(Exception):
                run(fill(ad["reranker_stop"], source=str(source), project=str(tmp / "project"),
                         index_seconds="0"), env, tmp, timeout=30.0)  # fmt: skip
        if keep:
            print(f"kept: {tmp}", file=sys.stderr)
        else:
            shutil.rmtree(tmp, ignore_errors=True)


def _r(v, nd: int = 3):  # noqa: ANN001, ANN202
    return "" if v is None else round(v, nd)


def main(argv=None) -> int:  # noqa: ANN001
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", default=str(HERE.parent), help="Memlayer checkout to measure")
    ap.add_argument("--adapter", default=str(HERE / "adapters" / "classic.json"))
    ap.add_argument("--dataset", default=str(HERE / "dataset"))
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--profiles", default="", help="comma separated; default: all in the adapter")
    ap.add_argument("--repeats", type=int, default=3, help="runs per query (first = cold)")
    ap.add_argument(
        "--index-seconds", type=int, default=600, help="vector budget of the index step"
    )
    ap.add_argument("--keep", action="store_true", help="keep the temporary projects")
    x = ap.parse_args(argv)
    ad = json.loads(Path(x.adapter).read_text(encoding="utf-8"))
    records = read_jsonl(Path(x.dataset) / "records.jsonl")
    queries = read_jsonl(Path(x.dataset) / "queries.jsonl")
    names = [n for n in x.profiles.split(",") if n] or list(ad["profiles"])
    source = Path(x.source).resolve()
    rows, details = [], []
    for name in names:
        row, detail = measure(
            name,
            ad["profiles"][name],
            ad,
            source,
            records,
            queries,
            max(1, x.repeats),
            x.index_seconds,
            x.keep,
        )
        rows.append(row)
        details += detail
        print(f"{name:<22} {row['status']} {row['reason']}", file=sys.stderr)
    out = Path(x.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    cats: dict = {}
    for d in details:
        cats.setdefault((d["profile"], d["category"], d["lang"]), []).append(d)
    with (out / "by_category.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["profile", "category", "lang", "queries", "recall_at_5", "ndcg_at_5"])
        for (prof, cat, lang), ds in sorted(cats.items()):
            rec = metrics.mean(metrics.recall_at(d["ranked"], d["relevant"], 5) for d in ds)
            ndcg = metrics.mean(metrics.ndcg_at(d["ranked"], d["relevant"], 5) for d in ds)
            w.writerow([prof, cat, lang, len(ds), _r(rec), _r(ndcg)])
    meta = {
        "adapter": Path(x.adapter).name,
        "records": len(records),
        "queries": len(queries),
        "repeats": max(1, x.repeats),
        "machine": platform.machine(),
        "system": platform.system(),
        "release": platform.release(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "notes": [
            "peak_child_rss_mb covers the search and hook processes, not the model runtime",
            "context_tokens is not measured; context_chars_mean is characters of injected text",
            "synthetic data: scores say nothing about any real project's records",
        ],
    }
    (out / "run.json").write_text(
        json.dumps({"meta": meta, "rows": rows, "per_query": details}, ensure_ascii=False, indent=1)
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
