#!/usr/bin/env python3
"""Draw the README charts from the benchmark result files (standard library only).

Run from the repository root:

    python3 docs/assets/make_charts.py [<repo root> [<output folder>]]

Reads:
  bench/results/longmemeval/qa60/qa_results.csv          (arms: none, lite)
  bench/results/longmemeval/qa60-models/qa_results.csv   (arms: standard, advanced-*)
  bench/results/coding-recall/coding_recall.json         (arms: builtin, memlayer)
Writes docs/assets/longmemeval.svg and docs/assets/coding-recall.svg.

The SVGs have a transparent background and neutral grey text, so they read on
GitHub's light and dark themes.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs" / "assets"

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
# One neutral grey for every text and rule: readable on white and on GitHub's dark
# canvas alike. (A prefers-color-scheme rule is not used: an SVG shown through <img>
# follows the operating system's theme, which need not match GitHub's.)
INK = "#737d87"
STYLE = f"""<style>
  .t  {{ fill: {INK}; font-family: {FONT}; }}
  .ax {{ stroke: {INK}; stroke-opacity: .3; }}
  .ci {{ stroke: {INK}; }}
</style>"""

BLUE = "#2f81f7"  # Memlayer arms / correct
GREY = "#8c959f"  # no memory layer
ABSTAIN = "#afb8c1"  # "don't know": a solid light grey, the same on both themes
WRONG = "#cf222e"


def read_qa(path: Path) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return {r["arm"]: r for r in csv.DictReader(f) if r["question_type"] == "all"}


def text(x, y, s, cls="t", size=13, anchor="start", weight="normal", extra=""):
    return (
        f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
        f'text-anchor="{anchor}" font-weight="{weight}"{extra}>{escape(s)}</text>'
    )


def svg(width, height, body, title, desc):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">\n'
        f'<title id="title">{escape(title)}</title>\n<desc id="desc">{escape(desc)}</desc>\n'
        f"{STYLE}\n" + "\n".join(body) + "\n</svg>\n"
    )


def longmemeval() -> str:
    qa = read_qa(ROOT / "bench/results/longmemeval/qa60/qa_results.csv")
    qa |= read_qa(ROOT / "bench/results/longmemeval/qa60-models/qa_results.csv")
    arms = [
        ("none", "No memory layer", GREY),
        ("lite", "Lite", BLUE),
        ("standard", "Standard", BLUE),
        ("advanced-always", "Advanced · rerank always", BLUE),
        ("advanced-uncertain", "Advanced · rerank if unsure", BLUE),
    ]
    W, H = 760, 372
    x0, x1 = 236, 636  # 0 % .. 100 %
    top, row, bar = 92, 46, 22

    def sx(v):
        return x0 + (x1 - x0) * v

    body = [
        text(24, 32, "LongMemEval_S · end-to-end answer accuracy", size=17, weight="600"),
        text(
            24,
            54,
            "60-question stratified sample (seed 20261224), same questions for every arm. "
            "Sonnet answers, Sonnet judges.",
            cls="t",
            size=12,
        ),
        text(24, 71, "Whiskers: 95 % Wilson interval.", cls="t", size=12),
    ]
    bottom = top + row * len(arms)
    for p in (0, 0.25, 0.5, 0.75, 1.0):
        x = sx(p)
        body.append(
            f'<line class="ax" x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{bottom - 10}" '
            f'stroke-width="1"/>'
        )
        body.append(text(x, bottom + 6, f"{int(p * 100)} %", cls="t", size=11, anchor="middle"))
    desc = []
    for i, (key, label, color) in enumerate(arms):
        r = qa[key]
        n, c, acc = int(r["questions"]), int(r["correct"]), float(r["accuracy"])
        lo, hi = (float(v) for v in r["ci95"].replace("–", "-").split("-"))
        yc = top + i * row + bar / 2
        body.append(text(224, yc + 4.5, label, size=13, anchor="end"))
        w = max(sx(acc) - x0, 2)
        body.append(
            f'<rect x="{x0}" y="{yc - bar / 2:.1f}" width="{w:.1f}" height="{bar}" '
            f'rx="4" fill="{color}"/>'
        )
        # Wilson interval whisker
        body.append(
            f'<g class="ci" stroke-width="2" fill="none">'
            f'<line x1="{sx(lo):.1f}" y1="{yc:.1f}" x2="{sx(hi):.1f}" y2="{yc:.1f}"/>'
            f'<line x1="{sx(lo):.1f}" y1="{yc - 6:.1f}" x2="{sx(lo):.1f}" y2="{yc + 6:.1f}"/>'
            f'<line x1="{sx(hi):.1f}" y1="{yc - 6:.1f}" x2="{sx(hi):.1f}" y2="{yc + 6:.1f}"/></g>'
        )
        body.append(
            text(W - 20, yc + 4.5, f"{c} / {n}", size=13, anchor="end", weight="600", extra="")
        )
        body.append(text(W - 72, yc + 4.5, f"{acc * 100:.0f} %", cls="t", size=12, anchor="end"))
        desc.append(f"{label}: {c} of {n} ({acc * 100:.1f} %, 95 % CI {lo:.3f}-{hi:.3f})")
    body.append(
        text(
            24,
            H - 16,
            "Single run. Search over raw session text (the observer chain is "
            "not exercised). Not comparable with published full-set scores.",
            cls="t",
            size=11,
        )
    )
    return svg(
        W, H, body, "LongMemEval_S end-to-end accuracy by retrieval profile", "; ".join(desc)
    )


def coding_recall() -> str:
    results = json.loads(
        (ROOT / "bench/results/coding-recall/coding_recall.json").read_text("utf-8")
    )["results"]
    alone = next(r for r in results if r["arm"] == "builtin")
    mem = next(r for r in results if r["arm"] == "memlayer")
    arms = [("Claude Code alone", alone), ("Claude Code + Memlayer", mem)]
    W, H = 760, 262
    x0, x1 = 236, 680
    top, row, bar = 112, 50, 28
    total = int(mem["questions"])

    def sx(v):
        return x0 + (x1 - x0) * v / total

    body = [
        text(24, 32, "Coding recall in a fresh session", size=17, weight="600"),
        text(
            24,
            54,
            "20 facts stated in 4 earlier sessions, each asked in a new claude -p session "
            "(no --resume), model Haiku.",
            cls="t",
            size=12,
        ),
    ]
    # legend
    lx = 24
    for label, color in (("Correct", BLUE), ("Don't know", ABSTAIN), ("Wrong", WRONG)):
        body.append(f'<rect x="{lx}" y="69" width="12" height="12" rx="3" fill="{color}"/>')
        body.append(text(lx + 18, 79.5, label, cls="t", size=12))
        lx += 18 + len(label) * 7 + 22
    desc = []
    for i, (label, r) in enumerate(arms):
        yc = top + i * row
        y = yc - bar / 2
        body.append(text(224, yc + 4.5, label, size=13, anchor="end"))
        x = x0
        for key, color, word, ink in (
            ("correct", BLUE, "correct", "#ffffff"),
            ("abstained", ABSTAIN, "don't know", "#1f2328"),
            ("wrong", WRONG, "wrong", "#ffffff"),
        ):
            k = int(r[key])
            if not k:
                continue
            w = sx(k) - x0
            gap = 2 if x > x0 else 0
            body.append(
                f'<rect x="{x + gap:.1f}" y="{y:.1f}" width="{w - gap:.1f}" height="{bar}" '
                f'rx="4" fill="{color}"/>'
            )
            body.append(
                f'<text x="{x + gap + 10:.1f}" y="{yc + 4.5:.1f}" font-size="12" '
                f'font-family="{FONT}" fill="{ink}" font-weight="600">'
                f"{escape(f'{k} {word}')}</text>"
            )
            x += w
        body.append(
            text(
                W - 20,
                yc + 4.5,
                f"{r['correct']} / {r['questions']}",
                size=13,
                anchor="end",
                weight="600",
            )
        )
        desc.append(
            f"{label}: {r['correct']} correct, {r['abstained']} don't know, "
            f"{r['wrong']} wrong of {r['questions']}"
        )
    body.append(
        text(
            24,
            H - 34,
            "0 wrong answers in both arms. 95 % Wilson interval for 16 / 20: "
            f"{mem['ci95']}. Single run, synthetic project.",
            cls="t",
            size=11,
        )
    )
    body.append(
        text(
            24,
            H - 16,
            "Nobody wrote anything down: a person who keeps decisions in "
            "CLAUDE.md gets them back without Memlayer.",
            cls="t",
            size=11,
        )
    )
    return svg(W, H, body, "Coding recall: Claude Code alone vs. with Memlayer", "; ".join(desc))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "longmemeval.svg").write_text(longmemeval(), encoding="utf-8")
    (OUT / "coding-recall.svg").write_text(coding_recall(), encoding="utf-8")
    print("wrote", OUT / "longmemeval.svg", OUT / "coding-recall.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
