---
name: memory-search
description: Use this to search the memory layer (observations and reflections of past sessions, team knowledge, the decision folder if there is one, and extra document sources) — "what did we decide before", "which branch or sha were we on", "did we try this already", a rule in a domain document, or a detail lost after compaction. Works with memory off too.
---

# memory-search — search the memory

The memory layer turns each session's conversation into observation lines in the background and writes a reflection from time to time; both are Markdown files under the data root (`.memlayer/`). Search also covers team knowledge, the decision folder when the profile names one, and extra document sources (`.claude/memlayer.json` → `extra_sources`, or `MEMLAYER_EXTRA_SOURCES`).

## Two ways a record reaches you

- **This search** (you run it): reads our own records and, unless you say `--own`, the extra documents too. It works in every retrieval profile and with memory turned off.
- **Automatic recall** (a hook does it before a prompt): only our own records, only when the meaning search is available (profiles Standard and Advanced), and only records that pass its relevance, source, recency and project checks. It never brings an extra document. When it is silent, that says nothing about what a search would find: search.

## Retrieval profiles

`python3 tools/memlayer/memory.py profile` shows three separate things: the **preferred** profile, the **active** profile and, when they differ, the **fallback reason**.

| Profile | What ranks the results |
| --- | --- |
| `lite` | words (FTS5) + parts (trigram), fused with RRF. No model. No automatic recall. |
| `standard` (default) | the same + meaning (embedding model `bge-m3`, local), fused with RRF. |
| `advanced` | Standard's first 15 candidates re-ordered by a real cross-encoder (`BAAI/bge-reranker-v2-m3`, local). |

A profile that cannot run falls back and says why: Advanced without a ready reranker runs as Standard; Standard without a reachable embedding model runs as Lite. The preference is not changed by a fallback, and it is tried again later by itself. An embedding score is never presented as a rerank.

## Usage

```bash
python3 tools/memlayer/memory.py search "why is the observer model Sonnet" -n 8
python3 tools/memlayer/memory.py search "74c7140a"          # sha, file name, code: the words/parts search finds it
python3 tools/memlayer/memory.py search "mileage field" --json
python3 tools/memlayer/memory.py search "mileage field" --json --meta    # {results, retrieval}: how this search was ranked
python3 tools/memlayer/memory.py search --docs "listing mileage rule"   # extra documents only (--own: our own records only)
python3 tools/memlayer/memory.py profile                    # preferred / active profile, fallback reason, model
python3 tools/memlayer/memory.py status                     # what is installed, what is indexed
```

Output: score, the lists the record came from (`words`, `parts`, `meaning`), kind (`observation` / `reflection` / `team` / `decision` / `document`), session, date and time, text and the **source file path**. With `--meta`, `retrieval.ranked_by` is `cross-encoder` or `rrf`, with the reason when a rerank was wanted and not done.

## Rules

1. A memory record is **not evidence**: verify the result in the source file, the code or `git log`.
2. When several records cover the same topic, take the newest; a record that says "X (instead of Y)" replaces Y. A higher score does not make a record the current one.
3. When nothing is found, say "not found in memory"; do not guess.
4. When you need a long record in full, read the source file with `Read` (records are cut at 4,000 characters).
5. Kind `document` comes from an extra source; it is in a separate index and is never recalled automatically, only this search finds it. The parts found go to the model in the session.
6. Say which profile answered when it matters: if `profile` shows a fallback, the result came from the lower profile. Do not describe a model as ready when `profile` or `doctor` says it is missing or not checked.
7. A result without the `meaning` list came from words and parts only (Lite, or a fallback): try other words, a file name or an id before saying "not found".
8. When `status` shows files not indexed yet or records without a vector, the index is incomplete: refresh it with `python3 tools/memlayer/memory.py index` and search again.
