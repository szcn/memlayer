# Memlayer benchmarks

The runners, their data and the committed results. What the results mean, and the limits to read
with them: [`docs/benchmark.md`](../docs/benchmark.md). Standard library only, Python 3.9+.

| Runner | What it measures | Calls Claude |
|---|---|---|
| `run.py` | The retrieval profiles on the labelled data set in `dataset/`, through the real commands (install, index, search, the `UserPromptSubmit` hook) in a temporary project | no |
| `longmemeval.py` | Search alone on LongMemEval | no |
| `longmemeval_qa.py` | LongMemEval end to end: search, answer, judge | yes |
| `coding_recall/run.py` | Whether a new Claude Code session knows what earlier sessions decided, with and without the plugin | yes |

```bash
python3 bench/run.py --source . --out bench/results/<name>           # every profile in the adapter
python3 bench/run.py --source . --profiles lite --out bench/results/<name>
uv run --group dev pytest -q bench/tests                             # no model call
```

Each runner documents its options with `--help`. The LongMemEval file is not part of this
repository; `docs/benchmark.md` gives its source, size and licence.

## Layout

| Path | What |
|---|---|
| `dataset/records.jsonl` | 40 records (20 Turkish, 20 English): decisions, superseded decisions, team rules, error codes, look-alike topics |
| `dataset/queries.jsonl` | 42 queries (21 Turkish, 21 English), 3 per category and language; 36 labelled, 6 irrelevant messages |
| `metrics.py` | Recall@k, Precision@k, nDCG@k, newer-first check, false automatic recall rate, nearest-rank percentiles |
| `adapters/classic.json` | Command templates and environment per profile for `run.py` |
| `coding_recall/facts.json` | The facts, questions and answer patterns of the coding recall trial |
| `results/longmemeval/` | End-to-end results on 60 questions: `qa60/` (no memory layer, Lite), `qa60-models/` (Standard, Advanced) |
| `results/coding-recall/` | Results of the coding recall trial |

## The labelled data set

Everything is invented for a fictional shop application: no real project, person, path or record.
Query categories: `technical_decision`, `superseded_decision`, `team_rule`, `similar_concept`
(paraphrases with few shared words), `error_code`, `short_phrase` (a short word or a single stem)
and `irrelevant` (small talk that must not trigger automatic recall).

Labels per query: `relevant` (the right records), `also_acceptable` (neither right nor wrong, for
example the superseded version of the right decision; ignored by Precision@3) and
`must_rank_above` (newer, older) pairs for the newer-first check.

Each record is written as one dated Markdown file into the decisions folder, so a result's source
path identifies the record. Team rules run through the same path as decisions.

## Rules `run.py` enforces

* A profile is **measured** only when it really ran. Model not installed, records left without
  vectors, or no result from the semantic list: the row says `not measured` with the reason. A
  fallback is never reported under the profile that fell back.
* Automatic recall is `N/A` where the profile has none.
* `context_tokens` is `not measured` (no tokenizer); `context_chars_mean` is the character count
  of the text the hook injected, over the labelled queries where it injected something.
* Cold = first run of a query, warm = the further runs. Every run is a new process, as in a hook;
  the model runtime's own load time is **not** isolated (the runtime may already hold the model).
* `peak_child_rss_mb` covers the search and hook processes, not the model runtime.

## Limits

The labelled set is small: one query is 2.8 points of a rate over 36 queries. Team files,
observation and reflection records and the document index are not exercised by `run.py`; model
load time, runtime memory and token counts are not measured.
