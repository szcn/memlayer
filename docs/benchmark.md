# Benchmark

Two measurements of Memlayer, each with an arm that has no memory layer:

1. **LongMemEval_S, end to end**: 60 questions about earlier conversations, answered from what
   the search finds. Arms: no memory layer, Lite, Standard, Advanced.
2. **Coding recall**: 20 questions about decisions made in earlier Claude Code sessions, asked in
   new sessions with and without the Memlayer plugin.

The runners are in `bench/` (see `bench/README.md`), the raw results in `bench/results/`. Read
the limits of each section together with its numbers.

## 1. LongMemEval_S, end to end

### The dataset

**LongMemEval** (Wu et al., "LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive
Memory", ICLR 2025, arXiv 2410.10813).

| | |
|---|---|
| Variant | LongMemEval_S, cleaned release |
| Source | Hugging Face dataset `xiaowu0162/longmemeval-cleaned`, file `longmemeval_s_cleaned.json` |
| SHA-256 | `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` |
| Size | 277 MB |
| Licence | MIT |
| Content | 500 questions; each has its own haystack of about 40–50 chat sessions (about 115 k tokens) with the evidence sessions labelled |
| Question types | single-session-user, single-session-assistant, single-session-preference, temporal-reasoning, knowledge-update, multi-session; 30 abstention questions (id ends `_abs`) |

The file is not part of this repository or of any package. Download it yourself, for example
into `.build-cache/`.

### What is measured

For each question, `bench/longmemeval_qa.py` writes the haystack sessions as Markdown documents
(one file per session), indexes them in a data root of their own and searches them with the
question. The first ten sessions found are given to the answering model in date order, together
with the question and its date. A judge model then compares the answer with the reference answer,
using the benchmark's own judge prompt.

| Arm | What the answering model gets |
|---|---|
| No memory layer | the question alone |
| Lite | sessions found by word search; no model |
| Standard | word search and embeddings (`bge-m3`), merged by rank fusion |
| Advanced, rerank always | Standard, then a local cross-encoder reorders the first results |
| Advanced, rerank when uncertain | the same, only when the first results are close |

The sample is stratified by question type (seed 20261224), and every arm gets the same 60
questions; 4 of them are abstention questions. Sonnet answers and Sonnet judges, through
`claude -p`.

### Run it

```bash
python3 bench/longmemeval_qa.py --data .build-cache/longmemeval_s_cleaned.json \
    --judge-source <evaluate_qa.py> --sample 60 \
    --profiles none,lite --out bench/results/longmemeval/qa60
python3 bench/longmemeval_qa.py --data .build-cache/longmemeval_s_cleaned.json \
    --judge-source <evaluate_qa.py> --sample 60 \
    --profiles standard,advanced-always,advanced-uncertain \
    --out bench/results/longmemeval/qa60-models
```

* `<evaluate_qa.py>` is `src/evaluation/evaluate_qa.py` of the LongMemEval repository. Only the
  prompt texts are read from it; the file is never run.
* Standard and Advanced need `bge-m3` in a running Ollama; Advanced also needs the local
  reranker. An arm whose model did not take part is reported as "not measured", never as a
  result of that arm.
* The runner calls Claude on the signed-in account, two calls per question and arm (600 for the
  table below).

### Results

| Arm | Correct | Accuracy | 95 % interval (Wilson) | Strict count | Evidence among the ten sessions |
|---|---|---|---|---|---|
| No memory layer | 4 / 60 | 0.0667 | 0.026–0.159 | 4 | 0 / 56 |
| Lite | 52 / 60 | 0.8667 | 0.758–0.931 | 51 | 55 / 56 |
| Standard | 53 / 60 | 0.8833 | 0.778–0.942 | 53 | 56 / 56 |
| Advanced, rerank always | 56 / 60 | 0.9333 | 0.841–0.974 | 56 | 56 / 56 |
| Advanced, rerank when uncertain | 54 / 60 | 0.9 | 0.799–0.953 | 54 | 56 / 56 |

"Correct" follows the benchmark's rule: the judge's reply contains "yes". "Strict count" takes
only a reply that is the word "yes" alone; one reply in the Lite arm begins "yes is wrong here;
the answer is no", which the benchmark's rule counts as correct. "Evidence" is over the 56
answerable questions: at least one evidence session was given to the answering model.

By question type (correct / asked):

| Arm | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| No memory layer | 1 / 9 | 2 / 16 | 0 / 7 | 0 / 4 | 1 / 8 | 0 / 16 |
| Lite | 7 / 9 | 13 / 16 | 7 / 7 | 2 / 4 | 8 / 8 | 15 / 16 |
| Standard | 8 / 9 | 12 / 16 | 7 / 7 | 3 / 4 | 8 / 8 | 15 / 16 |
| Advanced, rerank always | 9 / 9 | 14 / 16 | 7 / 7 | 3 / 4 | 8 / 8 | 15 / 16 |
| Advanced, rerank when uncertain | 8 / 9 | 13 / 16 | 7 / 7 | 3 / 4 | 8 / 8 | 15 / 16 |

Sources: `bench/results/longmemeval/qa60/` (no memory layer, Lite) and
`bench/results/longmemeval/qa60-models/` (Standard, Advanced): `qa_results.csv` for the scores,
`answers.jsonl` for every answer, the judge's reply and the sessions given, `qa_run.json` for the
set-up. The evidence column, and the strict count of the first two arms, are counted from
`answers.jsonl`.

Reading it:

* **Without a memory layer** the four correct answers are the four abstention questions, where "I
  do not know" is the right answer. None of the 56 answerable questions is answered. This arm is
  a session that sees nothing of the past; it is not a resumed conversation.
* **Every memory arm is far above that, and the memory arms are not told apart.** Their intervals
  overlap. On the same questions, Standard gains 2 and loses 1 against Lite; Advanced (always)
  gains 4 and loses 1 against Standard. This does not establish that one profile is better.
* **A missed search is rarely the reason for a wrong answer.** The evidence was in front of the
  model in 7 wrong answers of Lite, 7 of Standard, 4 of Advanced (always) and 6 of Advanced (when
  uncertain).

### Limits

* 60 of the 500 questions: the intervals are wide.
* Claude both answers and judges; the paper judges with GPT-4o. The figures are not comparable
  with results obtained under other conditions.
* Raw session text is indexed. In daily use Memlayer searches the observer's summaries of a
  session; that step is not exercised here.
* LongMemEval is personal chat in English. Memlayer is built for coding sessions.
* "At least one evidence session" does not mean all of them: some questions need several.
* How many searches of the "when uncertain" arm the cross-encoder scored is not recorded.

## 2. Coding recall

### What is measured

Whether a new Claude Code session knows what earlier sessions of the same project decided. Real
sessions (`claude -p`, Claude Code 2.1.358, model Haiku) in a synthetic project, "shop-api".

* Four earlier sessions. In each, one message states five or six decisions with their reasons: a
  number, a name, an error code. The project files do not contain them.
* Twenty questions, each in a **new** session. Two of them ask for a value that a later session
  replaced; only the new value counts.
* Scoring by the patterns in `bench/coding_recall/facts.json`: a match is correct; an answer that
  says it does not know is abstained; anything else is wrong. No partial credit and no judge.

| Arm | Set-up |
|---|---|
| `builtin` | Claude Code alone; the earlier messages say not to create or edit any file |
| `builtin-free` | Claude Code alone; the earlier messages do not forbid writing, so it may keep a note of its own |
| `memlayer` | the same messages as `builtin`, with the Memlayer plugin loaded |

### Run it

```bash
python3 scripts/build_plugin.py
python3 bench/coding_recall/run.py --plugin-dir dist/szcn/plugins/memlayer \
    --arms builtin,builtin-free,memlayer --out bench/results/coding-recall
```

This calls the model on the signed-in account: 24 short sessions per arm, and the plugin's
observer after each earlier session of the `memlayer` arm.

### Results

| Arm | Correct | Abstained | Wrong | 95 % interval (Wilson) |
|---|---|---|---|---|
| Claude Code alone (`builtin`) | 0 / 20 | 20 | 0 | 0.00–0.16 |
| Claude Code alone, free to write (`builtin-free`) | 0 / 20 | 20 | 0 | 0.00–0.16 |
| Claude Code with Memlayer (`memlayer`) | 16 / 20 | 4 | 0 | 0.58–0.92 |

Source: `bench/results/coding-recall/coding_recall.json` (every answer and its grade).

Reading it:

* **Without Memlayer** every answer is "unknown". That is the right behaviour for a session that
  was not told; it never guessed. In the `builtin-free` arm no new file appeared in the project.
* **With Memlayer** the observer wrote 37 observation lines from the four sessions, and the new
  sessions gave 16 of the 20 values. Both replaced values (session timeout, token expiry) were
  answered with the new value.
* **The four misses** are all "unknown": the column for money amounts, the upload limit, the
  refresh interval of the search index and the approval rule for migrations.

### Limits

* 20 questions, one model, one run per arm. The arms were run separately, with the same model and
  the same Claude Code version. "16 of 20" is compatible with anything from about 6 in 10 to 9 in
  10, and which facts are found depends on what the observer writes and what the session searches
  for.
* `builtin` is not Claude Code at its best: a person who writes decisions into `CLAUDE.md`, or
  asks Claude to remember them, gets them back without Memlayer. That arm was not run. The trial
  measures what is carried over **when nobody writes anything down**.
* Print mode, one message per earlier session. Interactive sessions were not tested.
* The questions ask for exact values that cannot be guessed. Recall of reasoning, of code or of
  how a bug was fixed is not measured.

## 3. What Claude Code keeps without Memlayer

From the official documentation (code.claude.com/docs). "Not documented" means that the pages
read do not say.

| Question | Built-in behaviour |
|---|---|
| Instructions kept across sessions | `CLAUDE.md` files, written by the person, are read at the start of every session |
| Notes Claude keeps by itself | Auto memory: Claude writes notes to a folder per repository; the first 200 lines or 25 KB of its `MEMORY.md` load at session start, other files are read on demand |
| Search or recall over earlier conversations | Not documented |
| Reopening an earlier conversation | `--continue` and `--resume` restore that one conversation |
| Compaction | The conversation is summarised; the project's `CLAUDE.md` and auto memory are reloaded from disk; instructions given only in conversation can be lost |

So a new session starts with `CLAUDE.md` and the first part of the auto-memory index. What an
earlier session discussed is available only if it was written into one of them, or if the person
reopens that conversation. How often auto memory alone is enough in daily use is not measured
here.

## 4. Retrieval runners without committed results

* `bench/run.py` measures the retrieval profiles on a small labelled Turkish and English data set
  that is part of this repository: Recall@5, Precision@3, nDCG@5, false automatic recall, search
  time.
* `bench/longmemeval.py` scores the search alone on LongMemEval, without a model call: Recall@k,
  nDCG@10, MRR, search time.

```bash
python3 bench/run.py --source . --out bench/results/<name> --repeats 5
python3 bench/longmemeval.py --data .build-cache/longmemeval_s_cleaned.json \
    --profiles lite,standard,advanced-always,advanced-uncertain --out bench/results/<name>
```
