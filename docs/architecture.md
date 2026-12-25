# Architecture

Memlayer gives Claude Code sessions a memory that survives context compaction and the end of a
session. It is local and file based: Markdown files are the source of truth, SQLite (FTS5) is a
derived search index, and a small set of Claude Code hooks does the recording and the recall.
The engine is Python 3.9+ standard library only.

## What it solves

- **Compaction loses detail.** When Claude Code compacts a long conversation, decisions, file
  paths, commit ids and measured numbers are summarised away. Memlayer writes them down before
  that happens and gives the essentials back right after.
- **A new session starts empty.** A session opened tomorrow, or a parallel session on the same
  project, does not know what an earlier one decided. Memlayer recalls the relevant records
  when a prompt needs them and lets a person search the rest.
- **Parallel sessions drift apart.** When one session changes a rule, another one keeps working
  on the earlier value. Memlayer pushes the change, once, to the sessions it concerns.
- **Long tool output fills the context.** Output over a threshold is shortened for the model
  and kept in full on disk.

## Parts

```
Claude Code session
   │  hooks (SessionStart, UserPromptSubmit, PostToolUse, Stop, PreCompact, PostCompact)
   ▼
hooks.py ──► context.py      start context, recall, board recall, change push, handover
        ├──► compression.py  long tool output → head, tail, error lines + path of the full text
        └──► observer.py     Stop / PreCompact: measure, then observe in a detached process
                              │  claude -p (no tools) → observation lines → reflection
                              ▼
                        .memlayer/  Markdown (observations, reflections, board, notes)
                              │
memory.py  ◄── index ─────────┘      memory.db / documents.db (SQLite FTS5 + vectors)
   │  search = words + parts (+ meaning) fused by rank (+ cross-encoder)
   ▼
retrieval.py (profile: lite | standard | advanced) · reranker.py (llama-server helper)
```

| Module | Role |
|---|---|
| `hooks.py` | the single entry point of every hook; does nothing when the layer is off or inside the observer process; never fails a session (errors go to `logs/error.log`) |
| `common.py` | paths and the data file table, the on/off switch, session names, secret masking, session state under a file lock |
| `profile.py` | the project profile `.claude/memlayer.json`, the feature switches and the `MEMLAYER_*` settings |
| `memory.py` | transcript slices, Markdown → records, the two indexes, search, the command line |
| `retrieval.py` | the retrieval profile: preferred, active, and the reason when they differ |
| `reranker.py` | the Advanced profile's cross-encoder, run locally by `llama-server` |
| `observer.py` | the background observer and reflector |
| `context.py` | what is given back to the session: start context, per-prompt recall, board recall, the "decision changed" push, compaction events |
| `compression.py` | shortening of long tool output |
| `features.py` | settings, the session board, progress notes, the session list, the first-use notice |
| `session_log.py` | one line per session open / title / close |
| `statusline.py` | the status line, and the context size sensor |
| `doctor.py` | read-only health check with a fix kind for every gap |
| `reembed.py` | changing an index's embedding model with a backup and a rollback |
| `installer.py`, `activation.py`, `cli.py` | the classic install: copy the code, merge the hooks, record what was written, take exactly that back |
| `plugin.py` | the Claude Code plugin's entry point (`bin/memlayer`) |

## Recording

1. **Stop hook** (under 100 ms): measures the conversation added since the last observation.
   At about 30K tokens an observation starts at once; below that an idle check is scheduled and
   the pending part is observed when no new turn ends within 60 seconds. A message that
   announces a rule change (`CHANGE [...]`) is observed immediately.
2. **Observation** runs detached: `claude -p` with no tools and no session file, in a folder
   outside the project, with `MEMLAYER_OBSERVER_PROCESS=1` so no hook fires inside it. One
   observer per session (file lock). The model receives the new slice of the transcript (tool
   output quoted, secrets masked) and the previous observations, and returns dated, prioritised
   bullet lines plus the current task and the next step. The output is validated, masked again
   and appended to the session's observation file. A failed call backs off exponentially.
3. **Reflection**: after 75–125K tokens of conversation since the last one, at a natural
   boundary (or at 125K regardless), the reflector rewrites the session's reflection file
   (current state, key decisions, technical changes, timeline) and appends durable knowledge
   candidates to a suggestions file for a person to review.
4. **PreCompact** forces an observation of whatever is pending and gives Claude Code a short
   compaction instruction. **PostCompact** counts compactions; on every second one it writes a
   handover note and, for a named session, a `NEW-SESSION` message on the board.

Every model call is logged to the session's usage file (duration, tokens, reported cost).

## Giving memory back

- **SessionStart**: a short "where are we" of at most 10,000 characters: current task and next
  step, the progress note, the reflection, the latest observations, new board messages, and the
  paths to read for details. After a compaction it first waits for the forced observation.
- **UserPromptSubmit — automatic recall**: the prompt is searched in `memory.db`, and at most
  five records are given back, only when they pass every guard: high rank in both the word and
  the part list, at least two distinct query words of which one is rare, a meaning score that
  stands out from the corpus (z-score), not superseded by a newer record, from this project,
  and not already given. Recall needs the meaning search (Standard or Advanced). Extra
  documents are never recalled automatically.
- **PostToolUse — board recall**: when the session reads a board message addressed to it, the
  same recall runs over that message and the current task, at most three records, once per
  message.
- **Change push**: a record the session was given or wrote itself, replaced later by another
  session's `CHANGE [...] topic: … | old: … | new: …` line, an "X (instead of Y)" record or a
  newer decision file, is pushed as one line, once.

## Search

Markdown is split into records (one per top-level list item or paragraph; one per section for
documents). Each index holds the records, an FTS5 table of words (unicode61, BM25, title
weighted), an FTS5 trigram table for partial words, and, when a meaning model is available, one
vector per record.

| Profile | Ranking | Needs |
|---|---|---|
| Lite | words + parts, fused with reciprocal rank fusion | nothing beyond Python and SQLite |
| Standard (default) | Lite + meaning (embedding model `bge-m3` through a local Ollama) | a local embedding runtime |
| Advanced | Standard's top candidates re-ordered by a cross-encoder (`BAAI/bge-reranker-v2-m3`) | `llama-server` and the model file |

A profile that cannot run falls back one step and says why; the person's preference is kept and
tried again when the runtime is healthy. An embedding score is never presented as a rerank.
`memory.db` holds the sessions' records, the team file and the decision folder; `documents.db`
holds optional extra Markdown folders and is searched only on request.

## Sessions working together

Sessions are named (`You are Session <NAME>` on the first line of the first prompt,
`MEMLAYER_SESSION`, or the `session` command); an unnamed one is `s-<id>`. Named sessions share
a board (`sessions/board.md`), progress notes and, with "shared memory" on, each other's
records in recall. A Git worktree uses the data root of its main checkout, so all sessions of a
project see one memory; two projects never share one.

## Two ways to run it

- **Classic install**: `memlayer install <project>` copies the engine to
  `<project>/tools/memlayer/`, merges the hooks into `.claude/settings.json`, and records every
  change in `.claude/memlayer-install.json`; `uninstall` takes back exactly that. Memory is
  turned on per person (`memory.py on`).
- **Claude Code plugin**: a package with its own Python runtime; nothing is written into the
  project except the data root and the profile. See [plugin.md](plugin.md).

Where both are present, the classic install's hooks do the work and the plugin's stay silent.

## Safety properties

- Hooks never break a session: any error is logged and the hook exits 0 with no output.
- Secrets are masked before anything is written or sent; masking cannot be turned off.
- The data root is readable only by its owner and ignores itself in Git.
- Nothing is downloaded without the person's explicit yes; no telemetry.
- No command deletes a data root.

Related pages: [data-layout.md](data-layout.md), [configuration.md](configuration.md),
[privacy.md](privacy.md), [plugin.md](plugin.md), [benchmark.md](benchmark.md).
