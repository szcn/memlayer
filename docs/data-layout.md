# Data layout

Where Memlayer keeps a project's records, and which four places are never mixed.

## Four places

| Place | Where | What | Survives |
|---|---|---|---|
| Code | classic install: `<project>/tools/memlayer/`; plugin: the plugin folder (`CLAUDE_PLUGIN_ROOT`) | the engine; nothing is written there | replaced on update |
| Project data | `<main checkout>/.memlayer/` | observations, reflections, session state, indexes, board, progress notes, logs | updates, uninstall, plugin removal; deleted only by the person |
| Project profile | `<project>/.claude/memlayer.json` | the project's own choices: features, retrieval profile, sources | same |
| User model cache | macOS `~/Library/Application Support/memlayer/models` (else `$XDG_CACHE_HOME/memlayer/models`); `MEMLAYER_MODEL_CACHE` overrides | public model files and their verification notes; beside it `run/` holds the reranker helper's port and pid | shared by the user's projects; no project content |

Project identity is the main checkout: a Git worktree uses its main checkout's data root, so a
project has one memory. A folder without Git is its own project. Two projects never share a
data root, an index or a board.

## The data root

`.memlayer/` of the main checkout, or the folder `MEMLAYER_DATA_DIR` names. It is created
readable only by its owner and carries a mark file `layout` (`2`) and its own `.gitignore`
(`*`), so nothing in it reaches Git even when the project's `.gitignore` is not touched.

## File names

Relative to the data root; `{s}` is the session's folder name. The table is
`common.DATA_FILES`, and a test keeps this page equal to it.

| Logical name | Path |
|---|---|
| `session` | `sessions/{s}` |
| `state` | `sessions/{s}/state.json` |
| `state_lock` | `sessions/{s}/state.lock` |
| `observer_lock` | `sessions/{s}/observer.lock` |
| `observer_log` | `sessions/{s}/observer.log` |
| `observations` | `observations/{s}/observations.md` |
| `reflections` | `reflections/{s}/reflections.md` |
| `reflection_archive` | `reflections/{s}/archive` |
| `handover` | `sessions/{s}/handover.md` |
| `knowledge` | `sessions/{s}/knowledge-suggestions.md` |
| `usage` | `sessions/{s}/usage.jsonl` |
| `outputs` | `sessions/{s}/outputs` |
| `switch` | `enabled` |
| `opt_out` | `disabled` |
| `error_log` | `logs/error.log` |
| `embed_down` | `runtime/embed-down` |
| `embed_slow` | `runtime/embed-slow` |
| `model_missing` | `runtime/model-missing` |
| `sensor` | `runtime/sensor` |
| `first_prompt` | `runtime/first-prompt` |
| `orchestrator` | `sessions/orchestrator` |
| `board` | `sessions/board.md` |
| `progress` | `progress` |
| `names` | `sessions/names` |
| `session_log` | `logs/sessions.jsonl` |
| `session_log_state` | `runtime/session-log` |

Indexes: `memory.db` (the sessions' own records, the team file, the decision folder) and
`documents.db` (the optional extra sources), in the data root. Tables: `files`, `records`,
`supersedes`, the FTS5 tables `words` (unicode61) and `parts` (trigram), `meta`. An index is
derived from the Markdown files and is rebuilt whenever it is missing or its version differs.

Markdown is the source of truth:

- `observations/<session>/observations.md` is append only. Each block starts with a comment
  line `<!-- observation <UTC stamp> <reason> bytes <a>-<b> conversation <id> -->`, followed by
  `Date:` lines, bullet lines with a full UTC stamp, and the `<current-task>` / `<next-step>`
  tags.
- `reflections/<session>/reflections.md` is rewritten by the reflector; the previous text goes
  to `archive/`. Headings: `Current state`, `Key decisions`, `Technical changes`, `Timeline`,
  `Durable knowledge candidates`.
- `sessions/board.md` holds messages with the header `## <UTC stamp> · Session <NAME> → <TO>`.

## Machine-readable names

Record kinds `observation`, `reflection`, `team`, `decision`, `document`, `task`; stores
`memory`, `documents`. Setting names: `MEMLAYER_*` only ([configuration.md](configuration.md)).

## Turning things off, and deleting

- A feature turned off (`memory.py settings <name> off`) stops being written; what it wrote stays.
- Memory turned off in a project (`memory.py off`, plugin: `/memlayer:disable`) leaves the data
  root as it is; `enabled` goes, `disabled` is written so nothing turns it on again by itself.
- Uninstalling the classic install, or removing the plugin, never deletes a data root. Deleting
  the records is the person's own step: remove the data root.
