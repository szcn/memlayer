# Privacy, local data and model calls

What Memlayer records, where it stays, and what leaves the machine. The same facts are shown
to the person once at first use (`memory.py notice`, plugin: `/memlayer:enable` shows it too).

## What is recorded, and where

Everything is written under the project's data root, `<project>/.memlayer/`, readable only by
its owner and kept out of Git by its own `.gitignore`:

| Record | Written by | Contains |
|---|---|---|
| Observations, reflections | the observer / reflector | summaries of the session's conversation, in the conversation's language |
| Session state, handover, usage | hooks, observer | cursors, counters, the last hand-over note, token counts of the observer's own calls |
| Search index (`memory.db`, `documents.db`) | search / index | the records above, the project's decision and team files, optional extra document sources the project names |
| Session board, progress notes, session names | the person and the sessions | what they post |
| Session log | hooks | one line per session open / title / close: time, session id, name, account (the Claude settings folder in use), surface, folder, branch, title; no conversation text. In a project install it is wired only when the project's profile turns `session_log` on, and then it is written for everyone working in that project, whether or not they turned memory on (it is a record of the project's sessions, not of a person's memory). With the plugin it follows the plugin's on / off |
| Shortened tool outputs | compression | the full output of a tool call that was shortened in context |

Nothing is recorded outside the project except the per-user model cache (public model files and
a verification note; no project content) and, for the classic install, the lines it adds to the
project's `.claude/settings.json` and `.gitignore` (listed in its install record and taken back
by `uninstall`). The plugin writes no settings file.

## Secrets

Before anything is written, known secret shapes are masked (`[redacted]`, `[redacted-key]`,
`[redacted-url]`): API keys of common providers, bearer and basic credentials, passwords in
URLs and in `key=value` / flag form, cookie values. Masking cannot be turned off. It is a
pattern match: a secret in a shape it does not know can pass, so the data root is to be treated
as holding conversation excerpts.

## Project isolation

A project's records, index and board are its own; another project's are never read, searched
or recalled. A Git worktree belongs to its main checkout. With "shared memory" off, other
sessions' observations and reflections in the same project are not recalled either. Isolation
cannot be turned off.

## What leaves the machine

| Call | When | To | Account / cost |
|---|---|---|---|
| Observation, reflection | when those features are on (default) and a session has enough new conversation | a Claude model, through the `claude` CLI on this machine (`claude -p`, model `claude-sonnet-5-5` unless `MEMLAYER_OBSERVER_MODEL` names another) | the Claude Code login of the user running the session; the calls count against that account's usage. Conversation excerpts (masked) are sent, as in the session itself |
| Embedding | Standard / Advanced profile | a local runtime on `127.0.0.1` (Ollama) | none; local |
| Reranking | Advanced profile | a local `llama-server` helper on `127.0.0.1`, started by Memlayer, stopped after 10 idle minutes | none; local |
| Reranker model download | only on the person's explicit yes | huggingface.co, one public file | none; nothing but the request is sent |

"Local storage" therefore does not mean "offline": observation and reflection are Claude calls.
With no access (not signed in, no quota) they are skipped and reported (`doctor`, the observer
log); search, recall, the board, notes and compression keep working. Turning observation and
reflection off (`settings observation off`, `settings reflection off`) leaves a layer that
makes no model call at all. The Lite profile uses no local model either.

Memlayer has no telemetry, no account of its own and no central service.

## Stopping and deleting

- One feature: `memory.py settings <feature> off` — stops being written; what exists stays.
- Everything in a project: `memory.py off` (plugin: `/memlayer:disable`) — nothing is deleted.
- Deleting the records: remove the project's data root yourself. No command of Memlayer's
  deletes a data root, on uninstall or otherwise.
