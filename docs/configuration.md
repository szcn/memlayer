# Configuration

Strongest first: the main switch → a `MEMLAYER_*` environment setting (a person's own choice
for their sessions) → the project profile `.claude/memlayer.json` → the default.

## Main switch

Memory is on when `MEMLAYER_ENABLED=1` is in the session's environment or the switch file
`.memlayer/enabled` exists; `MEMLAYER_ENABLED=0` and the opt-out mark `.memlayer/disabled`
both mean off.

```bash
python3 tools/memlayer/memory.py on      # this person, this project
python3 tools/memlayer/memory.py off     # nothing is deleted
python3 tools/memlayer/memory.py status
python3 tools/memlayer/memory.py doctor  # what is ready, what is missing, how to fix it
```

With the plugin the same are `/memlayer:enable`, `/memlayer:disable`, `/memlayer:status`,
`/memlayer:doctor`.

## Project profile: `.claude/memlayer.json`

A key that is missing has its default; only a literal `false` turns a feature off.

| Key | Default | Meaning |
|---|---|---|
| `version` | `2` | profile format |
| `board` | `true` | the sessions' board |
| `session_names` | `true` | session name → its records |
| `progress_notes` | `true` | progress and handover notes |
| `session_log` | `true` | one line when a session opens, one when it closes |
| `observation` | `true` | observations of the conversation (a model call) |
| `reflection` | `true` | periodic rewrite of the observations (a model call) |
| `context_recovery` | `true` | give the context back at start and after compaction |
| `shared_memory` | `true` | recall of the same project's other sessions' records |
| `change_notification` | `true` | push a changed decision to the sessions it concerns |
| `output_compression` | `true` | long tool outputs shortened, the full text kept on disk |
| `retrieval_profile` | `"standard"` | `lite`, `standard` or `advanced` |
| `decisions_dir` | `""` | a folder of decision files to index (relative to the project) |
| `team_file` | `"docs/memlayer/knowledge.md"` | the team's knowledge file to index |
| `extra_sources` | `[]` | extra Markdown folders inside the project, indexed as documents |
| `skills` | `["memory-search", "memory-setup"]` | skills the classic install writes to `.claude/skills` |
| `install_tests` | `false` | the classic install also copies the test suite |

`memory.py settings` lists the features and turns one on or off; `memory.py profile` shows and
changes the retrieval profile. A feature can also be set for one person's sessions with
`MEMLAYER_FEATURE_<NAME>=on|off`. Secret masking and project isolation are not features:
nothing turns them off.

## Environment settings

| Setting | Meaning |
|---|---|
| `MEMLAYER_ENABLED` | `1` on, `0` off |
| `MEMLAYER_SESSION` | the session's name |
| `MEMLAYER_ORCHESTRATOR` | addressee of a session's `NEW-SESSION` board message |
| `MEMLAYER_DATA_DIR` | the data root (default `.memlayer/` of the main checkout) |
| `MEMLAYER_CONFIG` | the profile file to read |
| `MEMLAYER_BOARD_FILE`, `MEMLAYER_PROGRESS_DIR`, `MEMLAYER_NAMES_DIR` | other homes for the board, the progress notes and the name mappings |
| `MEMLAYER_DECISIONS_DIR`, `MEMLAYER_TEAM_FILE` | the decision folder and the team file |
| `MEMLAYER_EXTRA_SOURCES` | extra Markdown folders, comma separated (may be outside the project) |
| `MEMLAYER_RETRIEVAL_PROFILE` | `lite`, `standard` or `advanced` |
| `MEMLAYER_RERANK_MODE` | `always` or `uncertain`: when the Advanced profile asks the cross-encoder |
| `MEMLAYER_EMBED` | `off` turns the meaning search off |
| `MEMLAYER_EMBED_MODEL`, `MEMLAYER_DOC_EMBED_MODEL` | embedding model of `memory.db` and `documents.db` (default `bge-m3`) |
| `MEMLAYER_RECALL_MIN_Z` | how far above the others a record's meaning score must be to be recalled |
| `MEMLAYER_OBSERVER_MODEL` | the Claude model of the observer and the reflector |
| `MEMLAYER_CLAUDE_BIN` | the `claude` executable the observer runs |
| `MEMLAYER_RERANKER_BIN`, `MEMLAYER_RERANKER_MODEL` | the `llama-server` and the model file of the cross-encoder |
| `MEMLAYER_MODEL_CACHE` | the per-user model cache |
| `MEMLAYER_ONE_PER_FILE` | measurement option: the sessions' own records collapsed per file in a result list |

Only `MEMLAYER_*` names are read. `MEMLAYER_OBSERVER_PROCESS` is set by the layer itself inside
the observer's process.

## Models

- **Observer / reflector**: a Claude model through the local `claude` CLI, on the account of
  the person running the session.
- **Embedding** (Standard, Advanced): `bge-m3` through a local Ollama (`ollama pull bge-m3`).
  An index keeps the model its vectors were made with until it is re-embedded:
  `memory.py reembed --model <name>` previews, `--apply` writes (a backup is taken first),
  `--rollback` restores.
- **Cross-encoder** (Advanced): `memory.py reranker plan` shows source, size and licence;
  `reranker download --yes` fetches the file; `reranker probe` proves it scores.

## Removing

- Classic install: `memlayer uninstall <project>` takes back the files, hooks and `.gitignore`
  lines the install wrote, and the person's switch. The data root stays.
- Plugin: `claude plugin uninstall memlayer@szcn`. The data root stays.
- The records themselves: delete the project's `.memlayer/` folder.
