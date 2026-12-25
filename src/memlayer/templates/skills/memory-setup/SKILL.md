---
name: memory-setup
description: Use this to turn the memory layer of this project (tools/memlayer — switch, data root, SQLite FTS5 search index, retrieval profile, status line, extra document sources) on for this person, to check its state, or to turn it off. Triggers, in any language - "memory-setup", "turn memory on", "set up memory", "is memory working", "which search profile", "add the domain document to memory".
---

# memory-setup — turn the memory layer on and check it

The code is in `tools/memlayer/`, the hooks in `.claude/settings.json`, the profile in `.claude/memlayer.json` (the install command wrote them). Memory is turned on **per person**; the default is off. Observer calls go through the person's own Claude subscription (`claude -p`, Sonnet). `python3 tools/memlayer/memory.py notice` says what is recorded where, whose account pays and how to stop.

## Steps

1. Check first: `python3 tools/memlayer/memory.py doctor` — what is ready, what is missing, and for each gap whether it can be fixed without asking (`automatic`), needs the person's yes (`ask`) or only the person can do it (`person`). It changes nothing. A row that says "not checked" is not "ready": do not report it as working.
2. Turn on (for this person: personal `.claude/settings.local.json` + the switch file `.memlayer/enabled`): `python3 tools/memlayer/memory.py on`. If the user turned it off on purpose (the marker `.memlayer/disabled` exists; doctor says "turned off on purpose"), do not turn it on unless they clearly ask.
3. Index: `python3 tools/memlayer/memory.py index`.
4. Retrieval profile: `python3 tools/memlayer/memory.py profile` shows the preferred profile, the active one and the fallback reason. Choose with `profile lite|standard|advanced` (`default` clears the choice). Keep a choice the person made: do not move someone from Lite, or from embedding turned off, to another profile unasked.
   - **Lite**: needs nothing local beyond Python and SQLite. Search by hand works; there is no automatic recall.
   - **Standard** (default): needs a local embedding runtime and the model `bge-m3` (≈1.2 GB). Check what is installed and reachable first (doctor rows "Embedding runtime" and "Embedding model"). If the model is missing, show the size and ask before anything is downloaded; with Ollama the command is `ollama pull bge-m3`. An index made with another embedding model keeps working with that model until the person re-embeds it (`memory.py reembed --model bge-m3`, preview first; `--apply` writes).
   - **Advanced**: Standard plus a local cross-encoder, `BAAI/bge-reranker-v2-m3`, run by `llama-server` (llama.cpp, installed by the person). `python3 tools/memlayer/memory.py reranker status` verifies the runtime and the model file; `reranker plan` shows the source, the size (≈636 MB) and the licence. Show that plan and ask; only after a yes run `reranker download --yes`. `reranker probe` then proves it scores.
   - If the person says no to a download, nothing is installed: show which profile runs instead (`profile`: active profile and fallback reason). The preference stays; the layer tries again by itself when the model is there.
   - The model cache is per person and shared by all projects (the model files only, never memory content).
5. Extra document source (a domain document): give a Markdown folder inside the project with `.claude/memlayer.json` → `"extra_sources": ["docs/domain"]` (relative to the project root; the profile is in git, so teammates read it too), and a folder outside the project only with the personal `MEMLAYER_EXTRA_SOURCES`; then run `index`. Symbolic links, hidden files, binary files and files whose name suggests secrets are left out (`status` counts the skipped ones); secrets in the text are masked. **The parts found by a search go to the model in the session**: the document's confidentiality level must allow that. Extra documents are found only by a search the person or you run, never by automatic recall.
6. Features (board, session names, progress notes, session log, observation, reflection, context recovery, shared memory, change notification, output compression): `python3 tools/memlayer/memory.py settings` lists them and turns one on or off; doctor shows for each whether it is on and, separately, whether it can run here.
7. Report the result briefly: what is on, the active retrieval profile and any fallback reason, what is still missing. A change takes effect **in sessions opened from now on**.

Turn off: `python3 tools/memlayer/memory.py off`. Update: install again from the memlayer source (`memlayer install .`, or `python3 install.py <project>` in a clone); a second install writes nothing that did not change. Remove from the project completely: `memlayer uninstall .` (or `python3 tools/memlayer/memory.py uninstall <project>`) — it takes back only what the install added and never touches the memory data (`.memlayer/`).

## Settings

`MEMLAYER_ENABLED` (1/0), `MEMLAYER_DATA_DIR`, `MEMLAYER_EXTRA_SOURCES`, `MEMLAYER_TEAM_FILE`, `MEMLAYER_DECISIONS_DIR`, `MEMLAYER_RETRIEVAL_PROFILE` (`lite` / `standard` / `advanced`), `MEMLAYER_RERANK_MODE` (`always` / `uncertain`), `MEMLAYER_EMBED` (`off`), `MEMLAYER_EMBED_MODEL` and `MEMLAYER_DOC_EMBED_MODEL` (default `bge-m3`; a model the person names is kept), `MEMLAYER_RERANKER_BIN`, `MEMLAYER_RERANKER_MODEL`, `MEMLAYER_MODEL_CACHE`, `MEMLAYER_FEATURE_<NAME>` (`on` / `off`), `MEMLAYER_CLAUDE_BIN`, `MEMLAYER_SESSION` (session name). Only these `MEMLAYER_*` names are read.
