---
description: "First-use check of Memlayer in this project: runtime, SQLite search, retrieval profile (Lite / Standard / Advanced) and which models are ready. Use when the person asks to set up or check Memlayer."
argument-hint: "[lite|standard|advanced]"
disable-model-invocation: true
allowed-tools: Bash("${CLAUDE_PLUGIN_ROOT}/bin/memlayer" setup *), Bash("${CLAUDE_PLUGIN_ROOT}/bin/memlayer" profile *), Bash("${CLAUDE_PLUGIN_ROOT}/bin/memlayer" reranker plan *), Bash("${CLAUDE_PLUGIN_ROOT}/bin/memlayer" reranker probe *)
---

# /memlayer:setup

Run:

```
"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" setup $ARGUMENTS
```

Then:
1. Show the result. It lists the three retrieval profiles and, for each, whether it works now or what it needs.
2. If the person has not chosen a profile, ask which one they want. Standard is the default. Lite needs nothing. Do not recommend installing Nomic; the embedding model is the one the output names (bge-m3 by default).
3. Never download or install anything yourself without an explicit yes. Before a download, show the source, size and licence the output gives:
   - Standard: the person runs `ollama pull bge-m3` themselves (only if Ollama is what they use; first check the output: it may already be installed).
   - Advanced: show `"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" reranker plan`, and only after a clear yes run (Claude Code asks for permission for this one command on purpose: it is the only one that fetches a file) `"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" reranker download --yes`, then `"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" reranker probe`. The runtime (`llama-server`) is the person's own install.
4. If they decline, say which profile is active instead (the output's "active now").
5. Explain the difference once: an explicit search (`/memlayer:search`) is what the person asks for and may include the document index; automatic recall is what the hooks add by themselves, only in Standard / Advanced and only for records that pass the confidence guards.

Rules for every Memlayer command:
- Run the command exactly as written with the Bash tool, from the project's folder. The launcher needs no Python, Homebrew or sqlite3 on this machine.
- Show the command's output to the person as it is (their language for your own words; file paths, names and numbers unchanged). Do not invent a result the output does not contain, and do not call something ready that the output calls missing or a fallback.
- If the command exits with an error, show its message and suggest `/memlayer:doctor`. Do not try another way to do the same thing.
