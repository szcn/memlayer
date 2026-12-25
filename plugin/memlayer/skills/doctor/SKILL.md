---
description: "Diagnose Memlayer in this project: runtime, SQLite full-text search, hooks, settings, permissions, data folder, index and models, each with what to do about it."
argument-hint: "[--json]"
allowed-tools: Bash("${CLAUDE_PLUGIN_ROOT}/bin/memlayer" doctor *)
---

# /memlayer:doctor

Run:

```
"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" doctor $ARGUMENTS
```

Show every failed or warning line with its suggested fix. Do not apply a fix that changes settings, installs or downloads something, or deletes anything without the person's yes.

Rules for every Memlayer command:
- Run the command exactly as written with the Bash tool, from the project's folder. The launcher needs no Python, Homebrew or sqlite3 on this machine.
- Show the command's output to the person as it is (their language for your own words; file paths, names and numbers unchanged). Do not invent a result the output does not contain, and do not call something ready that the output calls missing or a fallback.
- If the command exits with an error, show its message and suggest `/memlayer:doctor`. Do not try another way to do the same thing.
