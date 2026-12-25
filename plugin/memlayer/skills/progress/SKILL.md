---
description: "Show this session's progress note, add a line to it, or list every session's progress notes."
argument-hint: "[add \"<line>\" | list | show] [--session NAME]"
disable-model-invocation: true
allowed-tools: Bash("${CLAUDE_PLUGIN_ROOT}/bin/memlayer" progress *)
---

# /memlayer:progress

Run one of:

```
"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" progress
"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" progress add "<one line>"
"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" progress list
```

The request: $ARGUMENTS

Add a line only when the person asks for it (or asks you to keep the note). One line per addition; secrets are masked. `--session NAME` reads or writes another session's note.

Rules for every Memlayer command:
- Run the command exactly as written with the Bash tool, from the project's folder. The launcher needs no Python, Homebrew or sqlite3 on this machine.
- Show the command's output to the person as it is (their language for your own words; file paths, names and numbers unchanged). Do not invent a result the output does not contain, and do not call something ready that the output calls missing or a fallback.
- If the command exits with an error, show its message and suggest `/memlayer:doctor`. Do not try another way to do the same thing.
