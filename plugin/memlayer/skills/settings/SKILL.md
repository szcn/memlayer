---
description: "Show Memlayer's features for this project and turn a single one on or off (board, session names, progress notes, session log, observation, reflection, context recovery, shared memory, change notification, output compression)."
argument-hint: "[<feature> on|off|default]"
disable-model-invocation: true
allowed-tools: Bash("${CLAUDE_PLUGIN_ROOT}/bin/memlayer" settings *)
---

# /memlayer:settings

Run:

```
"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" settings $ARGUMENTS
```

- Without arguments it lists every feature, whether it is on, and where that comes from (default, profile file, environment).
- `<feature> off` turns one feature off; nothing already recorded is deleted. `default` removes the project's own choice.
- Secret masking and project isolation cannot be turned off; say so if asked.
- The choice is written to the project's `.claude/memlayer.json`. It applies to new hook runs at once.

Rules for every Memlayer command:
- Run the command exactly as written with the Bash tool, from the project's folder. The launcher needs no Python, Homebrew or sqlite3 on this machine.
- Show the command's output to the person as it is (their language for your own words; file paths, names and numbers unchanged). Do not invent a result the output does not contain, and do not call something ready that the output calls missing or a fallback.
- If the command exits with an error, show its message and suggest `/memlayer:doctor`. Do not try another way to do the same thing.
