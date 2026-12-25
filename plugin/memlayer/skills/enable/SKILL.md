---
description: "Turn Memlayer's memory on in this project."
disable-model-invocation: true
allowed-tools: Bash("${CLAUDE_PLUGIN_ROOT}/bin/memlayer" enable *), Bash("${CLAUDE_PLUGIN_ROOT}/bin/memlayer" notice *)
---

# /memlayer:enable

Run:

```
"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" enable
```

Then run `"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" notice` and show its text once: it says what is recorded where, which account pays for the model calls, and how to stop or delete. New sessions pick the change up; this one does at its next hook.

Rules for every Memlayer command:
- Run the command exactly as written with the Bash tool, from the project's folder. The launcher needs no Python, Homebrew or sqlite3 on this machine.
- Show the command's output to the person as it is (their language for your own words; file paths, names and numbers unchanged). Do not invent a result the output does not contain, and do not call something ready that the output calls missing or a fallback.
- If the command exits with an error, show its message and suggest `/memlayer:doctor`. Do not try another way to do the same thing.
