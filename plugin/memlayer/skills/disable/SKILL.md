---
description: "Stop Memlayer's memory in this project without deleting anything."
disable-model-invocation: true
allowed-tools: Bash("${CLAUDE_PLUGIN_ROOT}/bin/memlayer" disable *)
---

# /memlayer:disable

Run:

```
"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" disable
```

Say clearly that nothing was deleted and where the records are (the output names the folder). Deleting the records is a separate step the person does themselves by removing that folder; never do it for them unasked.

Rules for every Memlayer command:
- Run the command exactly as written with the Bash tool, from the project's folder. The launcher needs no Python, Homebrew or sqlite3 on this machine.
- Show the command's output to the person as it is (their language for your own words; file paths, names and numbers unchanged). Do not invent a result the output does not contain, and do not call something ready that the output calls missing or a fallback.
- If the command exits with an error, show its message and suggest `/memlayer:doctor`. Do not try another way to do the same thing.
