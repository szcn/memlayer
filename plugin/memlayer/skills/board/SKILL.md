---
description: "Show the project's session board: named sessions, their current task and the latest messages between sessions; or post a message to the board."
argument-hint: "[post \"<message>\" [--to NAME]]"
disable-model-invocation: true
allowed-tools: Bash("${CLAUDE_PLUGIN_ROOT}/bin/memlayer" board *)
---

# /memlayer:board

To view the board run:

```
"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" board
```

To post (only when the person asks to), pass the message as ONE quoted argument:

```
"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" board post "<message>" [--to NAME]
```

The request: $ARGUMENTS

Secrets in a message are masked before it is written. If the board feature is off the command says so; do not turn it on unasked.

Rules for every Memlayer command:
- Run the command exactly as written with the Bash tool, from the project's folder. The launcher needs no Python, Homebrew or sqlite3 on this machine.
- Show the command's output to the person as it is (their language for your own words; file paths, names and numbers unchanged). Do not invent a result the output does not contain, and do not call something ready that the output calls missing or a fallback.
- If the command exits with an error, show its message and suggest `/memlayer:doctor`. Do not try another way to do the same thing.
