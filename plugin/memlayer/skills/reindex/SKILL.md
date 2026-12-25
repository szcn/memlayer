---
description: "Refresh Memlayer's search index safely: first shows what re-embedding with the configured model would change (preview only), then updates the index in place. No record is deleted."
argument-hint: "[--seconds N]"
disable-model-invocation: true
allowed-tools: Bash("${CLAUDE_PLUGIN_ROOT}/bin/memlayer" reindex *)
---

# /memlayer:reindex

Run:

```
"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" reindex $ARGUMENTS
```

- The first part is a re-embedding preview; it changes nothing. If it reports that the index holds another embedding model's vectors, explain it and ask before running any `"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" reembed …` command; never run one unasked.
- The second part updates the index. Vectors are made within the time budget (`--seconds`, default 120); the rest follows on later runs. In the Lite profile no vectors are made.

Rules for every Memlayer command:
- Run the command exactly as written with the Bash tool, from the project's folder. The launcher needs no Python, Homebrew or sqlite3 on this machine.
- Show the command's output to the person as it is (their language for your own words; file paths, names and numbers unchanged). Do not invent a result the output does not contain, and do not call something ready that the output calls missing or a fallback.
- If the command exits with an error, show its message and suggest `/memlayer:doctor`. Do not try another way to do the same thing.
