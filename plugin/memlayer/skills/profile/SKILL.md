---
description: "Show or change Memlayer's retrieval profile: Lite (word search only, no model), Standard (plus meaning search with a local embedding model; the default) or Advanced (plus cross-encoder reranking)."
argument-hint: "[lite|standard|advanced|default]"
disable-model-invocation: true
allowed-tools: Bash("${CLAUDE_PLUGIN_ROOT}/bin/memlayer" profile *)
---

# /memlayer:profile

Run:

```
"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" profile $ARGUMENTS
```

- Show "Preferred profile", "Active profile" and "Fallback reason" separately. If the active profile is lower than the preferred one, the reason line says what is missing; the preference itself is kept.
- Changing the profile rewrites only the preference. It downloads nothing and deletes nothing. For what a profile needs, use `/memlayer:setup`.

Rules for every Memlayer command:
- Run the command exactly as written with the Bash tool, from the project's folder. The launcher needs no Python, Homebrew or sqlite3 on this machine.
- Show the command's output to the person as it is (their language for your own words; file paths, names and numbers unchanged). Do not invent a result the output does not contain, and do not call something ready that the output calls missing or a fallback.
- If the command exits with an error, show its message and suggest `/memlayer:doctor`. Do not try another way to do the same thing.
