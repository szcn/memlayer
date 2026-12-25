---
description: "Search this project's memory explicitly (session observations, reflections, decisions, team knowledge and the optional document index) and show each hit with its source file. Use when the person asks what was decided, done or noted before."
argument-hint: "<query> [-n N] [--docs | --own]"
allowed-tools: Bash("${CLAUDE_PLUGIN_ROOT}/bin/memlayer" search *)
---

# /memlayer:search

Run, with the whole question as ONE quoted argument (escape quotes inside it):

```
"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" search "<query>" [-n N] [--docs | --own]
```

The request: $ARGUMENTS

- `--docs` searches only the extra document sources the project configured; `--own` only Memlayer's own records. Without either, both are searched and fused by rank.
- Every result ends with `source: <file>`; keep the sources in your answer. The last line says which retrieval profile ranked the list and, when it is not the preferred one, why (fallback). Repeat that line if it reports a fallback.
- This is an explicit search. It is not the automatic recall the hooks do; an empty automatic recall does not mean the memory is empty.
- If nothing matches, say so; do not answer from guesswork. If the output says the index is missing, suggest `/memlayer:reindex`.

Rules for every Memlayer command:
- Run the command exactly as written with the Bash tool, from the project's folder. The launcher needs no Python, Homebrew or sqlite3 on this machine.
- Show the command's output to the person as it is (their language for your own words; file paths, names and numbers unchanged). Do not invent a result the output does not contain, and do not call something ready that the output calls missing or a fallback.
- If the command exits with an error, show its message and suggest `/memlayer:doctor`. Do not try another way to do the same thing.
