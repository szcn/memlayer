---
description: "List this project's Memlayer sessions (name, last activity, observation counts), or give the current session a name."
argument-hint: "[name <NAME>]"
disable-model-invocation: true
allowed-tools: Bash("${CLAUDE_PLUGIN_ROOT}/bin/memlayer" sessions *), Bash("${CLAUDE_PLUGIN_ROOT}/bin/memlayer" session *)
---

# /memlayer:sessions

To list the sessions run:

```
"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" sessions
```

If the request is `name <NAME>` (or asks to name / rename this session), run instead:

```
"${CLAUDE_PLUGIN_ROOT}/bin/memlayer" session <NAME>
```

The request: $ARGUMENTS

A session name is short (letters, digits, `-`); the command refuses a name another session holds and says so. Sessions without a name are listed as `s-<id>`.

Rules for every Memlayer command:
- Run the command exactly as written with the Bash tool, from the project's folder. The launcher needs no Python, Homebrew or sqlite3 on this machine.
- Show the command's output to the person as it is (their language for your own words; file paths, names and numbers unchanged). Do not invent a result the output does not contain, and do not call something ready that the output calls missing or a fallback.
- If the command exits with an error, show its message and suggest `/memlayer:doctor`. Do not try another way to do the same thing.
