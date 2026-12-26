<div align="center">

<img src="docs/assets/logo-animated.svg" width="96" height="96" alt="Memlayer logo">

# Memlayer

### Your Claude Code sessions forget. Memlayer doesn't.

**Local, file-based memory for [Claude Code](https://claude.com/claude-code).**<br>
Every session is summarized in the background, indexed in SQLite inside your project,
and handed back, with its source, when it matters.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![tests](https://github.com/szcn/memlayer/actions/workflows/tests.yml/badge.svg)](https://github.com/szcn/memlayer/actions/workflows/tests.yml)
[![Claude Code plugin](https://img.shields.io/badge/Claude%20Code-plugin-D97757.svg)](docs/plugin.md)
[![No server · no telemetry](https://img.shields.io/badge/no%20server-no%20telemetry-34f5a4.svg)](#privacy)
[![Release](https://img.shields.io/github/v/release/szcn/memlayer?sort=semver)](https://github.com/szcn/memlayer/releases)
[![Downloads](https://img.shields.io/github/downloads/szcn/memlayer/total.svg)](https://github.com/szcn/memlayer/releases)

[Quick start](#quick-start) · [How it works](#how-it-works) · [Shared memory](#sessions-working-together) ·
[Benchmarks](#benchmarks) · [Privacy](#privacy) · [Docs](#documentation)

<br>

<img src="docs/assets/hero-cache.svg" alt="Monday, session one: the user says the cache TTL is now 10 minutes, 1 minute for price data, and Claude updates cache.ts. In the background Memlayer writes it as a decision in observations.md and indexes it in SQLite. Tuesday, a new session asks for the cache TTL; the record comes back with its source before Claude answers 10 minutes, 1 minute for prices." width="900">
<br><br>
<img src="docs/assets/hero-change.svg" alt="One long working day. 10:00, session A: the user sets the cache TTL to 10 minutes and Claude starts writing cache.ts. 14:00, session B: a teammate changes it to 5 minutes; Memlayer records CHANGE cache TTL, old 10 min, new 5 min. 14:01, session A is still coding: before its next step the change is pushed to it once, and Claude uses 5 minutes instead of 10." width="900">

<details open>
<summary>Another example: a business rule</summary>
<br>
<img src="docs/assets/hero.svg" alt="Monday, session one: the user says the refund window is now 14 days, 7 for electronics. In the background Memlayer writes it as a decision in observations.md and indexes it in SQLite. Tuesday, a new session asks for the refund window; the record comes back with its source before Claude answers 14 days, 7 for electronics." width="900">
</details>

</div>

---

## Why Memlayer

<p align="center"><img src="docs/assets/why.svg" alt="Four reasons: a new session starts with almost nothing, since only CLAUDE.md and the start of the memory index load; recall you can check, since every record carries its source and a replaced decision is marked; it survives compaction, since memory comes back at session start, after compaction and on a related prompt; and there is nothing to run: Python standard library and SQLite FTS5, no server, no account, no telemetry." width="900"></p>

<details>
<summary>The same four points as text</summary>

<table>
<tr>
<td width="50%" valign="top">

**🧠 A new session starts with almost nothing.**<br>
Claude Code reloads your `CLAUDE.md` and the start of its auto-memory index, but has no
documented search over earlier conversations. Memlayer summarizes every session in the
background, so nothing depends on someone deciding to write it down.

</td>
<td width="50%" valign="top">

**🔎 Recall you can check.**<br>
Every record that comes back carries its source path and a "verify it" note. A decision that a
later session replaced is marked, so the old value is not handed back as current.

</td>
</tr>
<tr>
<td valign="top">

**♻️ Survives compaction.**<br>
Relevant memory is handed back at session start, right after compaction, and on a related
prompt. Every second compaction leaves a handover note.

</td>
<td valign="top">

**📦 Nothing to run.**<br>
Python standard library and SQLite FTS5. No server, no account of its own, no telemetry.
Records stay in `<project>/.memlayer/`, git-ignored.

</td>
</tr>
</table>

</details>

### Before and after

| | Claude Code alone | With Memlayer |
|---|---|---|
| Yesterday's decision in today's session | only if someone wrote it into `CLAUDE.md` | observed automatically, recalled with its source |
| After compaction | the summary decides what survives | current task, next step and reflection handed back |
| Two sessions, one rule changed | the other session keeps the old value | the change is pushed once to the session it concerns |
| Very long tool output | fills the context | shortened in context, full text kept on disk |
| Where the memory lives | – | Markdown + SQLite in your project, readable only by you |

## Features

<p align="center"><img src="docs/assets/features.svg" alt="Six features: observations and reflections, hybrid search, automatic recall, sessions that see each other, output compression, safe by default; plus ten switches that each turn a feature off." width="900"></p>

<details>
<summary>The same list as text</summary>

- **Observations and reflections**: a background observer turns each session into short
  observation lines and, from time to time, a reflection that rewrites them.
- **Hybrid search**: FTS5 words, trigram word parts and rank fusion (RRF); optional local
  meaning vectors (`bge-m3`) and an optional local cross-encoder rerank (`bge-reranker-v2-m3`).
- **Automatic recall and context recovery**: a few relevant records before a prompt, at
  session start and after compaction, each with its source.
- **Sessions of one project see each other**: shared memory, a session board, progress notes,
  session names, and a changed decision pushed to the sessions it concerns.
- **Output compression**: very long tool output is shortened in context; the full text is kept
  on disk.
- **Safe by default**: known secret shapes are masked before anything is written; a project
  only ever reads its own data root.
- **Ten switches**: every feature can be turned off on its own; a switched-off hook exits in the
  shell before Python starts.

</details>

## Quick start

<p align="center"><img src="docs/assets/quickstart.svg" alt="Two ways in. Option A, Claude Code plugin, for you: install memlayer from GitHub with one command, run /memlayer:setup, check with /memlayer:status; memory is on by default. Option B, project install, for a team: clone, run install.py on the project, each person runs memory.py on, then index. Both use the same engine and data root." width="900"></p>

Two ways in. Both run the same engine on the same data root, so a project can switch from one
to the other without touching its records. Open the one you want; every command has a copy button.

<details>
<summary><b>A · Claude Code plugin</b> · for you · memory on by default · ships its own Python + SQLite</summary>

<br>

**1 · Install from GitHub** (in Claude Code)

```text
/plugin install memlayer --marketplace szcn/memlayer
```

**2 · Set up**

```text
/memlayer:setup
```

Step 1 adds this repository as the marketplace `szcn` and installs `memlayer@szcn`. Nothing is
cloned or built by you: Claude Code downloads the release package for macOS on Apple Silicon
(a zip of about 15 MB that carries its own CPython and SQLite) and refuses it unless it matches the
SHA-256 pinned in [`.claude-plugin/marketplace.json`](.claude-plugin/marketplace.json).
The one-command form needs Claude Code 2.1.275 or later; from a shell, or on an older version,
the same is two commands:

```bash
claude plugin marketplace add szcn/memlayer
claude plugin install memlayer@szcn
```

> [!NOTE]
> **Install from GitHub** is new in 0.3.0. The package is not code-signed or notarised, and
> other platforms get no bundled runtime: see
> [supported platforms](docs/plugin.md#supported-platforms).

> [!TIP]
> **Build it yourself instead:** `git clone https://github.com/szcn/memlayer.git`, run
> `python3 scripts/build_plugin.py` (any Python 3.9+, on the build machine only; it fetches a
> pinned CPython runtime, checked by size and SHA-256), then
> `/plugin marketplace add /absolute/path/to/memlayer/dist/szcn` and
> `/plugin install memlayer@szcn`. The [latest release](https://github.com/szcn/memlayer/releases/latest)
> also carries that folder prebuilt (`tar -xzf memlayer-*-macos-arm64.tar.gz` gives `./szcn/`).
> To try the plugin for one session without installing anything:
> `claude --plugin-dir /absolute/path/to/memlayer/dist/szcn/plugins/memlayer`.

Commands, profiles, update and removal: [`docs/plugin.md`](docs/plugin.md).

</details>

<details>
<summary><b>B · Project install</b> · for a team · off until each person turns it on · needs Python 3.9+ with FTS5</summary>

<br>

**1 · Clone** (shell)

```bash
git clone https://github.com/szcn/memlayer.git ~/src/memlayer
```

**2 · Install into the project** (also updates an existing install)

```bash
python3 ~/src/memlayer/install.py /path/to/your-project
```

**3 · Turn it on** (each person, in the project; new sessions pick it up)

```bash
python3 tools/memlayer/memory.py on
```

**4 · Build the search index**

```bash
python3 tools/memlayer/memory.py index
```

Check and try it:

```bash
python3 tools/memlayer/memory.py status
python3 tools/memlayer/memory.py search "what did we decide about caching"
```

Or as a uv tool: `uv tool install ~/src/memlayer`, then `cd /path/to/your-project && memlayer install .`

The installer copies the layer into `<project>/tools/memlayer/`, **merges** its hooks into
`.claude/settings.json` (other hooks and keys stay) and records what it did in
`.claude/memlayer-install.json`, so `uninstall` can take back exactly that.
`install <project> --dry-run` lists what would be written and writes nothing. The installer
never overwrites a file changed locally (it names it; `--force` writes it) and writes nothing
at all when a step cannot be done safely.

</details>

<details>
<summary>Side by side: who each option is for, what it needs</summary>

| | Claude Code plugin | Project install (classic) |
|---|---|---|
| For | one person adding memory to their own Claude Code | a team that keeps the layer in its repository |
| Code lives | in the plugin folder; nothing is copied into the project | `<project>/tools/memlayer/` |
| Needs | nothing: the package carries its own runtime (CPython + SQLite) | Python 3.9+ with SQLite FTS5 |
| Memory in a project | on by default; `/memlayer:disable` turns it off | off until each person runs `memory.py on` |
| Commands | `/memlayer:<name>` (13 of them) | `python3 tools/memlayer/memory.py <name>` |
| Platforms | macOS on Apple Silicon (tested); others not supported yet | wherever that Python runs |

</details>

## How it works

<p align="center"><img src="docs/assets/memory-flow.svg" alt="Animated Memlayer memory flow" width="820"></p>

<details>
<summary>The same flow as a static diagram</summary>

```mermaid
flowchart LR
    S["Claude Code session"] -->|"hooks: SessionStart, UserPromptSubmit,<br/>PostToolUse, Pre/PostCompact, Stop, SessionEnd"| H["Memlayer hook<br/>(one entry point)"]
    H -->|"new conversation"| O["Observer / reflector<br/>claude -p on your own login"]
    O -->|"secrets masked"| OB["observations.md"]
    O -->|"secrets masked"| RF["reflections.md"]
    OB --> DB[("SQLite<br/>FTS5 words + trigram parts<br/>+ bge-m3 vectors (optional)")]
    RF --> DB
    DB --> R["Recall<br/>RRF fusion + optional rerank"]
    R -->|"records with source paths:<br/>start, after compaction, on a prompt"| S
    H -->|"very long tool output"| C["Compression<br/>(full text kept on disk)"]
```

</details>

1. **Hooks** fire on Claude Code's session events. When a session has enough new conversation,
   the **observer** (your own `claude -p`) writes short observation lines to
   `.memlayer/observations/<session>/observations.md`; the **reflector** periodically writes
   `.memlayer/reflections/<session>/reflections.md`.
2. Everything is indexed in **SQLite**: FTS5 for words, trigrams for word parts, and, in the
   Standard and Advanced profiles, meaning vectors from a local embedding model.
3. **Recall** fuses the rankings (RRF), optionally reranks the top candidates with a local
   cross-encoder, and hands a few records back with their source path and a "verify it" note.

### Retrieval profiles

`memory.py profile` (plugin: `/memlayer:profile`) shows the preferred and the active profile
and, when they differ, why; `profile lite|standard|advanced` chooses.

<p align="center">
  <img src="docs/assets/retrieval-profiles.svg" width="860" alt="Three retrieval profiles as stacks: Lite runs word search only; Standard adds local meaning search and automatic recall; Advanced adds a local rerank. A profile that cannot run falls back one step and says why.">
</p>

| | Lite | Standard (default) | Advanced |
|---|---|---|---|
| Words (FTS5), parts (trigram), RRF | yes | yes | yes |
| Meaning search (`bge-m3`, local) | – | yes | yes |
| Automatic recall before a prompt | – | yes | yes |
| Cross-encoder rerank (`BAAI/bge-reranker-v2-m3`, local) | – | – | yes |
| Needs | Python + SQLite | + an embedding runtime with `bge-m3` (≈1.2 GB; Ollama: `ollama pull bge-m3`) | + `llama-server` (llama.cpp) and the reranker model (≈636 MB) |

- A profile that cannot run **falls back and says why**: Advanced without a ready reranker runs
  as Standard, Standard without a reachable embedding model as Lite. The preference is kept and
  tried again later.
- **Nothing is downloaded without a yes.** `memory.py reranker plan` shows the source, size and
  licence of the reranker model; `reranker download --yes` fetches it. The model cache is per
  user and shared by projects; memory content never is.
- Advanced reorders the first 15 Standard candidates within a time budget; on a timeout or an
  error the Standard order is kept. `MEMLAYER_RERANK_MODE=uncertain` reranks only when the first
  two candidates are close.

## Sessions working together

Name your sessions and they share one memory: a board for messages, progress notes, each other's
records in recall, and a **change push**. When one session replaces a decision that another
session was given, the other one hears about it, once, on its next prompt. A session that never
saw the old record hears nothing.

<p align="center"><img src="docs/assets/shared-memory.svg" alt="Animated scenario: the product session changes a refund rule from 30 to 14 days; the observer records it at once; memory pushes one line to the developer session, which updates the code; an unrelated session receives nothing." width="900"></p>

A change is recognised from a `CHANGE [...] topic: … | old: … | new: …` line, an
"X (instead of Y)" record, or a newer decision file. Details:
[architecture: giving memory back](docs/architecture.md#giving-memory-back).

## Benchmarks

<p align="center">
  <img src="docs/assets/longmemeval.svg" alt="LongMemEval_S end-to-end accuracy on a 60-question sample: no memory layer 4/60, Lite 52/60, Standard 53/60, Advanced with rerank always 56/60, Advanced with rerank when unsure 54/60" width="760">
</p>

| LongMemEval_S, end to end (60 questions) | Correct | Accuracy | 95 % (Wilson) |
|---|---|---|---|
| No memory layer (the question alone) | 4 / 60 | 6.7 % | 2.6–15.9 % |
| Lite | 52 / 60 | 86.7 % | 75.8–93.1 % |
| Standard | 53 / 60 | 88.3 % | 77.8–94.2 % |
| Advanced, rerank always | 56 / 60 | 93.3 % | 84.1–97.4 % |
| Advanced, rerank when uncertain | 54 / 60 | 90.0 % | 79.9–95.3 % |

<p align="center">
  <img src="docs/assets/coding-recall.svg" alt="Coding recall in a fresh session: Claude Code alone 0 correct, 20 don't know, 0 wrong; Claude Code with Memlayer 16 correct, 4 don't know, 0 wrong" width="760">
</p>

| Coding recall (20 facts, new session each) | Correct | Don't know | Wrong |
|---|---|---|---|
| Claude Code alone | 0 | 20 | 0 |
| Claude Code + Memlayer plugin | 16 | 4 | 0 |

**Method.**
- *LongMemEval_S* (Wu et al., ICLR 2025; cleaned release, MIT): a stratified sample of 60 of the
  500 questions (4 abstention questions), seed 20261224, the same 60 for every arm. The first ten
  sessions found by search go to the answering model in date order; Sonnet answers, Sonnet
  judges with the benchmark's own judge prompt.
- *Coding recall*: a synthetic project; in four earlier sessions a person states decisions (a
  number, a name, an error code), nothing is written to the project. Each of 20 questions is
  asked in a **new** `claude -p` session (no `--resume`), model Haiku. Two questions ask for a
  value a later session replaced; only the new value counts. Exact-match scoring, no judge.

**Limits.**
- One run of each arm. The intervals of the memory arms overlap: with 60 questions, one profile
  is not shown to be better than another.
- LongMemEval here measures the **search engine over raw session text**; the observer chain used
  in real work is not exercised. The four correct answers without memory are the four
  abstention questions.
- The figures are not comparable with published full-set scores (other sample size, other
  answering model and judge). They are not a leaderboard entry.
- The coding trial measures what carries over **when nobody writes anything down**. A person who
  keeps decisions in `CLAUDE.md` gets them back without Memlayer; that arm was not run.

Full tables, per-type results and how to reproduce: [`docs/benchmark.md`](docs/benchmark.md)
(LongMemEval, coding recall, what Claude Code keeps without Memlayer). Raw results are in [`bench/results/`](bench/results/); the charts are drawn from them by
[`docs/assets/make_charts.py`](docs/assets/make_charts.py).

## Privacy

Records are written only under `<project>/.memlayer/` (owner-only, with its own `.gitignore`).
Known secret shapes (API keys, bearer and basic credentials, passwords in URLs and flags,
cookie values) are masked before anything is written; masking cannot be turned off, and it is a
pattern match, so treat the data root as holding conversation excerpts.

**"Local storage" does not mean "offline."**

| Call | When | To | Cost |
|---|---|---|---|
| Observation, reflection | features on (default), enough new conversation | a Claude model through the `claude` CLI on your machine (`claude -p`, `claude-sonnet-5-5` unless `MEMLAYER_OBSERVER_MODEL` says otherwise) | counts against the Claude Code login of the person running the session |
| Embedding | Standard / Advanced | a local runtime on `127.0.0.1` (Ollama) | none |
| Reranking | Advanced | a local `llama-server` on `127.0.0.1`, stopped after 10 idle minutes | none |
| Reranker download | only after an explicit yes | huggingface.co, one public file | none |

Turning observation and reflection off leaves a layer that makes no model call at all. Records
found by a search go to the model in the session: do not index documents holding personal data,
customer data or secrets. Details: [`docs/privacy.md`](docs/privacy.md).

## Configuration

**Project profile**, `.claude/memlayer.json` (written only when you change something):

| Key | Default | Meaning |
|---|---|---|
| `retrieval_profile` | `standard` | `lite`, `standard` or `advanced` for the whole project; a person's `MEMLAYER_RETRIEVAL_PROFILE` wins |
| `observation`, `reflection` | `true` | the background observer and reflector (model calls on the person's own account) |
| `context_recovery`, `shared_memory`, `change_notification`, `output_compression` | `true` | context at start and after compaction; recall of the project's other sessions; changed decisions pushed; long tool output shortened |
| `board`, `session_names`, `progress_notes`, `session_log` | `true` | session board, session names, progress notes, one line per session open / close |
| `team_file` | `docs/memlayer/knowledge.md` | shared team knowledge file (indexed) |
| `decisions_dir` | `""` | a decisions folder to index; decision records win over memory |
| `extra_sources` | `[]` | Markdown folders inside the project to index as documents |

**Environment variables** (the most useful ones):

| Variable | Effect |
|---|---|
| `MEMLAYER_ENABLED` | the personal on/off switch the hook guard reads (classic install) |
| `MEMLAYER_RETRIEVAL_PROFILE` | `lite` / `standard` / `advanced` for you, over the project's choice |
| `MEMLAYER_RERANK_MODE` | `always` or `uncertain` (Advanced) |
| `MEMLAYER_EMBED` | `off` disables meaning search |
| `MEMLAYER_EMBED_MODEL`, `MEMLAYER_DOC_EMBED_MODEL` | embedding model for memory records / documents (default `bge-m3`) |
| `MEMLAYER_OBSERVER_MODEL` | model of the observer and reflector calls |
| `MEMLAYER_FEATURE_<NAME>` | `on` / `off` for one feature, e.g. `MEMLAYER_FEATURE_OBSERVATION=off` |
| `MEMLAYER_DATA_DIR` | another data root instead of `<project>/.memlayer/` |
| `MEMLAYER_EXTRA_SOURCES`, `MEMLAYER_TEAM_FILE`, `MEMLAYER_DECISIONS_DIR` | document sources to index |
| `MEMLAYER_RERANKER_BIN`, `MEMLAYER_RERANKER_MODEL`, `MEMLAYER_MODEL_CACHE` | reranker runtime, model file and the per-user model cache |
| `MEMLAYER_CLAUDE_BIN` | the `claude` executable the observer calls |

## Uninstall

**Plugin**

```bash
claude plugin uninstall memlayer@szcn       # or: claude plugin disable memlayer@szcn
claude plugin marketplace remove szcn
```

The plugin changed no settings file, hook or status line of yours, so there is nothing to
restore.

**Classic install**

```bash
python3 ~/src/memlayer/install.py uninstall /path/to/your-project
```

`uninstall` takes back exactly what install added (hooks, files still as it wrote them,
`.gitignore` lines, empty folders it created); files you changed are kept and named.

**Your records are never deleted by Memlayer.** To delete them, remove the project's
`.memlayer/` yourself (and, if you like, the model cache:
`~/Library/Application Support/memlayer/` on macOS).

## Documentation

| | |
|---|---|
| Architecture: hooks, observer, index, recall | [`docs/architecture.md`](docs/architecture.md) |
| Settings, profiles and environment variables | [`docs/configuration.md`](docs/configuration.md) |
| Plugin: commands, profiles, update, remove, platforms | [`docs/plugin.md`](docs/plugin.md) |
| Privacy, local data, model calls and who pays | [`docs/privacy.md`](docs/privacy.md) |
| Data layout and deleting | [`docs/data-layout.md`](docs/data-layout.md) |
| Benchmarks: LongMemEval, coding recall | [`docs/benchmark.md`](docs/benchmark.md) |

## Development

```bash
uv run --group dev pytest                    # or: python3 -m pytest tests
uv run --group dev ruff check . && uv run --group dev ruff format --check .
```

The layer is the package `src/memlayer/` (standard library only). The installer copies its
modules flat into `<project>/tools/memlayer/`, where they run by path; the plugin ships the same
package. Main modules: `memory.py` (CLI), `hooks.py` (single hook entry point), `observer.py`,
`context.py` (session start, compaction, recall), `retrieval.py`, `reranker.py`,
`compression.py`, `common.py` (paths, state, masking), `profile.py`, `installer.py`.
On a fresh clone the test suite passes on Python 3.13 (857 passed, 3 skipped) and 3.9 (856 passed,
4 skipped); two of the skips need the bundled plugin runtime (`scripts/build_plugin.py`).

## Contributing

Issues and pull requests are welcome. Please run the tests and ruff before opening a pull
request, keep the engine on the standard library, and include a test for each behaviour change.
See [`CONTRIBUTING.md`](CONTRIBUTING.md). Security issues: [`SECURITY.md`](SECURITY.md).

## License

MIT, see [`LICENSE`](LICENSE). No model file is bundled: BGE-M3 (MIT) and BGE-reranker-v2-m3
(Apache-2.0) are fetched by you, from their publishers, only when you choose a profile that uses
them. Third-party components of the built plugin package are listed in its
`THIRD-PARTY-NOTICES.md`.

## Star history

[![Star History Chart](https://api.star-history.com/svg?repos=szcn/memlayer&type=Date)](https://star-history.com/#szcn/memlayer&Date)
