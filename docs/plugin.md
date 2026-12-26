# Memlayer as a Claude Code plugin

Plugin name `memlayer`, marketplace `szcn`. This page is the quick start, the command list, and
how to build, verify, update, release and remove it.

## Quick start

Install from GitHub, in Claude Code (2.1.275 or later for the one-command form):

```text
/plugin install memlayer --marketplace szcn/memlayer
/memlayer:setup
```

From a shell, or on an older version, the same is two commands:

```bash
claude plugin marketplace add szcn/memlayer
claude plugin install memlayer@szcn
```

What happens: the repository is the marketplace. Its
[`.claude-plugin/marketplace.json`](../.claude-plugin/marketplace.json) lists one plugin whose
source is the release zip of this version
(`memlayer-<version>-macos-arm64.zip`, about 15 MB), pinned by SHA-256. Claude Code clones the
repository for the catalog, downloads the zip when you install, refuses it if the digest does
not match, and unpacks it into its plugin cache. You run the install command; nothing is fetched
before that, and nothing after it without your yes (see
[Retrieval profiles and models](#retrieval-profiles-and-models)).

### Or build it yourself

The same package from a clone (once per version; needs any Python 3.9+ on the build machine only):

```bash
python3 scripts/build_plugin.py          # writes dist/szcn/ (marketplace) with plugins/memlayer/
```

```text
/plugin marketplace add <absolute path to dist/szcn>
/plugin install memlayer@szcn
/memlayer:setup
```

The folder a release's `memlayer-<version>-macos-arm64.tar.gz` unpacks to (`./szcn/`) is that
same `dist/szcn`. Both marketplaces are named `szcn`, so a machine has one of them at a time:
to move from a local folder to GitHub, run `claude plugin marketplace remove szcn` first (it
uninstalls the plugin; project data stays), then install from GitHub.

To try the plugin for one session without installing anything:
`claude --plugin-dir <path to dist/szcn/plugins/memlayer>` (the release zip works there too).

Nothing else is needed for the Lite profile: the package carries its own runtime (CPython with
its own SQLite). No system Python, Homebrew, `sqlite3` command, Docker, Ollama or model is
used, nothing is installed system-wide, and no `sudo` is asked for.

## What happens in a project

- Memory is **on by default** in a project (a folder with `.git`, or any folder that is not your
  home folder or `/`). The first session start prepares an empty data root, `<project>/.memlayer/`
  (with its own `.gitignore`), and shows a note once: what is recorded where, which account pays
  for the model calls, how to turn it off and how to delete it. `/memlayer:enable` turns it on
  in a folder where it does not start by itself.
- `/memlayer:disable` stops it in that project. Nothing is deleted, and it never turns itself
  on again there.
- The project's own choices (features, retrieval profile) go to `<project>/.claude/memlayer.json`,
  written only when you change something.
- A Git worktree shares its main checkout's memory. Two projects never share one.
- If the project already has the classic install (`tools/memlayer/`), that install's hooks do
  the work and the plugin's hooks stay silent: one executor, no double observation, log line or
  context. `/memlayer:status` says which one is active.

## Commands

| Command | Does |
|---|---|
| `/memlayer:setup [lite\|standard\|advanced]` | first-use check: runtime, SQLite search, profile choice, which models are ready |
| `/memlayer:status` | project, version, memory on/off and why, preferred / active profile, fallback reason, models, index |
| `/memlayer:search <query>` | explicit search of the memory and the optional document index, every hit with its source |
| `/memlayer:settings [<feature> on\|off\|default]` | the ten features, one by one |
| `/memlayer:profile [lite\|standard\|advanced\|default]` | show or change the retrieval profile |
| `/memlayer:sessions [name <NAME>]` | list the project's sessions; name this one |
| `/memlayer:board [post "<message>"]` | the session board |
| `/memlayer:progress [add "<line>" \| list]` | progress notes |
| `/memlayer:recall [<question>]` | this session's recorded context with sources; with a question, what automatic recall would give |
| `/memlayer:reindex` | re-embedding preview (changes nothing), then a safe index update |
| `/memlayer:doctor` | runtime, SQLite, hooks, settings, permissions, models |
| `/memlayer:enable` / `/memlayer:disable` | memory on / off in this project; nothing is deleted |

Each is a skill that runs the plugin's launcher, `bin/memlayer <command>`; the same launcher is
on the Bash tool's `PATH` while the plugin is enabled. Only the `/memlayer:<name>` form is
provided: several names (`status`, `doctor`) are also built-in commands, so no bare name is
claimed.

**Not provided by the plugin:** a status line. Claude Code has no plugin mechanism for the
`statusLine` setting (it lives only in a settings file), so the plugin does not write one. The
classic install offers it.

## Retrieval profiles and models

| Profile | Needs | If it is missing |
|---|---|---|
| Lite | nothing | — |
| Standard (default) | a local embedding runtime with `bge-m3` (Ollama: `ollama pull bge-m3`) | runs as Lite, says why, tries again later by itself |
| Advanced | Standard + `llama-server` (llama.cpp) + the reranker model file | runs as Standard, says why |

The plugin downloads no model by itself. `/memlayer:setup` shows what each profile needs;
the reranker file (`bge-reranker-v2-m3`, GGUF Q8_0, 636 MB, Apache-2.0) is fetched only by
`memlayer reranker download --yes` after `memlayer reranker plan` showed source, size and
licence. Model files live in a per-user cache outside the plugin and outside every project, so
projects share the file and never their memory.

## Update

Installed from GitHub:

```bash
claude plugin marketplace update szcn           # the catalog: which version is current
claude plugin update memlayer@szcn              # downloads that version's zip, if it is newer
```

Updates are not automatic unless you turn auto-update on for the marketplace (`/plugin`,
Marketplaces). Built from a clone:

```bash
python3 scripts/build_plugin.py                 # the new version
claude plugin update memlayer@szcn
```

The plugin folder is replaced; the project's `.memlayer/` and `.claude/memlayer.json` and the
user's model cache are not in it and stay. (A marketplace added from a local path loads the
plugin in place, so a rebuild is picked up at the next session start even without `update`.)

## Remove

```bash
claude plugin uninstall memlayer@szcn          # or: claude plugin disable memlayer@szcn
claude plugin marketplace remove szcn
```

Removing the plugin deletes no project data: every `.memlayer/` stays where it is. The plugin
writes nothing into `CLAUDE_PLUGIN_DATA`, so `--keep-data` has nothing of Memlayer's to keep.
It changed no settings file, hook or status line of yours, so there is nothing to restore.
Deleting the records is a separate step you take yourself: remove the project's `.memlayer/`
(and, if you want, the model cache: `~/Library/Application Support/memlayer/`).

## Supported platforms

| Platform | State |
|---|---|
| macOS on Apple Silicon (arm64) | supported: bundled runtime, tested |
| macOS on Intel, Linux, Windows | **not tested, not supported.** The package carries no runtime for them. The launcher falls back to a `python3` it finds on `PATH` when that exists, which may work, but nothing was verified there. |

Not checked: Gatekeeper behaviour when the package arrives through a browser download (a
quarantine attribute on the bundled interpreter); code signing and notarisation of the package.
The package was built and run on the machine that built it. The release zip was loaded there
with `claude --plugin-dir <zip>` (Claude Code 2.1.358); the install from GitHub is checked
against each published release.

## Trying it in isolation

To try the package without touching your own Claude Code configuration, give Claude Code a
throwaway home and configuration folder for the trial:

```bash
T=$(mktemp -d)
export HOME="$T/home" CLAUDE_CONFIG_DIR="$T/home/.claude"; mkdir -p "$CLAUDE_CONFIG_DIR"
claude plugin validate --strict dist/szcn/plugins/memlayer
claude plugin validate --strict dist/szcn
claude plugin marketplace add "$PWD/dist/szcn"
claude plugin install memlayer@szcn
"$CLAUDE_CONFIG_DIR"/plugins/cache/szcn/memlayer/*/bin/memlayer status
claude plugin uninstall memlayer@szcn && claude plugin marketplace remove szcn
```

## Package contents and verification

`dist/szcn/plugins/memlayer/`: `.claude-plugin/plugin.json`, `hooks/hooks.json`, `skills/`
(13), `bin/memlayer` (POSIX sh), `lib/memlayer/` (the engine, standard library only),
`runtime/python/` (CPython 3.13.18 from python-build-standalone, release 20261215, pinned by URL
and SHA-256 in `scripts/build_plugin.py`; tests, IDLE, Tk, pip and headers removed), `LICENSE`
(MIT), `THIRD-PARTY-NOTICES.md`, `BUILD.json`, and `SHA256SUMS` over every file:

```bash
cd dist/szcn/plugins/memlayer && shasum -a 256 -c SHA256SUMS
python3 scripts/build_plugin.py --verify <plugin folder>     # the same check, any install
```

The release zip holds that folder with two differences: its root is the plugin folder itself,
and the runtime's `bin/python3` and `bin/python` links are left out (a zip extraction may write
a link as a small text file; the launcher starts `bin/python3.13` directly). `SHA256SUMS` lists
regular files only, so it matches both forms.

## Releasing a version

For maintainers. The marketplace file pins the zip by SHA-256, so the pin is a commit of its
own, after the one the package is built from. `BUILD.json` names the last commit that changed
what goes into the package (the engine, `plugin/`, `LICENSE`, `README.md`, the build script), so
the pin commit does not change the package, and a rebuild at the tag gives the pinned zip again:

```bash
# 1. version in src/memlayer/__init__.py and plugin/…/plugin.json, CHANGELOG; commit
python3 scripts/build_plugin.py --release <folder> --pin    # 2. archives, .sha256, the pin
claude plugin validate --strict . && git commit .claude-plugin/marketplace.json   # 3.
# 4. tag v<version> on that commit, push, attach the four files in <folder> to the release
```

`--release` writes `memlayer-<version>-macos-arm64.zip` (what the marketplace installs) and
`memlayer-<version>-macos-arm64.tar.gz` (the `szcn/` folder), each with a `.sha256`. Built from
a clean commit, both are repeatable byte for byte on one machine. The install from GitHub works
once the release with exactly that zip is published; until then `/plugin install` ends in a
download error.
