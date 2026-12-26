# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.3.0] - 2026-12-26

### Added

- Install from GitHub: the repository is a Claude Code marketplace
  (`.claude-plugin/marketplace.json`, name `szcn`). `/plugin install memlayer --marketplace
  szcn/memlayer` downloads the release zip for macOS on Apple Silicon, pinned by SHA-256; no
  clone and no build.
- `scripts/build_plugin.py --release DIR [--pin]`: writes the release archives
  (`memlayer-<version>-macos-arm64.zip` and `.tar.gz`, each with a `.sha256`), repeatable from a
  clean commit, and pins the zip in the marketplace file.

### Changed

- The launcher starts the bundled interpreter by its versioned file (`bin/python3.13`), so a
  package unpacked from a zip, which has no `python3` link, runs on its own runtime.
- README Quick start: each option is a collapsible box (closed by default) with numbered,
  copyable steps under the overview diagram; option A is the install from GitHub.
- README hero: a cache-TTL example on top, a second diagram for a decision that changes
  mid-day and is pushed once to the session still coding; the refund example moved into a
  collapsible box.
- README header: animated logo (`logo-animated.svg`: the record lines are written, the dot
  is recalled, a light runs back down); the static `logo.svg` stays for other uses.

## [0.2.0] - 2026-12-25

First public release.

### Added

- Background observer and reflector: short observation lines and periodic reflections per
  session, written with the person's own `claude -p`, secrets masked before writing.
- Search over SQLite FTS5 (words), trigram parts and rank fusion, with optional local meaning
  vectors (`bge-m3`) and an optional local cross-encoder rerank (`bge-reranker-v2-m3`).
- Retrieval profiles Lite, Standard (default) and Advanced, with visible fallback and reason;
  `MEMLAYER_RERANK_MODE=uncertain` for conditional reranking.
- Automatic recall before a prompt, context recovery at session start and after compaction,
  each record with its source path.
- A record replaced by a later decision is dropped from automatic recall and marked in search.
- Shared memory between sessions of one project, session board, progress notes, session names,
  change notification and tool-output compression; ten features, each with its own switch.
- Claude Code plugin (`memlayer@szcn`) built from a clone with `scripts/build_plugin.py`, with a
  bundled CPython runtime for macOS on Apple Silicon; 13 `/memlayer:<name>` commands.
- Classic project install (`install.py`, or `memlayer install` as a uv tool) that merges hooks,
  records what it wrote, and takes exactly that back on `uninstall`.
- Benchmarks: LongMemEval_S end-to-end and retrieval, a coding recall trial, and a labelled
  synthetic set (`bench/`, `docs/benchmark*.md`).

[Unreleased]: https://github.com/szcn/memlayer/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/szcn/memlayer/releases/tag/v0.3.0
[0.2.0]: https://github.com/szcn/memlayer/releases/tag/v0.2.0
