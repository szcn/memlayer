# Contributing to Memlayer

Thanks for taking the time. Bug reports, documentation fixes and pull requests are welcome.

## Before you start

- For a larger change, open an issue first so we can agree on the approach.
- Security issues: please do **not** open a public issue; see [`SECURITY.md`](SECURITY.md).

## Development setup

```bash
git clone https://github.com/szcn/memlayer.git
cd memlayer
uv run --group dev pytest                    # or: python3 -m pytest tests (pytest needed)
uv run --group dev ruff check . && uv run --group dev ruff format --check .
```

The engine runs on Python 3.9+ (the macOS system `python3`), so please keep new code
3.9-compatible; ruff targets `py39`.

## Ground rules

- **Standard library only** in `src/memlayer/`. No runtime dependency; the models of the
  Standard and Advanced profiles stay optional and local.
- **A test for every behaviour change.** Tests must not call a real model, the network or a
  real `claude` binary; use the fakes in `tests/` (for example `tests/fixtures/fake_llama_server.py`).
- **Never weaken privacy.** Secret masking and project isolation cannot be turned off; a change
  that writes anything new must say where and must keep it inside the data root.
- **The installer writes nothing when a step cannot be done safely**, and `uninstall` takes back
  exactly what install wrote. Keep both properties.
- Messages, code and identifiers are in English.
- Benchmark numbers in docs come from files in `bench/results/`; do not edit a figure by hand.

## Pull requests

1. Fork, create a branch, make the change with tests.
2. Run the tests and ruff (above).
3. Update `CHANGELOG.md` under **Unreleased** and the docs the change touches.
4. Open the pull request with a short description of what changed and why.

By contributing you agree that your contribution is licensed under the MIT License of this
project.
