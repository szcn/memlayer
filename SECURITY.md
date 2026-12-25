# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 0.2.x | yes |
| < 0.2 | no |

## Reporting a vulnerability

Please report security issues **privately** through GitHub:
**Security → Report a vulnerability** on this repository
(<https://github.com/szcn/memlayer/security/advisories/new>).
Do not open a public issue for a vulnerability.

Useful to include: the Memlayer version (`python3 install.py version`, `memlayer version`, or `/memlayer:status` for the plugin), the install
path (plugin or classic), the OS, and the steps to reproduce. **Do not paste real secrets,
memory records or conversation excerpts**; describe their shape instead.

You can expect a first answer within 7 days. This is a personal project maintained in spare
time; there is no bug bounty.

## Scope

In scope, for example:

- a secret that passes the masking and is written to the data root in a known, common shape;
- a project reading, searching or recalling another project's records;
- the installer writing outside the project, following a symbolic link out of it, or
  overwriting a locally changed file without `--force`;
- a model or runtime download happening without the person's explicit yes;
- the plugin package failing its own `SHA256SUMS` check after a release download.

Out of scope: secrets in shapes the masking does not claim to know (masking is a pattern match,
see `docs/privacy.md`), and content a person chooses to index.
