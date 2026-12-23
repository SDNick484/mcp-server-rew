# Contributing

```sh
git clone https://github.com/SDNick484/mcp-server-rew.git && cd mcp-server-rew
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest && python scripts/sync_shared.py --check
```

The rules the code follows are in [CLAUDE.md](CLAUDE.md). One branch and one pull request per change, with the gate above
passing. Each change adds a bullet to the `[Unreleased]` section of [CHANGELOG.md](CHANGELOG.md).

`src/rew_mcp/{logsafe,tasks,ratelimit,registry,lookup,tools,feedback}.py`, their tests, and `scripts/sync_shared.py` are
shared with sibling servers and come from [mcp-server-shared](https://github.com/SDNick484/mcp-server-shared). Change
them there, then run `python scripts/sync_shared.py --update` here and commit the files together with `shared.lock`.

Tests marked `integration` (a live REW) and `hardware` (real audio devices and miniDSP) are deselected by default; run
them with `pytest -m integration` or `pytest -m hardware`.

## Releasing

The version lives only in `src/rew_subopt/__init__.py` (`rew_mcp` re-exports it, `pyproject.toml` reads it). Pushing a
tag like `v0.1.0` runs `.github/workflows/release.yml`, which publishes to PyPI and creates a GitHub release. No PyPI
token is stored anywhere: PyPI's trusted publishing trusts the workflow instead.

One-time setup, by the repository owner:

1. On pypi.org, add a pending publisher for the project `mcp-server-rew` (Account settings, Publishing): owner
   `SDNick484`, repository `mcp-server-rew`, workflow `release.yml`, environment `pypi`.
2. On GitHub, create an environment named `pypi` (Settings, Environments). Require a reviewer if you want a manual gate
   before each upload.

For each release:

1. Set `__version__` in `src/rew_subopt/__init__.py` (for example `0.2.0`) and rename the CHANGELOG `[Unreleased]`
   heading to `## [0.2.0] - <date>`, with a fresh empty `[Unreleased]` above it. Merge that through a PR. Bump the
   version every time: pip treats a same-version install as already satisfied.
2. Tag the merge commit and push the tag: `git tag -a v0.2.0 -m v0.2.0 && git push origin v0.2.0`. Don't make the tag
   from GitHub's Releases page; the workflow creates the release itself.

The workflow stops before publishing if the tag does not equal `v` plus `__version__`, if CHANGELOG.md has no section
for that version, if `twine check --strict` fails, or if the built wheel does not install, run both commands'
`--version`, and answer an MCP client over stdio with the right version. The GitHub release notes are that CHANGELOG
section.
