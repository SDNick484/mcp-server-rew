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
