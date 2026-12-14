from __future__ import annotations

import argparse
import ast
import importlib
import pkgutil
from pathlib import Path

import pytest

import rew_mcp
import rew_subopt
from rew_mcp.cli import main as mcp_main
from rew_subopt import commands
from rew_subopt.cli import build_parser, main
from rew_subopt.errors import RewSubOptError


def test_every_listed_command_has_register_and_run() -> None:
    for name in commands.COMMANDS:
        mod = importlib.import_module(f"rew_subopt.commands.{name}")
        assert callable(getattr(mod, "register", None)), f"commands/{name}.py needs register(subparsers)"
        assert callable(getattr(mod, "run", None)), f"commands/{name}.py needs run(args) -> int"


def test_every_command_module_is_listed_once() -> None:
    on_disk = {m.name for m in pkgutil.iter_modules(commands.__path__) if not m.name.startswith("_")}
    assert sorted(commands.COMMANDS) == sorted(on_disk)
    assert len(set(commands.COMMANDS)) == len(commands.COMMANDS)


def test_commands_list_is_one_entry_per_line() -> None:
    """Keeps the append point merge-friendly: parallel changes each add their own line."""
    tree = ast.parse(Path(commands.__file__).read_text())
    lists = [n.value for n in ast.walk(tree) if isinstance(n, ast.AnnAssign) and isinstance(n.value, ast.List)]
    assert len(lists) == 1
    lines = [e.lineno for e in lists[0].elts]
    assert len(set(lines)) == len(lines)


def test_no_command_prints_help_and_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    assert "rew-subopt" in capsys.readouterr().err


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert rew_subopt.__version__ in capsys.readouterr().out


def test_run_dispatch_and_error_handling(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    class Fake:
        @staticmethod
        def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
            p = sub.add_parser("fake")
            p.add_argument("--fail", action="store_true")
            p.set_defaults(run=Fake.run)

        @staticmethod
        def run(args: argparse.Namespace) -> int:
            if args.fail:
                raise RewSubOptError("boom")
            return 0

    monkeypatch.setattr(commands, "COMMANDS", ["fake"])
    monkeypatch.setattr(importlib, "import_module", lambda name: Fake)
    assert build_parser().parse_args(["fake"]).run is Fake.run
    assert main(["fake"]) == 0
    assert main(["fake", "--fail"]) == 1
    assert "error: boom" in capsys.readouterr().err


def test_versions_come_from_one_place() -> None:
    assert rew_mcp.__version__ == rew_subopt.__version__


def test_mcp_entry_point_prints_its_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        mcp_main(["--version"])
    assert e.value.code == 0 and rew_mcp.__version__ in capsys.readouterr().out


def test_mcp_entry_point_serves_over_stdio(monkeypatch: pytest.MonkeyPatch) -> None:
    from rew_mcp import server

    ran: list[str] = []
    monkeypatch.setattr(server.mcp, "run", lambda *a, **k: ran.append("stdio") if not (a or k) else ran.append("other"))
    assert mcp_main([]) == 0 and mcp_main(["serve"]) == 0
    assert ran == ["stdio", "stdio"]  # no transport argument: stdio, never HTTP
