"""The engine must import without PortAudio (sounddevice) and without mcp."""

from __future__ import annotations

import subprocess
import sys
import textwrap

_SCRIPT = textwrap.dedent(
    """
    import importlib, pkgutil, sys
    sys.modules["sounddevice"] = None  # any `import sounddevice` now raises ImportError
    import rew_subopt
    names = [m.name for m in pkgutil.walk_packages(rew_subopt.__path__, "rew_subopt.")]
    for name in ["rew_subopt", *names]:
        importlib.import_module(name)
    leaked = sorted(m for m in sys.modules if m == "mcp" or m.startswith("mcp."))
    assert not leaked, f"the engine imported mcp: {leaked}"
    print(len(names))
    """
)


def test_engine_imports_with_sounddevice_blocked_and_never_imports_mcp() -> None:
    r = subprocess.run([sys.executable, "-c", _SCRIPT], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    assert int(r.stdout) >= 5  # walked at least cli, config, errors, grid, dsp.base
