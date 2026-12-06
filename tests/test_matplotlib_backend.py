"""Importing lattice_doe must not hijack the user's Matplotlib backend.

``matplotlib.use`` is process-global and takes effect even after ``pyplot``
is imported, so an unconditional ``matplotlib.use("Agg")`` at import time
silently disabled inline plotting for every Jupyter user of the package.
Each case runs in a fresh interpreter because backend state is global.
"""

import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("matplotlib")


def _run(snippet, env_extra=None):
    env = {k: v for k, v in os.environ.items() if k != "MPLBACKEND"}
    env.update(env_extra or {})
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(snippet)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip().splitlines()[-1].lower()


def test_headless_default_is_agg():
    out = _run("""
        import lattice_doe, lattice_doe.diag_plots
        import matplotlib
        print(matplotlib.get_backend())
        """)
    assert out == "agg"


def test_backend_chosen_before_import_is_kept():
    out = _run("""
        import matplotlib
        matplotlib.use("svg")
        import matplotlib.pyplot as plt
        import lattice_doe, lattice_doe.diag_plots, lattice_doe.diag_export
        print(matplotlib.get_backend())
        """)
    assert out == "svg"


def test_mplbackend_env_var_is_respected():
    out = _run(
        """
        import lattice_doe, lattice_doe.diag_plots
        import matplotlib
        print(matplotlib.get_backend())
        """,
        env_extra={"MPLBACKEND": "pdf"},
    )
    assert out == "pdf"


def test_backend_is_left_alone_inside_a_jupyter_kernel():
    # A running kernel is detected by ipykernel being loaded; simulate that
    # without needing the real package or a live kernel.
    out = _run("""
        import sys, types
        sys.modules["ipykernel"] = types.ModuleType("ipykernel")
        import matplotlib
        before = matplotlib.get_backend()
        import lattice_doe, lattice_doe.diag_plots, lattice_doe.diag_export
        from lattice_doe._mpl import use_headless_backend_if_unset
        use_headless_backend_if_unset()
        print(matplotlib.get_backend() == before)
        """)
    assert out == "true"
