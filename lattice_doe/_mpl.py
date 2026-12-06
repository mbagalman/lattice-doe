# _mpl.py
# License: MIT
"""Matplotlib backend selection that stays out of the user's way."""

from __future__ import annotations

import os
import sys


def use_headless_backend_if_unset() -> None:
    """Select the non-interactive ``Agg`` backend unless a backend is already chosen.

    The CLI, the REST server and the Streamlit app render figures to files with
    no display available, where a GUI backend can fail outright, so ``Agg`` is
    the right default there.

    Forcing it unconditionally is wrong in two cases, because
    ``matplotlib.use`` is process-global and switches the backend even after
    ``pyplot`` has been imported:

    * inside a Jupyter kernel, where it replaces the inline backend and
      ``plt.show()`` silently displays nothing for the rest of the session;
    * in a script whose author already picked a backend, via ``MPLBACKEND`` or
      by importing ``pyplot`` before this package.

    In those cases the existing backend is left alone. Saving figures works on
    every backend, so nothing here depends on ``Agg`` being active.
    """
    if "ipykernel" in sys.modules or "matplotlib.pyplot" in sys.modules:
        return
    if os.environ.get("MPLBACKEND"):
        return

    import matplotlib

    matplotlib.use("Agg")
