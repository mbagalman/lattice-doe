"""The examples gallery must stay readable on GitHub and must keep running.

Two layers:

* Fast structural checks on the committed notebooks (every PR). They are
  published with their output so they render on GitHub, so a notebook
  committed without output, or with an error in it, is a broken page.
* A slow test that re-executes each notebook from scratch (weekly slow
  suite), so an API change cannot silently leave the gallery stale.
"""

import json
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
NOTEBOOKS = sorted(EXAMPLES.glob("*.ipynb"))


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_gallery_has_notebooks_and_an_index():
    assert len(NOTEBOOKS) >= 6
    index = (EXAMPLES / "README.md").read_text(encoding="utf-8")
    for path in NOTEBOOKS:
        assert path.name in index, f"{path.name} is not linked from examples/README.md"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
class TestCommittedNotebook:
    def test_opens_with_a_what_you_will_learn_preface(self, path):
        first = _load(path)["cells"][0]
        assert first["cell_type"] == "markdown"
        text = "".join(first["source"])
        assert text.startswith("# ")
        assert "## What you'll learn" in text

    def test_is_committed_with_output_and_without_errors(self, path):
        code_cells = [c for c in _load(path)["cells"] if c["cell_type"] == "code"]
        assert code_cells
        outputs = [o for c in code_cells for o in c.get("outputs", [])]
        assert outputs, "notebook was committed without its output"
        assert not [o for o in outputs if o.get("output_type") == "error"]
        assert not [o for o in outputs if o.get("name") == "stderr"], "stray warnings in output"
        has_figure = any("image/png" in o.get("data", {}) for o in outputs)
        assert has_figure, "notebook has no rendered chart"

    def test_links_to_other_notebooks_resolve(self, path):
        import re

        for cell in _load(path)["cells"]:
            if cell["cell_type"] != "markdown":
                continue
            for target in re.findall(r"\]\(([^)#]+\.(?:ipynb|md))\)", "".join(cell["source"])):
                if not target.startswith("http"):
                    assert (EXAMPLES / target).exists(), f"broken link to {target}"


@pytest.mark.slow
@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_executes_from_scratch(path, monkeypatch):
    # The kernel inherits this process's environment. Importing streamlit (which
    # other tests in a full run do) sets MPLBACKEND=Agg, and ipykernel only picks
    # the inline backend when MPLBACKEND is unset, so charts would not render.
    monkeypatch.delenv("MPLBACKEND", raising=False)
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    pytest.importorskip("matplotlib")

    nb = nbformat.read(path, as_version=4)
    client = nbclient.NotebookClient(
        nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(EXAMPLES)}}
    )
    client.execute()

    outputs = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", [])]
    assert any("image/png" in o.get("data", {}) for o in outputs), "charts did not render inline"
