# tests/test_public_docs.py
# License: MIT
"""User-facing text must not leak internal ticket IDs, and must match the code.

Ticket IDs belong in ``#`` comments and ``dev/``. Users read public docstrings,
the REST schema, app text and ``docs/``.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import re
from pathlib import Path

import pytest

import lattice_doe

ROOT = Path(__file__).resolve().parents[1]
TICKET_ID = re.compile(r"\b(?:SR|UX|CR|TD|IA|RV|MT|RL|MR|GL|TICKET)-\d+")
USER_DOCS = [ROOT / "README.md", ROOT / "examples" / "README.md", *(ROOT / "docs").glob("*.md")]


def _leaks(text: str) -> list[str]:
    return TICKET_ID.findall(text or "")


class TestNoTicketIdsInUserFacingText:
    @pytest.mark.parametrize(
        "module",
        ["lattice_doe", "lattice_doe.contrasts", "lattice_doe.power_curves"],
    )
    def test_public_docstrings(self, module):
        mod = importlib.import_module(module)
        found = {module: _leaks(mod.__doc__)}
        for name, obj in vars(mod).items():
            if name.startswith("_") or not (inspect.isfunction(obj) or inspect.isclass(obj)):
                continue
            if obj.__module__.startswith("lattice_doe"):
                found[name] = _leaks(obj.__doc__)
        assert {k: v for k, v in found.items() if v} == {}

    def test_every_export_docstring(self):
        found = {n: _leaks(getattr(lattice_doe, n).__doc__) for n in lattice_doe.__all__}
        assert {k: v for k, v in found.items() if v} == {}

    def test_openapi_schema(self):
        pytest.importorskip("fastapi")
        from lattice_doe.api_server.main import create_app

        assert _leaks(str(create_app().openapi())) == []

    def test_app_text(self):
        """String literals in the app, excluding docstrings (never displayed)."""
        found = []
        for path in (ROOT / "lattice_doe" / "app").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            docstrings = {
                id(node.body[0].value)
                for node in ast.walk(tree)
                if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef))
                and node.body
                and isinstance(node.body[0], ast.Expr)
            }
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and id(node) not in docstrings
                    and _leaks(node.value)
                ):
                    found.append(f"{path.name}:{node.lineno}")
        assert found == []

    @pytest.mark.parametrize("path", USER_DOCS, ids=lambda p: p.name)
    def test_markdown(self, path):
        assert _leaks(path.read_text(encoding="utf-8")) == []


class TestDocsMatchCode:
    def test_power_combination_values(self):
        """Every ``power_combination="..."`` shown in the docs is accepted."""
        shown = set()
        for path in USER_DOCS:
            text = path.read_text(encoding="utf-8")
            shown.update(re.findall(r'power_combination="(\w+)"', text))
        assert shown
        assert shown <= {"min", "product", "weighted_mean"}

    def test_yaml_split_plot_blocks_are_read(self):
        """The CLI ignores a ``split_plot:`` block nested inside ``design:``."""
        yaml = pytest.importorskip("yaml")
        from lattice_doe.cli import _make_design_opts

        checked = 0
        for path in USER_DOCS:
            for block in re.findall(r"```yaml\n(.*?)```", path.read_text(encoding="utf-8"), re.S):
                if re.search(r"^\s*split_plot:", block, re.M):
                    assert _make_design_opts(yaml.safe_load(block)).split_plot is not None, path
                    checked += 1
        assert checked >= 2

    def test_rest_endpoints_are_documented(self):
        pytest.importorskip("fastapi")
        from lattice_doe.api_server.main import create_app

        guide = (ROOT / "docs" / "user-guide.md").read_text(encoding="utf-8")
        missing = [p for p in create_app().openapi()["paths"] if p not in guide]
        assert missing == []
