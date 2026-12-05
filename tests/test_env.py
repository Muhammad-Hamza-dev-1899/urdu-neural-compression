"""Environment and invariant smoke tests for UrduComp."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


def test_python_version() -> None:
    """Ensure Python version meets project minimum."""
    assert sys.version_info >= (3, 11)


def test_core_dependencies_importable() -> None:
    """Verify core numerical, ML, plotting, and testing dependencies load."""
    for mod in ("numpy", "torch", "matplotlib", "tqdm", "hypothesis"):
        assert importlib.import_module(mod) is not None


def test_urducomp_package_importable() -> None:
    """Verify urducomp package imports cleanly."""
    import urducomp

    assert urducomp.__version__ == "0.1.0"


def test_workspace_layout_exists() -> None:
    """Verify required top-level project directories exist."""
    root = Path(__file__).resolve().parents[1]
    for rel in ("urducomp", "scripts", "tests", "data", "models", "results", "docs"):
        assert (root / rel).is_dir(), f"Missing directory: {rel}"
