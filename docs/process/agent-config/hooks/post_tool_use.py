#!/usr/bin/env python3
"""PostToolUse lifecycle hook running ruff check on edited Python files."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def resolve_repo_root(payload: dict[str, Any]) -> Path:
    """Resolve repository root from payload workspacePaths/cwd or script location."""
    for candidate in list(payload.get("workspacePaths") or []) + [payload.get("cwd")]:
        if candidate:
            path = Path(candidate).resolve()
            if (path / ".git").exists() or (path / ".agents").exists():
                return path
    return Path(__file__).resolve().parents[2]


def find_ruff_cmd(repo_root: Path) -> list[str] | None:
    """Locate ruff executable in project venvs, PATH, or current Python environment."""
    candidates = [
        repo_root / ".venv" / "bin" / "ruff",
        repo_root / "venv" / "bin" / "ruff",
    ]
    for cand in candidates:
        if cand.is_file():
            return [str(cand)]
    which_ruff = shutil.which("ruff")
    if which_ruff:
        return [which_ruff]
    probe = subprocess.run(
        [sys.executable, "-m", "ruff", "--version"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if probe.returncode == 0:
        return [sys.executable, "-m", "ruff"]
    return None


def main() -> int:
    """Run ruff check on newly written/edited .py files and report failures."""
    raw = sys.stdin.read().strip()
    if not raw:
        print("{}")
        return 0

    try:
        payload: dict[str, Any] = json.loads(raw)
    except json.JSONDecodeError:
        print("{}")
        return 0

    if payload.get("error"):
        print("{}")
        return 0

    repo_root = resolve_repo_root(payload)
    base_dir = Path(payload.get("cwd") or repo_root).resolve()
    tool_call = payload.get("toolCall") or {}
    args = tool_call.get("args") or {}

    raw_path = str(
        args.get("Path")
        or args.get("TargetFile")
        or args.get("file_path")
        or args.get("path")
        or ""
    )
    if not raw_path:
        print("{}")
        return 0

    target = Path(raw_path)
    if not target.is_absolute():
        target = base_dir / target
    target = target.resolve(strict=False)

    if target.suffix != ".py" or not target.is_file():
        print("{}")
        return 0

    ruff_cmd = find_ruff_cmd(repo_root)
    if not ruff_cmd:
        print("{}")
        return 0

    try:
        proc = subprocess.run(
            [*ruff_cmd, "check", str(target)],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except subprocess.TimeoutExpired:
        print("{}")
        return 0

    if proc.returncode == 0:
        print("{}")
        return 0

    combined = (proc.stdout + "\n" + proc.stderr).strip()
    try:
        rel_display = str(target.relative_to(repo_root))
    except ValueError:
        rel_display = str(target)

    print(
        json.dumps(
            {
                "overwriteResult": (
                    f"Updated {rel_display}, but `ruff check` reported lint issues:\n"
                    f"{combined}\n"
                    "Fix these ruff issues before continuing."
                )
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
