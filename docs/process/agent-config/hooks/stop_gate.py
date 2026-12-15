#!/usr/bin/env python3
"""Stop lifecycle hook blocking completion unless pytest passes and EVAL.md gates/score pass."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

GATE_IDS = ("G1", "G2", "G3", "G4")


def resolve_repo_root(payload: dict[str, Any]) -> Path:
    """Resolve repository root from payload workspacePaths/cwd or script location."""
    for candidate in list(payload.get("workspacePaths") or []) + [payload.get("cwd")]:
        if candidate:
            path = Path(candidate).resolve()
            if (path / ".git").exists() or (path / ".agents").exists():
                return path
    return Path(__file__).resolve().parents[2]


def find_pytest_cmd(repo_root: Path) -> list[str] | None:
    """Locate pytest executable in project venvs, PATH, or current Python environment."""
    candidates = [
        repo_root / ".venv" / "bin" / "pytest",
        repo_root / "venv" / "bin" / "pytest",
    ]
    for cand in candidates:
        if cand.is_file():
            return [str(cand)]
    which_pytest = shutil.which("pytest")
    if which_pytest:
        return [which_pytest]
    probe = subprocess.run(
        [sys.executable, "-m", "pytest", "--version"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if probe.returncode == 0:
        return [sys.executable, "-m", "pytest"]
    return None


def select_latest_eval_section(text: str) -> str:
    """Return the latest markdown section in EVAL.md containing G1-G4 gate rows."""
    sections = re.split(r"(?m)(?=^#{1,3}\s+)", text)
    gate_sections = [
        sec
        for sec in sections
        if any(re.search(rf"(?:^|\|)\s*{gid}\s*(?:\||:)", sec, re.MULTILINE) for gid in GATE_IDS)
    ]
    if gate_sections:
        return gate_sections[-1]
    return text


def _parse_gate_line(section: str, gid: str) -> str | None:
    """Find the most authoritative line/row for gate gid in section."""
    structured = [
        line
        for line in section.splitlines()
        if re.match(rf"^\s*(?:\|\s*|[-*]\s*)?\*{0,2}{gid}\*{0,2}\s*(?:\||:|-|\s+PASS\b|\s+FAIL\b)", line, re.IGNORECASE)
    ]
    if structured:
        return structured[-1]
    fallback = [
        line
        for line in section.splitlines()
        if re.search(rf"\b{gid}\b", line)
    ]
    return fallback[-1] if fallback else None


def _extract_score(section: str) -> float | None:
    """Extract achieved total score out of 100 from the latest evaluation section."""
    candidate_lines = [
        line
        for line in section.splitlines()
        if not re.search(r"(?:DONE\s*=|>=|≥|\btarget\b|\bthreshold\b|\brequired\b)", line, re.IGNORECASE)
    ]
    filtered_text = "\n".join(candidate_lines)

    # 1. Explicit Total / Score lines like "Total Score: 95/100", "Total: **92/100**", "Score: 94"
    explicit_patterns = [
        r"(?im)^\s*(?:[-*#>]+\s*)?\*{0,2}(?:total|weighted|overall|final)\s*(?:score)?\*{0,2}\s*[:=]\s*\*{0,2}(\d+(?:\.\d+)?)(?:\s*/\s*100)?\*{0,2}",
        r"(?im)^\s*(?:[-*#>]+\s*)?\*{0,2}score\*{0,2}\s*[:=]\s*\*{0,2}(\d+(?:\.\d+)?)(?:\s*/\s*100)?\*{0,2}",
        r"(?im)^\s*\|\s*\*{0,2}(?:total(?:\s+score)?|weighted\s+(?:total|score)|overall\s+score)\*{0,2}\s*\|[^\n]*?\*{0,2}(\d+(?:\.\d+)?)\s*/\s*100\*{0,2}",
    ]
    for pat in explicit_patterns:
        found = re.findall(pat, filtered_text)
        if found:
            return float(found[-1])

    # 2. Total table row with plain numeric cell (e.g. "| **Total** | | 95 | 100 |")
    for line in candidate_lines:
        if re.match(r"^\s*\|\s*\*{0,2}(?:total(?:\s+score)?|weighted\s+(?:total|score))\*{0,2}\s*\|", line, re.IGNORECASE):
            cells = [c.strip().strip("*") for c in line.strip().strip("|").split("|")]
            nums = []
            for cell in cells[1:]:
                m = re.match(r"^(\d+(?:\.\d+)?)(?:\s*/\s*100)?$", cell)
                if m:
                    nums.append(float(m.group(1)))
            if nums:
                return nums[0]

    # 3. Sum individual criterion rows 1..9 if present
    criterion_scores: dict[str, float] = {}
    for line in candidate_lines:
        m = re.match(r"^\s*\|\s*\*{0,2}([1-9])\*{0,2}\s*\|", line)
        if m:
            cid = m.group(1)
            cells = [c.strip().strip("*") for c in line.strip().strip("|").split("|")]
            for cell in cells[2:]:
                sm = re.match(r"^(\d+(?:\.\d+)?)(?:\s*/\s*\d+(?:\.\d+)?)?$", cell)
                if sm:
                    criterion_scores[cid] = float(sm.group(1))
                    break
    if len(criterion_scores) == 9:
        return sum(criterion_scores.values())

    # 4. Last-resort standalone XX/100 on non-threshold lines
    standalone = re.findall(r"(?im)\b(\d+(?:\.\d+)?)\s*/\s*100\b", filtered_text)
    if standalone:
        return float(standalone[-1])

    return None


def check_eval_md(eval_path: Path) -> list[str]:
    """Verify EVAL.md exists, all 4 GATES are PASS, and score >= 90."""
    if not eval_path.is_file():
        return ["EVAL.md does not exist yet."]

    try:
        text = eval_path.read_text(encoding="utf-8")
    except OSError as exc:
        return [f"Could not read EVAL.md: {exc}"]

    section = select_latest_eval_section(text)
    errors: list[str] = []

    for gid in GATE_IDS:
        line = _parse_gate_line(section, gid)
        if not line:
            errors.append(f"Gate {gid} not found in latest EVAL.md section.")
            continue
        has_pass = bool(re.search(r"\bPASS\b", line, re.IGNORECASE))
        has_fail = bool(
            re.search(r"\b(?:FAIL|PENDING|TODO|WIP|SKIP(?:PED)?)\b", line, re.IGNORECASE)
        )
        if not has_pass or has_fail:
            errors.append(f"Gate {gid} is not PASS in EVAL.md ({line.strip()}).")

    score = _extract_score(section)
    if score is None:
        errors.append("Could not parse numeric score (out of 100) in latest EVAL.md section.")
    elif score < 90.0:
        errors.append(f"EVAL.md score is {score:g}/100 (requires >= 90).")

    return errors


def check_pytest(repo_root: Path) -> list[str]:
    """Run pytest and return error descriptions if tests fail or are absent."""
    pytest_cmd = find_pytest_cmd(repo_root)
    if not pytest_cmd:
        return ["pytest is not installed in .venv or PATH."]

    try:
        proc = subprocess.run(
            [*pytest_cmd, "-q"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ["pytest timed out after 120s."]

    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-15:])
        return [f"pytest failed (exit code {proc.returncode}):\n{tail}"]
    return []


def main() -> int:
    """Evaluate Stop hook gate conditions and allow or continue."""
    raw = sys.stdin.read().strip()
    payload: dict[str, Any] = {}
    if raw:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {}

    termination_reason = str(payload.get("terminationReason") or "")
    if termination_reason and termination_reason != "NO_TOOL_CALL":
        print("{}")
        return 0

    # Allow pausing cleanly when background tasks (e.g. GPU training) are active
    if payload.get("fullyIdle") is False:
        print("{}")
        return 0

    repo_root = resolve_repo_root(payload)
    last_user_input = str(payload.get("lastUserInput") or "")

    # Allow completing initial customization setup before M0 initializes the repo
    if (
        "/agy-customizations" in last_user_input
        and not (repo_root / "EVAL.md").exists()
        and not (repo_root / "urducomp").exists()
    ):
        print("{}")
        return 0

    reasons: list[str] = []
    reasons.extend(check_eval_md(repo_root / "EVAL.md"))
    reasons.extend(check_pytest(repo_root))

    if reasons:
        print(
            json.dumps(
                {
                    "decision": "continue",
                    "reason": (
                        "Stop hook blocked finishing because release criteria are not met:\n- "
                        + "\n- ".join(reasons)
                    ),
                }
            )
        )
        return 0

    print("{}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
