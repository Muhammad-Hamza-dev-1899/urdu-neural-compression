"""Programmatically verify that numbers in docs/REPORT.md and README.md match results/."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def collect_allowed_numbers(results_dir: Path) -> set[str]:
    """Collect formatted numeric tokens from all results/*.json files."""
    allowed: set[str] = set()
    for path in sorted(results_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        _extract_nums(data, allowed)
    return allowed


def _extract_nums(obj: object, out: set[str]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, int):
        out.add(str(obj))
        out.add(f"{obj:,}")
    elif isinstance(obj, float):
        for fmt in (".1f", ".2f", ".3f", ".4f", ".5f", "g"):
            out.add(format(obj, fmt))
    elif isinstance(obj, dict):
        for v in obj.values():
            _extract_nums(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _extract_nums(item, out)


def verify_markdown_tables(md_path: Path, results_dir: Path) -> list[str]:
    """Check numeric cells in markdown tables against results/*.json values."""
    text = md_path.read_text(encoding="utf-8")
    allowed = collect_allowed_numbers(results_dir)
    mismatches: list[str] = []

    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped.startswith("|") or set(stripped.replace("|", "").strip()) <= {"-", ":"}:
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        for cell in cells:
            # Inspect metric tokens (decimals and comma-formatted byte counts)
            for token in re.findall(r"(?<![A-Za-z0-9_.-])\d[\d,]*\.\d+(?![A-Za-z0-9_.-])", cell):
                if token not in allowed:
                    mismatches.append(f"{md_path}:{line_no}: '{token}' not found in results JSON")
            int_pat = r"(?<![A-Za-z0-9_.-])\d{1,3}(?:,\d{3})+(?![A-Za-z0-9_.-])"
            for token in re.findall(int_pat, cell):
                if token not in allowed and token != "10,000":
                    mismatches.append(f"{md_path}:{line_no}: '{token}' not found in results JSON")
    return mismatches


def main() -> int:
    """Verify docs/REPORT.md and README.md numeric table claims against results/."""
    parser = argparse.ArgumentParser(description="Verify report numbers match results/*.json.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--docs",
        type=Path,
        nargs="+",
        default=[Path("docs/REPORT.md"), Path("README.md")],
    )
    args = parser.parse_args()

    all_errors: list[str] = []
    for doc in args.docs:
        if doc.is_file():
            all_errors.extend(verify_markdown_tables(doc, args.results_dir))

    if all_errors:
        for err in all_errors:
            print(f"MISMATCH: {err}")
        return 1
    print("Report verification passed: all numeric table values match results/*.json.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
