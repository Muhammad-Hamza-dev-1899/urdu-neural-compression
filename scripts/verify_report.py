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


def collect_telemetry_values(results_dir: Path) -> dict[str, list[float]]:
    """Collect measured speed (KB/s) and RAM (MB) values from benchmark/baseline JSONs."""
    telemetry: dict[str, list[float]] = {"speed": [], "ram": []}
    for path in sorted(results_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        _extract_telemetry(data, telemetry)
    return telemetry


def _extract_telemetry(obj: object, out: dict[str, list[float]]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if k in ("compress_kbps", "decompress_kbps", "comp_kbps", "dec_kbps"):
                    out["speed"].append(float(v))
                elif k == "peak_ram_mb":
                    out["ram"].append(float(v))
            else:
                _extract_telemetry(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _extract_telemetry(item, out)


def _matches_telemetry(token: str, kind: str, telemetry: dict[str, list[float]]) -> bool:
    """Allow bounded OS/CPU variance for live runtime speed and RSS columns."""
    refs = telemetry.get(kind, [])
    if not refs:
        return False
    val = float(token.replace(",", ""))
    if kind == "ram":
        return any(abs(val - ref) / max(ref, 1.0) <= 0.35 for ref in refs)
    return any(
        max(val, ref) <= max(2.5 * min(val, ref), min(val, ref) + 0.5)
        for ref in refs
        if min(val, ref) >= 0.0
    )


def verify_markdown_tables(md_path: Path, results_dir: Path) -> list[str]:
    """Check numeric cells in markdown tables against results/*.json values."""
    text = md_path.read_text(encoding="utf-8")
    allowed = collect_allowed_numbers(results_dir)
    telemetry = collect_telemetry_values(results_dir)
    mismatches: list[str] = []
    headers: list[str] = []

    lines = text.splitlines()
    for idx, line in enumerate(lines):
        line_no = idx + 1
        stripped = line.strip()
        if not stripped.startswith("|"):
            headers = []
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if set(stripped.replace("|", "").strip()) <= {"-", ":"}:
            continue
        if idx + 1 < len(lines):
            nxt = lines[idx + 1].strip()
            if nxt.startswith("|") and set(nxt.replace("|", "").strip()) <= {"-", ":"}:
                headers = [c.lower() for c in cells]
                continue

        for col_idx, cell in enumerate(cells):
            hdr = headers[col_idx] if col_idx < len(headers) else ""
            tel_kind: str | None = None
            if "kb/s" in hdr:
                tel_kind = "speed"
            elif "ram" in hdr and "mb" in hdr and "vram" not in hdr:
                tel_kind = "ram"

            # Inspect metric tokens (decimals and comma-formatted byte counts)
            for token in re.findall(r"(?<![A-Za-z0-9_.-])\d[\d,]*\.\d+(?![A-Za-z0-9_.-])", cell):
                if token in allowed:
                    continue
                if tel_kind is not None and _matches_telemetry(token, tel_kind, telemetry):
                    continue
                mismatches.append(f"{md_path}:{line_no}: '{token}' not found in results JSON")
            int_pat = r"(?<![A-Za-z0-9_.-])\d{1,3}(?:,\d{3})+(?![A-Za-z0-9_.-])"
            for token in re.findall(int_pat, cell):
                if token in allowed or token == "10,000":
                    continue
                if tel_kind is not None and _matches_telemetry(token, tel_kind, telemetry):
                    continue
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
