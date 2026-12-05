"""Download public Urdu corpora (Urdu News Dataset 1M + Urdu Wikipedia dump)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

from tqdm import tqdm

MENDELEY_API_URL = "https://data.mendeley.com/public-api/datasets/834vsxnb99"
URWIKI_URL = "https://dumps.wikimedia.org/urwiki/20261201/urwiki-20261201-pages-articles.xml.bz2"
URWIKI_SHA1 = "5444477fbe38fc31a998ce959cd324c29fec3f26"
URWIKI_SIZE = 490445125
USER_AGENT = "UrduComp/0.1 (CS-272 Academic Research Project; Python urllib)"


def file_digest(path: Path, algorithm: str) -> str:
    """Compute hex digest (sha256 or sha1) of a file streaming in chunks."""
    hasher = hashlib.new(algorithm)
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_with_progress(url: str, dest: Path, expected_size: int | None = None) -> None:
    """Download URL to dest with atomic temp file and tqdm progress."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    existing = tmp_path.stat().st_size if tmp_path.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        if status == 206:
            mode = "ab"
            total_header = resp.headers.get("Content-Length")
            total = existing + int(total_header) if total_header else expected_size
        else:
            mode = "wb"
            existing = 0
            total_header = resp.headers.get("Content-Length")
            total = int(total_header) if total_header else expected_size

        with (
            tmp_path.open(mode) as out,
            tqdm(
                total=total,
                initial=existing,
                unit="B",
                unit_scale=True,
                desc=dest.name,
                file=sys.stdout,
            ) as pbar,
        ):
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
                pbar.update(len(chunk))

    tmp_path.replace(dest)


def fetch_mendeley_metadata() -> dict[str, Any]:
    """Fetch dataset metadata from Mendeley public API."""
    req = urllib.request.Request(MENDELEY_API_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_urdu_news(raw_dir: Path, force: bool = False) -> dict[str, Any]:
    """Download and verify Urdu News Dataset 1M CSV."""
    meta = fetch_mendeley_metadata()
    file_info = meta["files"][0]
    filename = file_info["filename"]
    details = file_info["content_details"]
    expected_sha256 = details["sha256_hash"]
    expected_size = int(details["size"])
    download_url = details["download_url"]
    dest = raw_dir / filename

    if not force and dest.exists() and dest.stat().st_size == expected_size:
        actual = file_digest(dest, "sha256")
        if actual == expected_sha256:
            print(f"[skip] {dest} already verified (SHA-256 {actual[:12]}...)")
            return {
                "name": "Urdu News Dataset 1M",
                "filename": filename,
                "url": "https://data.mendeley.com/datasets/834vsxnb99/4",
                "doi": meta.get("doi", {}).get("id", "10.17632/834vsxnb99.4"),
                "license": meta.get("data_licence", {}).get("short_name", "CC BY 4.0"),
                "size_bytes": expected_size,
                "sha256": expected_sha256,
            }

    print(f"Downloading {filename} ({expected_size / (1024**3):.2f} GiB)...")
    download_with_progress(download_url, dest, expected_size=expected_size)
    actual = file_digest(dest, "sha256")
    if actual != expected_sha256:
        raise RuntimeError(f"SHA-256 mismatch for {dest}: expected {expected_sha256}, got {actual}")
    print(f"[ok] Verified {dest} (SHA-256 {actual})")
    return {
        "name": "Urdu News Dataset 1M",
        "filename": filename,
        "url": "https://data.mendeley.com/datasets/834vsxnb99/4",
        "doi": meta.get("doi", {}).get("id", "10.17632/834vsxnb99.4"),
        "license": meta.get("data_licence", {}).get("short_name", "CC BY 4.0"),
        "size_bytes": expected_size,
        "sha256": expected_sha256,
    }


def download_urwiki(raw_dir: Path, force: bool = False) -> dict[str, Any]:
    """Download and verify pinned Urdu Wikipedia XML dump."""
    filename = "urwiki-20261201-pages-articles.xml.bz2"
    dest = raw_dir / filename

    if not force and dest.exists() and dest.stat().st_size == URWIKI_SIZE:
        actual_sha1 = file_digest(dest, "sha1")
        if actual_sha1 == URWIKI_SHA1:
            actual_sha256 = file_digest(dest, "sha256")
            print(f"[skip] {dest} already verified (SHA-1 {actual_sha1[:12]}...)")
            return {
                "name": "Urdu Wikipedia (urwiki 2026-12-01)",
                "filename": filename,
                "url": URWIKI_URL,
                "doi": "N/A",
                "license": "CC BY-SA 4.0 / GFDL",
                "size_bytes": URWIKI_SIZE,
                "sha1": URWIKI_SHA1,
                "sha256": actual_sha256,
            }

    print(f"Downloading {filename} ({URWIKI_SIZE / (1024**2):.1f} MiB)...")
    download_with_progress(URWIKI_URL, dest, expected_size=URWIKI_SIZE)
    actual_sha1 = file_digest(dest, "sha1")
    if actual_sha1 != URWIKI_SHA1:
        raise RuntimeError(f"SHA-1 mismatch for {dest}: expected {URWIKI_SHA1}, got {actual_sha1}")
    actual_sha256 = file_digest(dest, "sha256")
    print(f"[ok] Verified {dest} (SHA-1 {actual_sha1}, SHA-256 {actual_sha256})")
    return {
        "name": "Urdu Wikipedia (urwiki 2026-12-01)",
        "filename": filename,
        "url": URWIKI_URL,
        "doi": "N/A",
        "license": "CC BY-SA 4.0 / GFDL",
        "size_bytes": URWIKI_SIZE,
        "sha1": URWIKI_SHA1,
        "sha256": actual_sha256,
    }


def write_sources_md(sources: list[dict[str, Any]], out_path: Path) -> None:
    """Record dataset metadata in data/SOURCES.md."""
    lines = [
        "# Corpus Sources",
        "",
        "All text data used in this project comes strictly from public Urdu corpora.",
        "No private personal data is collected or stored.",
        "",
        "| Source | File | URL / DOI | License | Size (Bytes) | Checksum |",
        "|--------|------|-----------|---------|--------------|----------|",
    ]
    for src in sources:
        url_col = src["url"]
        if src.get("doi") and src["doi"] != "N/A":
            url_col = f"{url_col} (DOI: `{src['doi']}`)"
        cksum = f"SHA-256 `{src['sha256']}`"
        if "sha1" in src:
            cksum += f" / SHA-1 `{src['sha1']}`"
        lines.append(
            f"| {src['name']} | `{src['filename']}` | {url_col} | "
            f"{src['license']} | {src['size_bytes']:,} | {cksum} |"
        )
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    """CLI entry point for dataset downloads."""
    parser = argparse.ArgumentParser(description="Download public Urdu corpora.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--sources-md", type=Path, default=Path("data/SOURCES.md"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    sources = [
        download_urwiki(args.raw_dir, force=args.force),
        download_urdu_news(args.raw_dir, force=args.force),
    ]
    write_sources_md(sources, args.sources_md)
    print(f"Wrote {args.sources_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
