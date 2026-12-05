"""Clean, deduplicate, and document-split Urdu corpora into train/val/test."""

from __future__ import annotations

import argparse
import bz2
import csv
import hashlib
import html
import json
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

# Urdu / Arabic script block coverage for document quality filtering
URDU_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
REF_BLOCK_RE = re.compile(
    r"<(?:ref|gallery|math|code|pre|source|syntaxhighlight|timeline|score)\b[^>]*>.*?</\s*(?:ref|gallery|math|code|pre|source|syntaxhighlight|timeline|score)>",
    re.DOTALL | re.IGNORECASE,
)
HTML_TAG_RE = re.compile(r"<[^>]+>")
WIKI_TABLE_RE = re.compile(r"\{\|.*?\|\}", re.DOTALL)
TEMPLATE_INNER_RE = re.compile(r"\{\{[^{}]*\}\}")
SPECIAL_LINK_RE = re.compile(
    r"\[\[(?:File|Image|Media|Category|زمرہ|تصویر|ملف|میڈیا|فائل|Special|Help|Wikipedia|ویکیپیڈیا):[^\]]*\]\]",
    re.IGNORECASE,
)
PIPE_LINK_RE = re.compile(r"\[\[[^\]|]+\|([^\]]+)\]\]")
SIMPLE_LINK_RE = re.compile(r"\[\[([^\]]+)\]\]")
EXT_LINK_LABELED_RE = re.compile(r"\[https?://[^\s\]]+\s+([^\]]+)\]")
EXT_LINK_BARE_RE = re.compile(r"\[https?://[^\]]+\]")
BARE_URL_RE = re.compile(r"https?://\S+")
HEADING_RE = re.compile(r"^=+\s*(.*?)\s*=+$", re.MULTILINE)
BULLET_RE = re.compile(r"^[*#:;]+\s*", re.MULTILINE)
MULTI_SPACE_RE = re.compile(r"[ \t\u00a0]+")


def urdu_script_ratio(text: str) -> float:
    """Return fraction of non-whitespace characters belonging to Urdu/Arabic Unicode blocks."""
    non_ws = sum(1 for ch in text if not ch.isspace())
    if non_ws == 0:
        return 0.0
    urdu_count = len(URDU_CHAR_RE.findall(text))
    return urdu_count / non_ws


def clean_common_text(raw_text: str) -> str:
    """Clean markup, control characters, and blank lines without destructive Unicode folding."""
    text = html.unescape(raw_text)
    text = HTML_COMMENT_RE.sub(" ", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = BARE_URL_RE.sub(" ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\ufeff", "").replace("\x00", "")

    cleaned_lines: list[str] = []
    for line in text.splitlines():
        line = MULTI_SPACE_RE.sub(" ", line).strip()
        if line:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def clean_wikitext(raw_wiki: str) -> str:
    """Strip MediaWiki markup and return clean plain-text paragraphs."""
    text = HTML_COMMENT_RE.sub(" ", raw_wiki)
    text = REF_BLOCK_RE.sub(" ", text)
    text = WIKI_TABLE_RE.sub(" ", text)
    for _ in range(6):
        updated = TEMPLATE_INNER_RE.sub(" ", text)
        if updated == text:
            break
        text = updated
    text = SPECIAL_LINK_RE.sub(" ", text)
    text = PIPE_LINK_RE.sub(r"\1", text)
    text = SIMPLE_LINK_RE.sub(r"\1", text)
    text = EXT_LINK_LABELED_RE.sub(r"\1", text)
    text = EXT_LINK_BARE_RE.sub(" ", text)
    text = text.replace("'''", "").replace("''", "")
    text = HEADING_RE.sub(r"\1", text)
    text = BULLET_RE.sub("", text)
    return clean_common_text(text)


def extract_urwiki_docs(
    bz2_path: Path,
    seen_hashes: set[bytes],
    min_chars: int = 200,
    min_urdu_ratio: float = 0.55,
) -> list[str]:
    """Stream-parse urwiki XML dump and return deduplicated Urdu article texts."""
    docs: list[str] = []
    with bz2.open(bz2_path, "rb") as stream:
        context = ET.iterparse(stream, events=("end",))
        for _event, elem in context:
            tag = elem.tag.rsplit("}", 1)[-1]
            if tag != "page":
                continue

            ns_elem = elem.find("./{*}ns")
            redirect_elem = elem.find("./{*}redirect")
            text_elem = elem.find("./{*}revision/{*}text")

            if (
                ns_elem is not None
                and ns_elem.text == "0"
                and redirect_elem is None
                and text_elem is not None
                and text_elem.text
            ):
                cleaned = clean_wikitext(text_elem.text)
                if len(cleaned) >= min_chars and urdu_script_ratio(cleaned) >= min_urdu_ratio:
                    digest = hashlib.sha256(cleaned.encode("utf-8")).digest()
                    if digest not in seen_hashes:
                        seen_hashes.add(digest)
                        docs.append(cleaned)
            elem.clear()
    return docs


def extract_urdu_news_docs(
    csv_path: Path,
    seen_hashes: set[bytes],
    min_chars: int = 120,
    min_urdu_ratio: float = 0.55,
    max_total_bytes: int = 150_000_000,
    keep_fraction: float = 0.16,
) -> list[str]:
    """Stream-read Urdu News 1M CSV and sample deduplicated docs uniformly by hash."""
    csv.field_size_limit(10_000_000)
    docs: list[str] = []
    collected_bytes = 0
    threshold = int(keep_fraction * (1 << 32))

    with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            headline = clean_common_text(row.get("Headline") or "")
            body = clean_common_text(row.get("News Text") or "")
            if headline and body:
                doc = f"{headline}\n{body}"
            else:
                doc = headline or body

            if len(doc) < min_chars or urdu_script_ratio(doc) < min_urdu_ratio:
                continue

            encoded = doc.encode("utf-8")
            digest = hashlib.sha256(encoded).digest()
            # Deterministic uniform hash sampling across all CSV rows/categories
            if int.from_bytes(digest[:4], "big") >= threshold:
                continue
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            docs.append(doc)
            collected_bytes += len(encoded) + 2
            if collected_bytes >= max_total_bytes:
                break
    return docs


def take_docs_up_to_bytes(
    docs: list[str], start_idx: int, target_bytes: int
) -> tuple[list[str], int, int]:
    """Select whole documents starting at start_idx until reaching target_bytes."""
    selected: list[str] = []
    total_bytes = 0
    idx = start_idx
    n = len(docs)
    while idx < n and total_bytes < target_bytes:
        doc = docs[idx]
        doc_bytes = len((doc + "\n\n").encode("utf-8"))
        selected.append(doc)
        total_bytes += doc_bytes
        idx += 1
    return selected, idx, total_bytes


def write_doc_file(path: Path, docs: list[str]) -> tuple[int, int]:
    """Write documents separated by double newlines and return (bytes, chars)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n\n".join(docs) + ("\n" if docs else "")
    raw = text.encode("utf-8")
    path.write_bytes(raw)
    return len(raw), len(text)


def main() -> int:
    """Build train/val/test document splits and freeze data/SPLITS.sha256."""
    parser = argparse.ArgumentParser(description="Clean and split Urdu corpora by document.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--splits-sha", type=Path, default=Path("data/SPLITS.sha256"))
    parser.add_argument("--stats-out", type=Path, default=Path("results/data_stats.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-news-mb", type=int, default=120)
    parser.add_argument("--train-wiki-mb", type=int, default=60)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help="Regenerate splits without overwriting data/SPLITS.sha256 and verify hashes match.",
    )
    args = parser.parse_args()

    if args.splits_sha.exists() and not args.force and not args.verify_existing:
        raise RuntimeError(
            f"{args.splits_sha} already exists (frozen Gate G4). Pass --force only intentionally."
        )

    urwiki_path = args.raw_dir / "urwiki-20261201-pages-articles.xml.bz2"
    news_path = args.raw_dir / "urdu-news-dataset-1M.csv"
    if not urwiki_path.is_file() or not news_path.is_file():
        raise FileNotFoundError("Raw datasets missing; run scripts/download_data.py first.")

    seen_hashes: set[bytes] = set()
    print("Extracting Urdu Wikipedia articles...")
    wiki_docs = extract_urwiki_docs(urwiki_path, seen_hashes)
    print(f"Extracted {len(wiki_docs):,d} unique Urdu Wikipedia documents.")

    # Cap raw news extraction slightly above train + val + test budget for speed & determinism
    news_budget_bytes = (args.train_news_mb + 15) * 1_000_000
    print(f"Extracting up to {news_budget_bytes / 1e6:.0f} MB of Urdu News 1M articles...")
    news_docs = extract_urdu_news_docs(news_path, seen_hashes, max_total_bytes=news_budget_bytes)
    print(f"Extracted {len(news_docs):,d} unique Urdu News documents.")

    random.Random(args.seed).shuffle(news_docs)
    random.Random(args.seed + 1).shuffle(wiki_docs)

    # Disjoint document slices: test -> val -> train
    test_news_1, n_idx, _ = take_docs_up_to_bytes(news_docs, 0, 1_250_000)
    test_news_2, n_idx, _ = take_docs_up_to_bytes(news_docs, n_idx, 2_000_000)
    val_news, n_idx, _ = take_docs_up_to_bytes(news_docs, n_idx, 2_000_000)
    train_news, n_idx, _ = take_docs_up_to_bytes(news_docs, n_idx, args.train_news_mb * 1_000_000)

    test_wiki_1, w_idx, _ = take_docs_up_to_bytes(wiki_docs, 0, 1_250_000)
    val_wiki, w_idx, _ = take_docs_up_to_bytes(wiki_docs, w_idx, 1_250_000)
    train_wiki, w_idx, _ = take_docs_up_to_bytes(wiki_docs, w_idx, args.train_wiki_mb * 1_000_000)

    train_dir = args.out_dir / "train"
    val_dir = args.out_dir / "val"
    test_dir = args.out_dir / "test"

    split_files: list[tuple[Path, list[str]]] = [
        (test_dir / "test_news_1.txt", test_news_1),
        (test_dir / "test_news_2.txt", test_news_2),
        (test_dir / "test_wiki_1.txt", test_wiki_1),
        (test_dir / "test_combined.txt", test_news_1 + test_news_2 + test_wiki_1),
        (val_dir / "val_news.txt", val_news),
        (val_dir / "val_wiki.txt", val_wiki),
        (val_dir / "val_combined.txt", val_news + val_wiki),
        (train_dir / "train_news.txt", train_news),
        (train_dir / "train_wiki.txt", train_wiki),
    ]

    train_combined = train_news + train_wiki
    random.Random(args.seed + 2).shuffle(train_combined)
    split_files.append((train_dir / "train_combined.txt", train_combined))

    stats: dict[str, Any] = {"seed": args.seed, "files": {}}
    sha_lines: list[str] = []

    for out_path, docs in split_files:
        n_bytes, n_chars = write_doc_file(out_path, docs)
        digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
        rel_path = out_path.as_posix()
        sha_lines.append(f"{digest}  {rel_path}")
        stats["files"][rel_path] = {
            "docs": len(docs),
            "bytes": n_bytes,
            "chars": n_chars,
            "sha256": digest,
        }
        print(
            f"Wrote {rel_path:40s} | {len(docs):6,d} docs | "
            f"{n_bytes / 1e6:6.2f} MB | {n_chars:,d} chars"
        )

    # Record train-only unique character count (never reading test for vocabulary!)
    train_chars = set((train_dir / "train_combined.txt").read_text(encoding="utf-8"))
    stats["train_unique_chars"] = len(train_chars)

    if args.verify_existing and args.splits_sha.exists():
        expected = sorted(args.splits_sha.read_text(encoding="utf-8").splitlines())
        actual = sorted(sha_lines)
        if expected != actual:
            raise RuntimeError("Regenerated splits do not match frozen data/SPLITS.sha256!")
        print(f"Verified regenerated splits match frozen {args.splits_sha}")
    else:
        args.splits_sha.write_text("\n".join(sorted(sha_lines)) + "\n", encoding="utf-8")
    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    args.stats_out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.splits_sha} and {args.stats_out} (train unique chars: {len(train_chars)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
