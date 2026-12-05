"""Tests for corpus cleaning helpers and edge-case dataset integrity."""

from __future__ import annotations

from pathlib import Path

from scripts.make_edge_cases import generate_edge_cases
from scripts.prepare_data import (
    clean_common_text,
    clean_wikitext,
    take_docs_up_to_bytes,
    urdu_script_ratio,
)


def test_clean_wikitext_strips_markup_keeps_urdu() -> None:
    """MediaWiki markup should be stripped while preserving Urdu prose."""
    raw = (
        "<!-- comment -->\n"
        "{{Infobox|name=test}}\n"
        "== تاریخ ==\n"
        "[[پاکستان|پاکستان]] ایک خوبصورت ملک ہے۔<ref>citation</ref>\n"
        "[[Category:ممالک]]\n"
        "مزید معلومات [https://example.com ویب سائٹ] پر دیکھیں۔\n\n\n"
    )
    cleaned = clean_wikitext(raw)
    assert "comment" not in cleaned
    assert "Infobox" not in cleaned
    assert "citation" not in cleaned
    assert "Category" not in cleaned
    assert "https://" not in cleaned
    assert "پاکستان ایک خوبصورت ملک ہے۔" in cleaned
    assert "تاریخ" in cleaned


def test_clean_common_text_preserves_zwnj_and_diacritics() -> None:
    """Cleaning must preserve ZWNJ, araab diacritics, and authentic Urdu characters."""
    raw = "خوش\u200cآمدید <b>اردو</b> مُحَمَّدٌ &amp; 2026\r\n\r\n   "
    cleaned = clean_common_text(raw)
    assert "\u200c" in cleaned
    assert "\u064f" in cleaned
    assert "<b>" not in cleaned
    assert "& 2026" in cleaned


def test_urdu_script_ratio_distinguishes_urdu_from_english() -> None:
    """Urdu text yields high script ratio; pure English yields 0."""
    assert urdu_script_ratio("پاکستان زندہ باد اردو ادب") > 0.9
    assert urdu_script_ratio("Pure English text 12345") == 0.0
    assert urdu_script_ratio("   \n\t ") == 0.0


def test_take_docs_up_to_bytes_respects_document_boundaries() -> None:
    """Document splitter must never split mid-document."""
    docs = ["Doc1 " + ("ا" * 100), "Doc2 " + ("ب" * 100), "Doc3 " + ("ج" * 100)]
    selected, next_idx, n_bytes = take_docs_up_to_bytes(docs, 0, target_bytes=220)
    assert selected == [docs[0], docs[1]]
    assert next_idx == 2
    assert n_bytes >= 220


def test_edge_cases_exist_and_cover_required_categories(tmp_path: Path) -> None:
    """Edge case generator creates all 11 required categories cleanly."""
    paths = generate_edge_cases(tmp_path)
    names = {p.name for p in paths}
    expected = {
        "01_empty.bin",
        "02_one_byte.bin",
        "03_pure_english.txt",
        "04_mixed_urdu_english.txt",
        "05_urdu_western_digits.txt",
        "06_diacritics_araab.txt",
        "07_zwnj_zwj.txt",
        "08_emoji.txt",
        "09_unseen_chars.txt",
        "10_invalid_utf8.bin",
        "11_repeated_char.txt",
    }
    assert expected == names
    assert (tmp_path / "01_empty.bin").read_bytes() == b""
    assert len((tmp_path / "02_one_byte.bin").read_bytes()) == 1
    # Ensure invalid UTF-8 file truly fails strict UTF-8 decode
    invalid = (tmp_path / "10_invalid_utf8.bin").read_bytes()
    try:
        invalid.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        pass
    else:
        raise AssertionError("10_invalid_utf8.bin must contain invalid UTF-8 bytes")
