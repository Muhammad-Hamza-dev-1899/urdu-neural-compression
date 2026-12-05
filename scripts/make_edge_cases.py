"""Generate byte-exact edge-case test files under data/edge_cases/."""

from __future__ import annotations

import argparse
from pathlib import Path


def generate_edge_cases(out_dir: Path) -> list[Path]:
    """Create all 11 required edge-case files and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, bytes] = {
        "01_empty.bin": b"",
        "02_one_byte.bin": b"\x41",
        "03_pure_english.txt": (
            b"Lossless data compression turns statistical predictability into fewer bits.\n"
            b"Information theory links cross-entropy directly to expected code length.\n"
        ),
        "04_mixed_urdu_english.txt": (
            "آج کل AI اور Machine Learning کے ذریعے Urdu NLP میں کافی ترقی ہو رہی ہے۔\n"
            "HTTP/2 اور UTF-8 encoding میں bidirectional text شامل ہوتا ہے!\n"
        ).encode(),
        "05_urdu_western_digits.txt": (
            "سال 2026 میں پاکستان کی آبادی 240,500,000 سے زائد اور بجٹ $12.5 بلین رہا۔\n"
            "مقامی اعداد ۱۲۳۴۵۶۷۸۹۰ اور مغربی اعداد 0123456789 دونوں شامل ہیں۔\n"
        ).encode(),
        "06_diacritics_araab.txt": (
            "مُحَمَّدٌ رَّسُولُ اللّٰهِ صَلَّى اللّٰهُ عَلَيْهِ وَسَلَّمَ۔\n"
            "اَلسَّلَامُ عَلَيْكُمْ وَرَحْمَةُ اللّٰهِ وَبَرَكَاتُهُ، بِسْمِ اللّٰهِ الرَّحْمٰنِ الرَّحِيْمِ۔\n"
        ).encode(),
        "07_zwnj_zwj.txt": (
            "خوش\u200cآمدید، می\u200cخواهم، کتاب\u200cخانه، بے\u200cنظیر، اور \u200dجوڑنے والا۔\n"
            "خاندان: \U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466 اور اردو۔\n"
        ).encode(),
        "08_emoji.txt": (
            "پاکستان زندہ باد 🇵🇰✨📚🚀😊❤️🎉🔥\nAI Compression Lab 🧠💾🔐⚡🌍\n"
        ).encode(),
        "09_unseen_chars.txt": (
            "Unseen rare blocks: "
            "\U00010300\U00010301\U00010302"  # Old Italic
            "\U00010400\U00010401\U00010402"  # Deseret
            "\u16a0\u16a2\u16a6\u16b1"  # Runic
            "\u13a0\u13a1\u13a2\u13a3"  # Cherokee
            "\U00010000\U00010001"  # Linear B
            "\u2c00\u2c01\u2c02\U00010330\U00010331"  # Glagolitic & Gothic
            "\n"
        ).encode("utf-8"),
        "10_invalid_utf8.bin": (
            b"Valid prefix \xd8\xa7\xd8\xb1\xd8\xaf\xd9\x88 "
            b"\xff\xfe\xfd\x80\x81\x00"  # Invalid high bytes + NUL
            b"\xc0\xaf"  # Overlong slash
            b"\xe0\xa0"  # Truncated 3-byte sequence
            b"\xed\xa0\x80"  # UTF-16 surrogate encoded in UTF-8
            b"\xf4\x90\x80\x80"  # Out-of-range codepoint
            b" Valid suffix \xd9\xbe\xd8\xa7\xda\xa9\xd8\xb3\xd8\xaa\xd8\xa7\xd9\x86\n"
        ),
        "11_repeated_char.txt": ("ا" * 10_000 + "\n").encode("utf-8"),
    }

    written: list[Path] = []
    for name, data in files.items():
        path = out_dir / name
        path.write_bytes(data)
        written.append(path)
    return written


def main() -> int:
    """CLI entry point for edge-case file generation."""
    parser = argparse.ArgumentParser(description="Generate edge-case files for UrduComp.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/edge_cases"))
    args = parser.parse_args()

    paths = generate_edge_cases(args.out_dir)
    for path in paths:
        print(f"Created {path} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
