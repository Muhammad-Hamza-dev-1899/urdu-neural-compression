"""Vocabulary and byte-exact UTF-8/surrogateescape tokenization for UrduComp."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

ESCAPE_ID = 0
EOF_ID = 1
FIRST_CHAR_ID = 2
ESCAPE_TOKEN = "<ESC>"
EOF_TOKEN = "<EOF>"


class Vocab:
    """Character vocabulary with ESCAPE and EOF tokens for lossless byte round-trips.

    Special symbol IDs are fixed:
    - 0: ESCAPE (followed by encoded raw byte length 1..4 and raw bytes)
    - 1: EOF (explicit stream terminator)
    - 2..V-1: learned characters sorted deterministically by descending train frequency
    """

    def __init__(self, chars: list[str]) -> None:
        """Initialize vocabulary from an ordered list of learned characters."""
        seen: set[str] = set()
        unique_chars: list[str] = []
        for ch in chars:
            if ch in (ESCAPE_TOKEN, EOF_TOKEN) or len(ch) != 1:
                raise ValueError(f"Vocabulary character must be a single non-special char: {ch!r}")
            if 0xD800 <= ord(ch) <= 0xDFFF:
                raise ValueError(f"Surrogate codepoint cannot appear in learned vocab: {ch!r}")
            if ch not in seen:
                seen.add(ch)
                unique_chars.append(ch)

        self.chars: list[str] = unique_chars
        self.id_to_token: list[str] = [ESCAPE_TOKEN, EOF_TOKEN, *unique_chars]
        self.char_to_id: dict[str, int] = {
            ch: idx + FIRST_CHAR_ID for idx, ch in enumerate(unique_chars)
        }
        self.id_to_bytes: list[bytes] = [b"", b"", *(ch.encode("utf-8") for ch in unique_chars)]

    @property
    def vocab_size(self) -> int:
        """Return total number of symbols including ESCAPE and EOF."""
        return len(self.id_to_token)

    def sha256(self) -> str:
        """Return deterministic SHA-256 hex digest of the vocabulary ordering."""
        payload = json.dumps(self.chars, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def from_texts(
        cls,
        texts: Iterable[str],
        min_freq: int = 1,
        max_chars: int = 510,
    ) -> Vocab:
        """Build vocabulary strictly from training texts (never from test data)."""
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(text)

        filtered = [
            (ch, freq)
            for ch, freq in counts.items()
            if freq >= min_freq and not (0xD800 <= ord(ch) <= 0xDFFF)
        ]
        # Descending frequency, tie-broken deterministically by Unicode codepoint
        filtered.sort(key=lambda item: (-item[1], ord(item[0])))
        selected = [ch for ch, _freq in filtered[:max_chars]]
        return cls(selected)

    @classmethod
    def from_train_file(
        cls,
        train_path: Path,
        min_freq: int = 10,
        max_chars: int = 510,
        chunk_chars: int = 1_000_000,
    ) -> Vocab:
        """Build vocabulary by streaming a training text file in UTF-8."""
        if "processed/test" in train_path.as_posix():
            raise ValueError("Refusing to build vocabulary from data/processed/test (Gate G4).")
        counts: Counter[str] = Counter()
        with train_path.open("r", encoding="utf-8") as fh:
            while chunk := fh.read(chunk_chars):
                counts.update(chunk)
        filtered = [
            (ch, freq)
            for ch, freq in counts.items()
            if freq >= min_freq and not (0xD800 <= ord(ch) <= 0xDFFF)
        ]
        filtered.sort(key=lambda item: (-item[1], ord(item[0])))
        return cls([ch for ch, _freq in filtered[:max_chars]])

    def save(self, path: Path) -> None:
        """Persist vocabulary to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        obj = {
            "version": 1,
            "escape_id": ESCAPE_ID,
            "eof_id": EOF_ID,
            "vocab_size": self.vocab_size,
            "sha256": self.sha256(),
            "chars": self.chars,
        }
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Vocab:
        """Load vocabulary from JSON."""
        obj = json.loads(path.read_text(encoding="utf-8"))
        vocab = cls(obj["chars"])
        if "sha256" in obj and vocab.sha256() != obj["sha256"]:
            raise ValueError(f"Corrupt vocabulary digest in {path}")
        return vocab

    def iter_encode_events(self, data: bytes) -> Iterator[tuple[int, bytes | None]]:
        """Yield (symbol_id, raw_escape_bytes_or_None) losslessly for arbitrary bytes.

        Uses UTF-8 surrogateescape so invalid UTF-8 bytes map bijectively to surrogate
        characters and round-trip through ESCAPE + raw bytes with identical SHA-256.
        """
        text = data.decode("utf-8", errors="surrogateescape")
        char_to_id = self.char_to_id
        for ch in text:
            sym_id = char_to_id.get(ch)
            if sym_id is not None:
                yield sym_id, None
            else:
                raw_ch = ch.encode("utf-8", errors="surrogateescape")
                yield ESCAPE_ID, raw_ch
        yield EOF_ID, None


def count_chars_lossless(data: bytes) -> int:
    """Count characters consistently using UTF-8 surrogateescape."""
    return len(data.decode("utf-8", errors="surrogateescape"))
