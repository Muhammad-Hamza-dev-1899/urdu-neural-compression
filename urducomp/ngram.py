"""Adaptive (and optionally primed) order-k Witten-Bell / PPM-style n-gram predictor."""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from urducomp.coder import MAX_TOTAL, quantize_probs
from urducomp.vocab import Vocab

_PRIMED_MAGIC = b"UCNG"
_PRIMED_VERSION = 1


class WittenBellNgramModel:
    """Adaptive order-k character language model with PPM-style Witten-Bell smoothing.

    Supports orders k = 0..6, backing off recursively to lower context orders and
    finally to an order -1 uniform distribution over unseen symbols.
    """

    def __init__(
        self,
        vocab_size: int,
        order: int = 5,
        exclusion: bool = True,
        update_exclusion: bool = True,
        discount: float = 0.5,
    ) -> None:
        """Initialize an empty adaptive Witten-Bell / PPM-style n-gram model."""
        if not (0 <= order <= 6):
            raise ValueError(f"N-gram order must be in 0..6, got {order}")
        if not (2 <= vocab_size <= MAX_TOTAL):
            raise ValueError(f"vocab_size must be in 2..{MAX_TOTAL}, got {vocab_size}")
        if not (0.0 <= discount < 1.0):
            raise ValueError(f"discount must be in [0.0, 1.0), got {discount}")

        self.vocab_size = vocab_size
        self.order = order
        self.exclusion = exclusion
        self.update_exclusion = update_exclusion
        self.discount = float(discount)

        self._bits = max(1, (vocab_size - 1).bit_length())
        self._order0_counts = [0] * vocab_size
        self._order0_seen: list[int] = []
        self._order0_total = 0
        self._order0_unique = 0
        # tables[d] maps packed d-gram integer key -> [total_count, {sym_id: count}]
        self._tables: list[dict[int, list[Any]]] = [{} for _ in range(order + 1)]
        self._history: list[int] = []

    def config_dict(self) -> dict[str, Any]:
        """Return deterministic configuration dictionary for container model hashing."""
        return {
            "vocab_size": self.vocab_size,
            "order": self.order,
            "exclusion": self.exclusion,
            "update_exclusion": self.update_exclusion,
            "discount": self.discount,
        }

    def reset_history(self) -> None:
        """Clear rolling symbol history without erasing learned statistics."""
        self._history.clear()

    def clone(self) -> WittenBellNgramModel:
        """Return an independent deep copy of model counts with empty rolling history."""
        cloned = WittenBellNgramModel(
            vocab_size=self.vocab_size,
            order=self.order,
            exclusion=self.exclusion,
            update_exclusion=self.update_exclusion,
            discount=self.discount,
        )
        cloned._order0_counts = self._order0_counts.copy()
        cloned._order0_seen = self._order0_seen.copy()
        cloned._order0_total = self._order0_total
        cloned._order0_unique = self._order0_unique
        for d in range(1, self.order + 1):
            cloned._tables[d] = {
                k: [entry[0], entry[1].copy()] for k, entry in self._tables[d].items()
            }
        return cloned

    def get_freqs(self, context: Sequence[int]) -> np.ndarray:
        """Predict deterministic quantized integer frequencies given preceding context IDs."""
        max_d = min(self.order, len(context))
        keys: list[int] = []
        if max_d > 0:
            key = 0
            shift = 0
            bits = self._bits
            for d in range(1, max_d + 1):
                key |= int(context[-d]) << shift
                shift += bits
                keys.append(key)

        if self.exclusion:
            probs = self._probs_with_exclusion(keys, max_d)
        else:
            probs = self._probs_interpolated(keys, max_d)

        return quantize_probs(probs, MAX_TOTAL)

    def _probs_with_exclusion(self, keys: list[int], max_d: int) -> np.ndarray:
        """Compute PPM-style Witten-Bell / PPM-D probabilities with symbol exclusion."""
        v = self.vocab_size
        seen_syms: list[int] = []
        seen_probs: list[float] = []
        excluded = bytearray(v)
        remaining_mass = 1.0
        disc = self.discount

        for d in range(max_d, 0, -1):
            entry = self._tables[d].get(keys[d - 1])
            if entry is None:
                continue
            counts_d: dict[int, int] = entry[1]
            active = [(sym, cnt) for sym, cnt in counts_d.items() if not excluded[sym]]
            if not active:
                continue
            n_eff = sum(cnt for _sym, cnt in active)
            t_eff = len(active)
            if disc > 0.0:
                denom = float(n_eff)
                esc_mass = (disc * t_eff) / denom
                scale = remaining_mass / denom
                for sym, cnt in active:
                    seen_syms.append(sym)
                    seen_probs.append((cnt - disc) * scale)
                    excluded[sym] = 1
            else:
                denom = float(n_eff + t_eff)
                esc_mass = float(t_eff) / denom
                scale = remaining_mass / denom
                for sym, cnt in active:
                    seen_syms.append(sym)
                    seen_probs.append(cnt * scale)
                    excluded[sym] = 1
            remaining_mass *= esc_mass

        if self._order0_total > 0:
            o0_counts = self._order0_counts
            active0 = [(sym, o0_counts[sym]) for sym in self._order0_seen if not excluded[sym]]
            if active0:
                n_eff = sum(cnt for _sym, cnt in active0)
                t_eff = len(active0)
                if disc > 0.0:
                    denom = float(n_eff)
                    esc_mass = (disc * t_eff) / denom
                    scale = remaining_mass / denom
                    for sym, cnt in active0:
                        seen_syms.append(sym)
                        seen_probs.append((cnt - disc) * scale)
                        excluded[sym] = 1
                else:
                    denom = float(n_eff + t_eff)
                    esc_mass = float(t_eff) / denom
                    scale = remaining_mass / denom
                    for sym, cnt in active0:
                        seen_syms.append(sym)
                        seen_probs.append(cnt * scale)
                        excluded[sym] = 1
                remaining_mass *= esc_mass

        n_unseen = v - len(seen_syms)
        if n_unseen > 0:
            probs_arr = np.full(v, remaining_mass / float(n_unseen), dtype=np.float64)
            if seen_syms:
                probs_arr[seen_syms] = seen_probs
        else:
            probs_arr = np.full(v, remaining_mass / float(v), dtype=np.float64)
            probs_arr[seen_syms] += seen_probs
        return probs_arr

    def _probs_interpolated(self, keys: list[int], max_d: int) -> np.ndarray:
        """Compute standard interpolated Witten-Bell probabilities without exclusion."""
        v = self.vocab_size
        probs = np.full(v, 1.0 / float(v), dtype=np.float64)

        if self._order0_total > 0:
            denom0 = float(self._order0_total + self._order0_unique)
            probs *= float(self._order0_unique) / denom0
            inv0 = 1.0 / denom0
            o0_counts = self._order0_counts
            for sym in self._order0_seen:
                probs[sym] += o0_counts[sym] * inv0

        for d in range(1, max_d + 1):
            entry = self._tables[d].get(keys[d - 1])
            if entry is None:
                continue
            n_d = entry[0]
            counts_d: dict[int, int] = entry[1]
            t_d = len(counts_d)
            denom = float(n_d + t_d)
            probs *= float(t_d) / denom
            inv_denom = 1.0 / denom
            for sym, cnt in counts_d.items():
                probs[sym] += cnt * inv_denom

        return probs

    def update(self, symbol: int) -> None:
        """Update n-gram counts with observed symbol and advance rolling context."""
        hist = self._history
        max_d = min(self.order, len(hist))
        stop_lower = False
        if max_d > 0:
            key = 0
            shift = 0
            bits = self._bits
            keys: list[int] = []
            for d in range(1, max_d + 1):
                key |= hist[-d] << shift
                shift += bits
                keys.append(key)

            for d in range(max_d, 0, -1):
                table = self._tables[d]
                k_d = keys[d - 1]
                entry = table.get(k_d)
                if entry is None:
                    table[k_d] = [1, {symbol: 1}]
                else:
                    entry[0] += 1
                    counts = entry[1]
                    prev = counts.get(symbol, 0)
                    counts[symbol] = prev + 1
                    if self.update_exclusion and prev > 0:
                        stop_lower = True
                        break

        if not stop_lower:
            if self._order0_counts[symbol] == 0:
                self._order0_unique += 1
                self._order0_seen.append(symbol)
            self._order0_counts[symbol] += 1
            self._order0_total += 1

        if self.order > 0:
            hist.append(symbol)
            if len(hist) > self.order:
                del hist[0]

    def prime_from_train_file(
        self,
        train_path: Path,
        vocab: Vocab,
        max_bytes: int | None = None,
        min_ctx_total: int = 2,
    ) -> None:
        """Pre-train n-gram statistics on a training file (never test split)."""
        if "processed/test" in train_path.as_posix():
            raise ValueError("Refusing to prime n-gram model on data/processed/test (Gate G4).")
        raw = train_path.read_bytes()
        if max_bytes is not None and len(raw) > max_bytes:
            raw = raw[:max_bytes]
        for sym_id, _esc in vocab.iter_encode_events(raw):
            self.update(sym_id)
        self.reset_history()
        if min_ctx_total > 1:
            self.prune(min_ctx_total)

    def prune(self, min_ctx_total: int = 2) -> None:
        """Remove rare higher-order contexts below min_ctx_total to bound primed model size."""
        for d in range(1, self.order + 1):
            self._tables[d] = {
                k: entry for k, entry in self._tables[d].items() if entry[0] >= min_ctx_total
            }

    def save(self, path: Path) -> bytes:
        """Serialize model state deterministically to binary file and return SHA-256 bytes."""
        path.parent.mkdir(parents=True, exist_ok=True)
        buf = bytearray()
        buf.extend(
            struct.pack(
                ">4sBIIB",
                _PRIMED_MAGIC,
                _PRIMED_VERSION,
                self.vocab_size,
                self.order,
                (1 if self.exclusion else 0)
                | (2 if self.update_exclusion else 0)
                | (4 if self.discount > 0.0 else 0),
            )
        )
        buf.extend(struct.pack(">d", self.discount))
        buf.extend(struct.pack(">QQ", self._order0_total, self._order0_unique))
        buf.extend(np.asarray(self._order0_counts, dtype="<i8").tobytes())
        for d in range(1, self.order + 1):
            table = self._tables[d]
            buf.extend(struct.pack(">I", len(table)))
            for key in sorted(table):
                total_d, counts_d = table[key]
                buf.extend(struct.pack(">QII", key, total_d, len(counts_d)))
                for sym in sorted(counts_d):
                    buf.extend(struct.pack(">II", sym, counts_d[sym]))
        data = bytes(buf)
        path.write_bytes(data)
        return hashlib.sha256(data).digest()

    @classmethod
    def load(cls, path: Path) -> tuple[WittenBellNgramModel, bytes]:
        """Load serialized n-gram model from binary file and return (model, sha256_bytes)."""
        data = path.read_bytes()
        digest = hashlib.sha256(data).digest()
        mv = memoryview(data)
        magic, version, vocab_size, order, excl_flag = struct.unpack_from(">4sBIIB", mv, 0)
        if magic != _PRIMED_MAGIC or version != _PRIMED_VERSION:
            raise ValueError(f"Invalid primed n-gram model header in {path}")
        offset = struct.calcsize(">4sBIIB")
        (discount,) = struct.unpack_from(">d", mv, offset)
        offset += 8
        o0_total, o0_unique = struct.unpack_from(">QQ", mv, offset)
        offset += 16
        arr_bytes = vocab_size * 8
        o0_counts = np.frombuffer(mv[offset : offset + arr_bytes], dtype="<i8").astype(np.int64)
        offset += arr_bytes

        model = cls(
            vocab_size=vocab_size,
            order=order,
            exclusion=bool(excl_flag & 1),
            update_exclusion=bool(excl_flag & 2),
            discount=float(discount),
        )
        model._order0_counts = o0_counts.tolist()
        model._order0_seen = [idx for idx, c in enumerate(model._order0_counts) if c > 0]
        model._order0_total = int(o0_total)
        model._order0_unique = int(o0_unique)

        for d in range(1, order + 1):
            (n_entries,) = struct.unpack_from(">I", mv, offset)
            offset += 4
            table: dict[int, list[Any]] = {}
            for _ in range(n_entries):
                key, total_d, n_syms = struct.unpack_from(">QII", mv, offset)
                offset += 16
                counts_d: dict[int, int] = {}
                for _ in range(n_syms):
                    sym, cnt = struct.unpack_from(">II", mv, offset)
                    offset += 8
                    counts_d[sym] = cnt
                table[key] = [total_d, counts_d]
            model._tables[d] = table

        return model, digest
