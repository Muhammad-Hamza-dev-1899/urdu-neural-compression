"""32-bit integer arithmetic coder, deterministic probability quantization, and Predictor API."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from urducomp.vocab import EOF_ID, ESCAPE_ID, Vocab

PRECISION = 32
MAX_RANGE = 1 << PRECISION
TOP_VALUE = MAX_RANGE - 1
HALF = 1 << (PRECISION - 1)
FIRST_QTR = 1 << (PRECISION - 2)
THIRD_QTR = 3 * FIRST_QTR
MAX_TOTAL = 1 << 16

UNIFORM_BYTE_FREQS = np.ones(256, dtype=np.int64)
UNIFORM_LEN_FREQS = np.ones(4, dtype=np.int64)


@runtime_checkable
class Predictor(Protocol):
    """Unified predictor contract shared by Order-0, n-gram, transformer, and mixture models."""

    vocab_size: int

    def get_freqs(self, context: Sequence[int]) -> Sequence[int] | np.ndarray:
        """Return integer frequency table of length vocab_size (freq >= 1, sum <= 65536)."""

    def update(self, symbol: int) -> None:
        """Advance predictor state with observed symbol ID."""


def quantize_probs(probs: Sequence[float] | np.ndarray, total: int = MAX_TOTAL) -> np.ndarray:
    """Deterministically quantize float probabilities into positive integer freqs summing to total.

    Every output frequency satisfies freq >= 1 and sum(freqs) == total <= 65536.
    Uses largest-remainder (Hamilton) apportionment with deterministic index tie-breaking.
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"Expected 1D probability array, got shape {p.shape}")
    v = int(p.shape[0])
    if v < 1:
        raise ValueError("Vocabulary size must be >= 1")
    if total > MAX_TOTAL:
        raise ValueError(f"Target frequency total {total} exceeds MAX_TOTAL={MAX_TOTAL}")
    if v > total:
        raise ValueError(f"Vocabulary size {v} exceeds frequency budget {total}")

    if not np.isfinite(p).all():
        p = np.where(np.isfinite(p) & (p > 0.0), p, 0.0)
    else:
        p = np.maximum(p, 0.0)
    prob_sum = float(p.sum())
    if prob_sum <= 0.0:
        p = np.full(v, 1.0 / v, dtype=np.float64)
    elif prob_sum != 1.0:
        p = p / prob_sum

    rem = total - v
    if rem > 0:
        exact = p * float(rem)
        floored = exact.astype(np.int64)
        freqs = floored + 1
        leftover = total - int(freqs.sum())
        if leftover > 0:
            frac = exact - floored
            # Stable mergesort guarantees smaller symbol ID wins exact ties deterministically
            order = np.argsort(-frac, kind="mergesort")
            freqs[order[:leftover]] += 1
        return freqs
    return np.ones(v, dtype=np.int64)


def _validate_and_cum(freqs: Sequence[int] | np.ndarray) -> tuple[list[int], int]:
    """Validate frequency invariants and convert to Python integer list + total."""
    if isinstance(freqs, np.ndarray):
        if freqs.size == 0:
            raise ValueError("Frequency table cannot be empty")
        if int(freqs.min()) < 1:
            raise ValueError("All frequencies must be >= 1")
        total = int(freqs.sum())
        if total > MAX_TOTAL:
            raise ValueError(f"Frequency total {total} exceeds MAX_TOTAL={MAX_TOTAL}")
        return freqs.tolist(), total

    freqs_list = [int(x) for x in freqs]
    if not freqs_list:
        raise ValueError("Frequency table cannot be empty")
    total = 0
    for f in freqs_list:
        if f < 1:
            raise ValueError(f"All frequencies must be >= 1, got {f}")
        total += f
    if total > MAX_TOTAL:
        raise ValueError(f"Frequency total {total} exceeds MAX_TOTAL={MAX_TOTAL}")
    return freqs_list, total


class ArithmeticEncoder:
    """32-bit integer arithmetic encoder with E1/E2/E3 carry/underflow scaling."""

    def __init__(self) -> None:
        """Initialize encoder state at full 32-bit interval."""
        self.low: int = 0
        self.high: int = TOP_VALUE
        self.bits_to_follow: int = 0
        self._buf = bytearray()
        self._curr_byte: int = 0
        self._bit_count: int = 0
        self._finished: bool = False

    def _emit_bit(self, bit: int) -> None:
        self._curr_byte = (self._curr_byte << 1) | (bit & 1)
        self._bit_count += 1
        if self._bit_count == 8:
            self._buf.append(self._curr_byte)
            self._curr_byte = 0
            self._bit_count = 0

    def _bit_plus_follow(self, bit: int) -> None:
        self._emit_bit(bit)
        inv = bit ^ 1
        while self.bits_to_follow > 0:
            self._emit_bit(inv)
            self.bits_to_follow -= 1

    def encode_symbol(self, freqs: Sequence[int] | np.ndarray, symbol: int) -> None:
        """Encode one symbol under integer frequency table freqs."""
        if self._finished:
            raise RuntimeError("Cannot encode after finish()")
        freqs_list, total = _validate_and_cum(freqs)
        if not (0 <= symbol < len(freqs_list)):
            raise IndexError(f"Symbol {symbol} out of range [0, {len(freqs_list)})")

        cum_low = sum(freqs_list[:symbol])
        cum_high = cum_low + freqs_list[symbol]

        r = self.high - self.low + 1
        self.high = self.low + (r * cum_high) // total - 1
        self.low = self.low + (r * cum_low) // total

        while True:
            if self.high < HALF:
                self._bit_plus_follow(0)
            elif self.low >= HALF:
                self._bit_plus_follow(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= FIRST_QTR and self.high < THIRD_QTR:
                self.bits_to_follow += 1
                self.low -= FIRST_QTR
                self.high -= FIRST_QTR
            else:
                break
            self.low <<= 1
            self.high = (self.high << 1) | 1

    def finish(self) -> bytes:
        """Flush final state bits, pad to byte boundary, and return compressed payload."""
        if self._finished:
            return bytes(self._buf)
        self.bits_to_follow += 1
        if self.low < FIRST_QTR:
            self._bit_plus_follow(0)
        else:
            self._bit_plus_follow(1)
        if self._bit_count > 0:
            self._buf.append(self._curr_byte << (8 - self._bit_count))
            self._curr_byte = 0
            self._bit_count = 0
        self._finished = True
        return bytes(self._buf)


class ArithmeticDecoder:
    """32-bit integer arithmetic decoder matching ArithmeticEncoder bit-for-bit."""

    def __init__(self, data: bytes) -> None:
        """Initialize decoder state by reading the first 32 bits from payload."""
        self._data = data
        self._byte_idx = 0
        self._bit_pos = 0
        self.low: int = 0
        self.high: int = TOP_VALUE
        self.value: int = 0
        for _ in range(PRECISION):
            self.value = (self.value << 1) | self._read_bit()

    def _read_bit(self) -> int:
        if self._byte_idx >= len(self._data):
            return 0
        byte_val = self._data[self._byte_idx]
        bit = (byte_val >> (7 - self._bit_pos)) & 1
        self._bit_pos += 1
        if self._bit_pos == 8:
            self._bit_pos = 0
            self._byte_idx += 1
        return bit

    def decode_symbol(self, freqs: Sequence[int] | np.ndarray) -> int:
        """Decode the next symbol under integer frequency table freqs."""
        freqs_list, total = _validate_and_cum(freqs)
        r = self.high - self.low + 1
        cum_target = ((self.value - self.low + 1) * total - 1) // r

        cum_low = 0
        sym = -1
        cum_high = 0
        for idx, f in enumerate(freqs_list):
            cum_high = cum_low + f
            if cum_target < cum_high:
                sym = idx
                break
            cum_low = cum_high
        if sym < 0:
            raise RuntimeError("Arithmetic decoder failed to locate symbol within range")

        self.high = self.low + (r * cum_high) // total - 1
        self.low = self.low + (r * cum_low) // total

        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.value -= HALF
                self.low -= HALF
                self.high -= HALF
            elif self.low >= FIRST_QTR and self.high < THIRD_QTR:
                self.value -= FIRST_QTR
                self.low -= FIRST_QTR
                self.high -= FIRST_QTR
            else:
                break
            self.low <<= 1
            self.high = (self.high << 1) | 1
            self.value = (self.value << 1) | self._read_bit()

        return sym


class Order0Model:
    """Adaptive order-0 baseline model implementing the Predictor interface."""

    def __init__(self, vocab_size: int, max_total: int = MAX_TOTAL) -> None:
        """Initialize uniform symbol counts across vocab_size symbols."""
        if vocab_size < 2 or vocab_size > max_total:
            raise ValueError(f"Invalid vocab_size {vocab_size} for max_total={max_total}")
        self.vocab_size = vocab_size
        self.max_total = max_total
        self.counts = np.ones(vocab_size, dtype=np.int64)
        self.total = vocab_size

    def get_freqs(self, context: Sequence[int]) -> np.ndarray:
        """Return current integer frequency distribution ignoring context."""
        _ = context
        return self.counts

    def update(self, symbol: int) -> None:
        """Increment count for symbol, halving all counts when reaching max_total."""
        if self.total >= self.max_total:
            self.counts = (self.counts + 1) >> 1
            self.total = int(self.counts.sum())
        self.counts[symbol] += 1
        self.total += 1


def compress_bytes(
    data: bytes,
    model: Predictor,
    vocab: Vocab,
    max_context: int = 256,
) -> tuple[bytes, float]:
    """Compress arbitrary bytes using model + vocab and return (payload, ideal_bits)."""
    encoder = ArithmeticEncoder()
    context: list[int] = []
    ideal_bits = 0.0

    for sym_id, raw_escape in vocab.iter_encode_events(data):
        freqs = model.get_freqs(context)
        total = int(np.sum(freqs))
        sym_freq = int(freqs[sym_id])
        ideal_bits += -math.log2(sym_freq / total)

        encoder.encode_symbol(freqs, sym_id)
        model.update(sym_id)
        if max_context > 0:
            context.append(sym_id)
            if len(context) > max_context:
                del context[0]

        if sym_id == ESCAPE_ID:
            if raw_escape is None or not (1 <= len(raw_escape) <= 4):
                raise RuntimeError(f"Invalid escape byte payload: {raw_escape!r}")
            encoder.encode_symbol(UNIFORM_LEN_FREQS, len(raw_escape) - 1)
            ideal_bits += 2.0
            for b in raw_escape:
                encoder.encode_symbol(UNIFORM_BYTE_FREQS, b)
                ideal_bits += 8.0

    return encoder.finish(), ideal_bits


def decompress_bytes(
    payload: bytes,
    model: Predictor,
    vocab: Vocab,
    max_context: int = 256,
) -> bytes:
    """Decompress arithmetic-coded payload back to exact original bytes."""
    decoder = ArithmeticDecoder(payload)
    context: list[int] = []
    out = bytearray()
    id_to_bytes = vocab.id_to_bytes

    while True:
        freqs = model.get_freqs(context)
        sym_id = decoder.decode_symbol(freqs)
        model.update(sym_id)
        if max_context > 0:
            context.append(sym_id)
            if len(context) > max_context:
                del context[0]

        if sym_id == EOF_ID:
            break
        if sym_id == ESCAPE_ID:
            byte_len = decoder.decode_symbol(UNIFORM_LEN_FREQS) + 1
            for _ in range(byte_len):
                out.append(decoder.decode_symbol(UNIFORM_BYTE_FREQS))
        else:
            out.extend(id_to_bytes[sym_id])

    return bytes(out)
