"""Unit, efficiency, container, and Hypothesis fuzz tests for M2 arithmetic coder."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from urducomp.coder import (
    MAX_TOTAL,
    ArithmeticDecoder,
    ArithmeticEncoder,
    Order0Model,
    compress_bytes,
    decompress_bytes,
    quantize_probs,
)
from urducomp.container import (
    ContainerError,
    CorruptStreamError,
    ModelMismatchError,
    compute_model_hash,
    pack_container,
    unpack_container,
    verify_decompressed,
)
from urducomp.vocab import EOF_ID, ESCAPE_ID, Vocab, count_chars_lossless


def test_quantize_probs_invariants_and_determinism() -> None:
    """quantize_probs guarantees freq >= 1, sum == total, and exact determinism."""
    rng = np.random.default_rng(123)
    for v in (2, 17, 256, 512):
        raw = rng.dirichlet(np.ones(v) * 0.3)
        f1 = quantize_probs(raw, total=MAX_TOTAL)
        f2 = quantize_probs(raw.copy(), total=MAX_TOTAL)
        assert f1.shape == (v,)
        assert f1.min() >= 1
        assert int(f1.sum()) == MAX_TOTAL
        assert np.array_equal(f1, f2)

    # Uniform tie-breaking must be deterministic and exact
    uniform = quantize_probs(np.ones(7), total=100)
    assert uniform.min() >= 1
    assert int(uniform.sum()) == 100
    assert np.array_equal(uniform, quantize_probs(np.zeros(7), total=100))


def test_vocab_special_ids_and_save_load(tmp_path: Path) -> None:
    """Vocab fixes ESCAPE=0, EOF=1, preserves order, and refuses processed/test."""
    vocab = Vocab.from_texts(["اردو پاکستان اردو", "hello!"], min_freq=1)
    assert vocab.id_to_token[ESCAPE_ID] == "<ESC>"
    assert vocab.id_to_token[EOF_ID] == "<EOF>"
    assert vocab.char_to_id["ا"] >= 2

    vocab_path = tmp_path / "vocab.json"
    vocab.save(vocab_path)
    loaded = Vocab.load(vocab_path)
    assert loaded.chars == vocab.chars
    assert loaded.sha256() == vocab.sha256()

    fake_test = tmp_path / "processed" / "test" / "test.txt"
    fake_test.parent.mkdir(parents=True)
    fake_test.write_text("اردو", encoding="utf-8")
    with pytest.raises(ValueError, match="Gate G4"):
        Vocab.from_train_file(fake_test)


def test_coder_order0_efficiency_within_0_1_percent() -> None:
    """Order-0 arithmetic coder real size matches ideal -log2 p within 0.1% (+ a few bytes)."""
    rng = random.Random(2026)
    # Skewed distribution over 64 symbols, 50k symbols long
    vocab_chars = [chr(0x0627 + i) for i in range(64)]
    vocab = Vocab(vocab_chars)
    weights = [1.0 / ((i + 1) ** 1.4) for i in range(64)]
    stream_chars = rng.choices(vocab_chars, weights=weights, k=50_000)
    raw = "".join(stream_chars).encode("utf-8")

    enc_model = Order0Model(vocab.vocab_size)
    payload, ideal_bits = compress_bytes(raw, enc_model, vocab)

    dec_model = Order0Model(vocab.vocab_size)
    recovered = decompress_bytes(payload, dec_model, vocab)
    assert hashlib.sha256(recovered).digest() == hashlib.sha256(raw).digest()

    ideal_bytes = ideal_bits / 8.0
    overhead_bytes = len(payload) - ideal_bytes
    rel_err = abs(len(payload) - ideal_bytes) / ideal_bytes
    assert overhead_bytes < 8.0
    assert rel_err < 0.001, f"Relative efficiency error {rel_err:.6f} >= 0.001"


def test_coder_validation_errors() -> None:
    """Encoder/decoder enforce frequency bounds and reject invalid inputs."""
    enc = ArithmeticEncoder()
    with pytest.raises(ValueError, match=">= 1"):
        enc.encode_symbol([1, 0, 2], 0)
    with pytest.raises(ValueError, match="MAX_TOTAL"):
        enc.encode_symbol([40000, 30000], 0)
    with pytest.raises(IndexError):
        enc.encode_symbol([1, 1], 2)

    enc.encode_symbol([1, 1], 1)
    blob = enc.finish()
    with pytest.raises(RuntimeError):
        enc.encode_symbol([1, 1], 0)
    dec = ArithmeticDecoder(blob)
    assert dec.decode_symbol([1, 1]) == 1


def test_container_pack_unpack_and_tamper_checks() -> None:
    """Container checks magic, version, model hash, length, and SHA-256."""
    raw = "پاکستان زندہ باد 123".encode()
    vocab = Vocab.from_texts(["پاکستان زندہ باد 123"])
    m_hash = compute_model_hash("order0", {"vocab_sha": vocab.sha256()})
    payload, _ = compress_bytes(raw, Order0Model(vocab.vocab_size), vocab)
    blob = pack_container(raw, payload, "order0", m_hash, {"vocab_size": vocab.vocab_size})

    header, unpacked_payload = unpack_container(
        blob, expected_model_id="order0", expected_model_hash=m_hash
    )
    recovered = decompress_bytes(unpacked_payload, Order0Model(vocab.vocab_size), vocab)
    verify_decompressed(recovered, header)
    assert recovered == raw

    with pytest.raises(ModelMismatchError):
        unpack_container(blob, expected_model_hash=b"\x00" * 32)
    with pytest.raises(ModelMismatchError):
        unpack_container(blob, expected_model_id="ngram")
    with pytest.raises(ContainerError):
        unpack_container(b"BAD!" + blob[4:])
    with pytest.raises(CorruptStreamError):
        verify_decompressed(recovered + b"!", header)
    with pytest.raises(CorruptStreamError):
        verify_decompressed(b"x" * len(recovered), header)


def test_order0_roundtrip_all_edge_case_files() -> None:
    """Every file in data/edge_cases/ round-trips with exact SHA-256 match under Order0."""
    edge_dir = Path("data/edge_cases")
    files = sorted(p for p in edge_dir.iterdir() if p.is_file() and p.name != ".gitkeep")
    assert len(files) >= 11

    vocab = Vocab.from_texts(["ا ب ت ج د ر س ک گ ل م ن و ہ ی ے \n"])
    m_hash = compute_model_hash("order0", {"vocab": vocab.sha256()})

    for path in files:
        raw = path.read_bytes()
        assert count_chars_lossless(raw) >= 0
        payload, _ = compress_bytes(raw, Order0Model(vocab.vocab_size), vocab)
        blob = pack_container(raw, payload, "order0", m_hash)
        header, dec_payload = unpack_container(blob, "order0", m_hash)
        recovered = decompress_bytes(dec_payload, Order0Model(vocab.vocab_size), vocab)
        verify_decompressed(recovered, header)
        assert hashlib.sha256(recovered).hexdigest() == hashlib.sha256(raw).hexdigest()


_FUZZ_VOCAB = Vocab.from_texts(["ا ب ت ج د ر س ک ل م ن و ہ ی ے a b c 0 1 2 \n"])


@settings(
    max_examples=5000,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(raw=st.binary(min_size=0, max_size=96))
def test_order0_hypothesis_fuzz_5000_binary(raw: bytes) -> None:
    """5,000+ Hypothesis binary fuzz cases (including invalid UTF-8) round-trip SHA-256."""
    enc_model = Order0Model(_FUZZ_VOCAB.vocab_size)
    payload, _ = compress_bytes(raw, enc_model, _FUZZ_VOCAB)
    dec_model = Order0Model(_FUZZ_VOCAB.vocab_size)
    recovered = decompress_bytes(payload, dec_model, _FUZZ_VOCAB)
    assert hashlib.sha256(recovered).digest() == hashlib.sha256(raw).digest()
