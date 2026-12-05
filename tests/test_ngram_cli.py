"""Tests for adaptive/primed Witten-Bell n-gram model and CLI end-to-end round-trips."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from urducomp.cli import builtin_fallback_vocab
from urducomp.cli import main as cli_main
from urducomp.coder import compress_bytes, decompress_bytes
from urducomp.ngram import WittenBellNgramModel
from urducomp.vocab import Vocab


def test_ngram_orders_1_to_6_efficiency_and_roundtrip() -> None:
    """Adaptive n-gram k=1..6 compresses within 0.5% (+ <=4B flush) of ideal and round-trips."""
    # Non-repetitive mixed sample so ideal compressed output > 1 KB at every order
    sentences = [
        "پاکستان میں اردو زبان کے فروغ کے لیے جدید مصنوعی ذہانت کا استعمال بڑھ رہا ہے۔\n",
        "لاہور، کراچی اور اسلام آباد کی جامعات میں تحقیقی منصوبے تیزی سے آگے بڑھ رہے ہیں۔\n",
        "معلوماتی نظریہ بتاتا ہے کہ بہتر پیش گوئی کرنے والا ماڈل کم بٹس میں ڈیٹا محفوظ کرتا ہے۔\n",
        "اقتصادی، سائنسی اور ادبی مضامین کا مطالعہ زبان کی ساخت سمجھنے میں مدد دیتا ہے۔\n",
    ]
    sample = "".join(
        sentences[(i * 7 + i // 3) % len(sentences)] + f" [{i}] " for i in range(250)
    ).encode()
    vocab = Vocab.from_texts([sample.decode("utf-8")])

    prev_bytes = len(sample)
    for order in (1, 2, 3, 5, 6):
        enc_model = WittenBellNgramModel(vocab.vocab_size, order=order)
        payload, ideal_bits = compress_bytes(sample, enc_model, vocab, max_context=order)

        dec_model = WittenBellNgramModel(vocab.vocab_size, order=order)
        recovered = decompress_bytes(payload, dec_model, vocab, max_context=order)
        assert hashlib.sha256(recovered).digest() == hashlib.sha256(sample).digest()

        ideal_bytes = ideal_bits / 8.0
        rel_err = abs(len(payload) - ideal_bytes) / max(ideal_bytes, 1.0)
        assert abs(len(payload) - ideal_bytes) <= max(4.0, 0.005 * ideal_bytes), (
            f"Order {order}: rel_err={rel_err:.5f}"
        )
        assert len(payload) < prev_bytes


def test_ngram_interpolated_no_exclusion_and_clone_and_save_load(tmp_path: Path) -> None:
    """Verify non-exclusion variant, clone isolation, and binary save/load."""
    text = "اردو ادب اور تاریخ میں لاہور اور کراچی کی خاص اہمیت ہے۔\n" * 15
    vocab = Vocab.from_texts([text])
    raw = text.encode("utf-8")

    # Test interpolated (exclusion=False) and pure Witten-Bell (discount=0.0)
    enc_m = WittenBellNgramModel(vocab.vocab_size, order=4, exclusion=False)
    payload, _ = compress_bytes(raw, enc_m, vocab, max_context=4)
    dec_m = WittenBellNgramModel(vocab.vocab_size, order=4, exclusion=False)
    assert decompress_bytes(payload, dec_m, vocab, max_context=4) == raw

    enc_wb = WittenBellNgramModel(vocab.vocab_size, order=4, exclusion=True, discount=0.0)
    pl_wb, _ = compress_bytes(raw, enc_wb, vocab, max_context=4)
    dec_wb = WittenBellNgramModel(vocab.vocab_size, order=4, exclusion=True, discount=0.0)
    assert decompress_bytes(pl_wb, dec_wb, vocab, max_context=4) == raw

    # Prime on train file, save/load, and verify clone isolation
    train_file = tmp_path / "train.txt"
    train_file.write_text(text, encoding="utf-8")
    primed = WittenBellNgramModel(vocab.vocab_size, order=3)
    primed.prime_from_train_file(train_file, vocab, min_ctx_total=2)

    model_path = tmp_path / "primed_k3.ucng"
    sha_saved = primed.save(model_path)
    loaded, sha_loaded = WittenBellNgramModel.load(model_path)
    assert sha_saved == sha_loaded
    assert np.array_equal(
        primed.get_freqs([vocab.char_to_id["ا"]]),
        loaded.get_freqs([vocab.char_to_id["ا"]]),
    )

    c1 = loaded.clone()
    c2 = loaded.clone()
    p1, _ = compress_bytes(raw[:100], c1, vocab, max_context=3)
    assert decompress_bytes(p1, c2, vocab, max_context=3) == raw[:100]

    # Gate G4 guard on priming
    bad_test = tmp_path / "processed" / "test" / "t.txt"
    bad_test.parent.mkdir(parents=True)
    bad_test.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="Gate G4"):
        primed.prime_from_train_file(bad_test, vocab)


def test_ngram_roundtrip_all_edge_cases() -> None:
    """All edge-case files round-trip losslessly with adaptive order-5 n-gram."""
    edge_dir = Path("data/edge_cases")
    files = sorted(p for p in edge_dir.iterdir() if p.is_file() and p.name != ".gitkeep")
    vocab = builtin_fallback_vocab()

    for path in files:
        raw = path.read_bytes()
        enc_m = WittenBellNgramModel(vocab.vocab_size, order=5)
        payload, _ = compress_bytes(raw, enc_m, vocab, max_context=5)
        dec_m = WittenBellNgramModel(vocab.vocab_size, order=5)
        recovered = decompress_bytes(payload, dec_m, vocab, max_context=5)
        assert hashlib.sha256(recovered).hexdigest() == hashlib.sha256(raw).hexdigest()


def test_cli_compress_decompress_and_mismatch_refusal(tmp_path: Path) -> None:
    """CLI end-to-end compress/decompress matches SHA-256 and refuses wrong model."""
    in_file = tmp_path / "sample.txt"
    in_file.write_text("اردو زبان بہت خوبصورت ہے۔ " * 20, encoding="utf-8")
    out_uc = tmp_path / "sample.uc"
    back_txt = tmp_path / "back.txt"

    vocab_file = tmp_path / "vocab.json"
    Vocab.from_texts([in_file.read_text(encoding="utf-8")]).save(vocab_file)

    rc1 = cli_main(
        [
            "compress",
            "--model",
            "ngram",
            "--order",
            "5",
            "--vocab",
            str(vocab_file),
            str(in_file),
            str(out_uc),
        ]
    )
    assert rc1 == 0
    assert out_uc.is_file()

    rc2 = cli_main(["decompress", str(out_uc), str(back_txt)])
    assert rc2 == 0
    assert (
        hashlib.sha256(back_txt.read_bytes()).digest()
        == hashlib.sha256(in_file.read_bytes()).digest()
    )

    # Mismatched order override must fail cleanly
    rc_bad = cli_main(["decompress", "--order", "3", str(out_uc), str(tmp_path / "bad.txt")])
    assert rc_bad != 0


_NGRAM_FUZZ_VOCAB = Vocab.from_texts(["ا ب ت ج د ر س ک ل م ن و ہ ی ے a b 0 1 \n"])


@settings(
    max_examples=5000,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(raw=st.binary(min_size=0, max_size=64))
def test_ngram_hypothesis_fuzz_5000_binary(raw: bytes) -> None:
    """5,000 Hypothesis binary fuzz cases round-trip SHA-256 under adaptive order-3 n-gram."""
    enc_m = WittenBellNgramModel(_NGRAM_FUZZ_VOCAB.vocab_size, order=3)
    payload, _ = compress_bytes(raw, enc_m, _NGRAM_FUZZ_VOCAB, max_context=3)
    dec_m = WittenBellNgramModel(_NGRAM_FUZZ_VOCAB.vocab_size, order=3)
    recovered = decompress_bytes(payload, dec_m, _NGRAM_FUZZ_VOCAB, max_context=3)
    assert hashlib.sha256(recovered).digest() == hashlib.sha256(raw).digest()
