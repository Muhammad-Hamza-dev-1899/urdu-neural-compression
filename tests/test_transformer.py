"""Tests for from-scratch PyTorch character transformer, KV cache, and Gate G3 determinism."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from urducomp.coder import compress_bytes, decompress_bytes
from urducomp.mixture import MixturePredictor
from urducomp.ngram import WittenBellNgramModel
from urducomp.transformer import CharTransformerLM, TransformerConfig, TransformerPredictor
from urducomp.vocab import Vocab


def _build_tiny_checkpoint(ckpt_path: Path, vocab: Vocab, max_seq_len: int = 32) -> None:
    torch.manual_seed(7)
    cfg = TransformerConfig(
        vocab_size=vocab.vocab_size,
        max_seq_len=max_seq_len,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
    )
    model = CharTransformerLM(cfg)
    torch.save(
        {
            "config": cfg.to_dict(),
            "vocab_sha256": vocab.sha256(),
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )


def test_transformer_kv_cache_matches_stateless_forward() -> None:
    """KV-cached step+prefill must match stateless forward frequency tables 100%."""
    torch.manual_seed(42)
    vocab = Vocab.from_texts(["پاکستان اردو زبان 123 abc\n"])
    cfg = TransformerConfig(
        vocab_size=vocab.vocab_size,
        max_seq_len=16,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
    )
    model = CharTransformerLM(cfg)
    cached_pred = TransformerPredictor(model, keep_fraction=0.75)

    # Stream > max_seq_len tokens so prefill reset triggers multiple times
    tokens = [2 + (i % (vocab.vocab_size - 2)) for i in range(60)]
    ctx: list[int] = []
    for pos, sym in enumerate(tokens):
        f_cached = cached_pred.get_freqs(ctx)
        # Stateless check using exact expected sliding window at current cache boundary
        if pos == 0:
            stateless_ctx: list[int] = []
        elif pos < cfg.max_seq_len:
            stateless_ctx = [1, *ctx]  # EOF_ID (1) is BOS at position 0 until first roll
        else:
            # Prefill loads keep_len tokens, then single steps run until cache_len == max_seq_len
            cycle_len = cfg.max_seq_len - cached_pred.keep_len + 1
            step_in_cycle = (pos - cfg.max_seq_len) % cycle_len
            window_len = cached_pred.keep_len + step_in_cycle
            stateless_ctx = ctx[-window_len:]

        # Compare against fresh stateless TransformerPredictor call
        fresh = TransformerPredictor(model, keep_fraction=0.75)
        # Force stateless branch by querying directly when stateless_ctx non-empty
        if stateless_ctx:
            f_stateless = fresh.get_freqs(stateless_ctx)
        else:
            f_stateless = fresh.get_freqs([])

        assert np.array_equal(f_cached, f_stateless), f"Mismatch at pos={pos}"
        cached_pred.update(sym)
        ctx.append(sym)


def test_transformer_roundtrip_and_5x_subprocess_determinism(tmp_path: Path) -> None:
    """Compress once and verify 5/5 fresh subprocess decodes match original SHA-256."""
    vocab = Vocab.from_texts(["اردو زبان پاکستان زندہ باد 123 abc\n"])
    vocab_path = tmp_path / "vocab.json"
    vocab.save(vocab_path)
    ckpt_path = tmp_path / "tiny.pt"
    _build_tiny_checkpoint(ckpt_path, vocab, max_seq_len=32)

    raw = "پاکستان میں اردو 123 🎉 ".encode() + b"\xff\xfe\x80" + b" test\n" * 4
    orig_sha = hashlib.sha256(raw).hexdigest()

    pred_enc, _, _ = TransformerPredictor.from_checkpoint(ckpt_path, vocab)
    payload, _ = compress_bytes(raw, pred_enc, vocab, max_context=32)
    payload_path = tmp_path / "payload.bin"
    payload_path.write_bytes(payload)

    script = (
        "import hashlib; from pathlib import Path; "
        "from urducomp.coder import decompress_bytes; "
        "from urducomp.transformer import TransformerPredictor; "
        "from urducomp.vocab import Vocab; "
        f"v = Vocab.load(Path({str(vocab_path)!r})); "
        f"p, _, _ = TransformerPredictor.from_checkpoint(Path({str(ckpt_path)!r}), v); "
        f"out = decompress_bytes(Path({str(payload_path)!r}).read_bytes(), p, v, max_context=32); "
        "print(hashlib.sha256(out).hexdigest())"
    )
    for run in range(5):
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip() == orig_sha, f"Subprocess {run} mismatch"


_TF_VOCAB = Vocab.from_texts(["ا ب ت ج د ر س ک ل م ن و ہ ی ے a b 0 1 \n"])
_TF_MODEL = CharTransformerLM(
    TransformerConfig(
        vocab_size=_TF_VOCAB.vocab_size,
        max_seq_len=16,
        d_model=16,
        n_layers=1,
        n_heads=2,
        d_ff=32,
        dropout=0.0,
    )
)


@settings(
    max_examples=5000,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(raw=st.binary(min_size=0, max_size=24))
def test_transformer_hypothesis_fuzz(raw: bytes) -> None:
    """5,000 Hypothesis binary fuzz cases round-trip SHA-256 under TransformerPredictor."""
    enc_p = TransformerPredictor(_TF_MODEL)
    payload, _ = compress_bytes(raw, enc_p, _TF_VOCAB, max_context=16)
    dec_p = TransformerPredictor(_TF_MODEL)
    recovered = decompress_bytes(payload, dec_p, _TF_VOCAB, max_context=16)
    assert hashlib.sha256(recovered).digest() == hashlib.sha256(raw).digest()


def test_mixture_predictor_roundtrip_and_cli(tmp_path: Path) -> None:
    """Verify MixturePredictor and CLI --model mixture round-trip deterministically."""
    from urducomp.cli import main as cli_main

    vocab = Vocab.from_texts(["اردو زبان پاکستان زندہ باد 123 abc\n"])
    vocab_path = tmp_path / "vocab.json"
    vocab.save(vocab_path)
    ckpt_path = tmp_path / "tiny.pt"
    _build_tiny_checkpoint(ckpt_path, vocab, max_seq_len=32)

    raw = "پاکستان میں اردو 123\n".encode() + b"\xff\xfe" + " اردو\n".encode() * 3
    tf_enc, _, _ = TransformerPredictor.from_checkpoint(ckpt_path, vocab)
    ng_enc = WittenBellNgramModel(vocab.vocab_size, order=3)
    mix_enc = MixturePredictor(tf_enc, ng_enc)
    payload, _ = compress_bytes(raw, mix_enc, vocab, max_context=32)

    tf_dec, _, _ = TransformerPredictor.from_checkpoint(ckpt_path, vocab)
    ng_dec = WittenBellNgramModel(vocab.vocab_size, order=3)
    mix_dec = MixturePredictor(tf_dec, ng_dec)
    assert mix_dec.get_freqs([]) is not None
    assert np.array_equal(mix_dec.get_freqs([]), mix_dec.get_freqs([]))
    assert decompress_bytes(payload, mix_dec, vocab, max_context=32) == raw

    in_f = tmp_path / "in.txt"
    in_f.write_bytes(raw)
    uc_f = tmp_path / "out.uc"
    back_f = tmp_path / "back.txt"
    assert (
        cli_main(
            [
                "compress",
                "--model",
                "mixture",
                "--order",
                "3",
                "--checkpoint",
                str(ckpt_path),
                "--vocab",
                str(vocab_path),
                str(in_f),
                str(uc_f),
            ]
        )
        == 0
    )
    assert cli_main(["decompress", str(uc_f), str(back_f)]) == 0
    assert back_f.read_bytes() == raw
