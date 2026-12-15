"""Tests for the extensions: dynamic evaluation, gated mixture, int8 weights, parallel chunks."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from urducomp.adaptive import AdaptiveTransformerPredictor, _select_params
from urducomp.cli import main as cli_main
from urducomp.coder import compress_bytes, decompress_bytes
from urducomp.factory import build_from_spec, normalize_spec
from urducomp.mixture import MixturePredictor
from urducomp.ngram import WittenBellNgramModel
from urducomp.parallel import compress_chunked, decompress_chunked, split_chunks
from urducomp.quantize import (
    INT8_FORMAT,
    build_int8_checkpoint,
    dequantize_tensor,
    quantize_tensor,
)
from urducomp.transformer import CharTransformerLM, TransformerConfig, TransformerPredictor
from urducomp.vocab import Vocab

URDU_SAMPLE = (
    "پاکستان کی قومی زبان اردو ہے۔ اردو ادب میں غالب اور اقبال کا مقام بہت بلند ہے۔\n"
    "Urdu text with English words, digits 2026 and punctuation!\n"
)


def _tiny_model(vocab: Vocab, max_seq_len: int = 32, seed: int = 11) -> CharTransformerLM:
    torch.manual_seed(seed)
    cfg = TransformerConfig(
        vocab_size=vocab.vocab_size,
        max_seq_len=max_seq_len,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        dropout=0.0,
    )
    return CharTransformerLM(cfg)


def _save_ckpt(path: Path, model: CharTransformerLM, vocab: Vocab) -> None:
    torch.save(
        {
            "config": model.config.to_dict(),
            "vocab_sha256": vocab.sha256(),
            "model_state_dict": model.state_dict(),
        },
        path,
    )


@pytest.fixture()
def vocab() -> Vocab:
    return Vocab.from_texts([URDU_SAMPLE])


# --------------------------------------------------------------------------- int8 weights
def test_quantize_tensor_error_bound() -> None:
    torch.manual_seed(0)
    w = torch.randn(17, 33)
    q, scale = quantize_tensor(w)
    assert q.dtype == torch.int8 and scale.dtype == torch.float32
    err = (dequantize_tensor(q, scale) - w).abs()
    # Symmetric rounding error is at most half a quantization step per row.
    assert bool((err <= scale[:, None] / 2 + 1e-7).all())
    zero_q, zero_s = quantize_tensor(torch.zeros(3, 4))
    assert int(zero_q.abs().sum()) == 0 and bool((zero_s == 1.0).all())
    with pytest.raises(ValueError):
        quantize_tensor(torch.zeros(4))


def test_int8_checkpoint_loads_and_roundtrips(tmp_path: Path, vocab: Vocab) -> None:
    model = _tiny_model(vocab)
    fp32_path = tmp_path / "tiny.pt"
    _save_ckpt(fp32_path, model, vocab)
    int8_ckpt = build_int8_checkpoint(torch.load(fp32_path, weights_only=False))
    assert int8_ckpt["format"] == INT8_FORMAT
    assert "lm_head.weight" not in int8_ckpt["packed"]["q"]  # tied weight stored once
    int8_path = tmp_path / "tiny_int8.pt"
    torch.save(int8_ckpt, int8_path)
    assert int8_path.stat().st_size < fp32_path.stat().st_size

    pred, m_hash, _cfg = TransformerPredictor.from_checkpoint(int8_path, vocab)
    pred_fp32, m_hash_fp32, _ = TransformerPredictor.from_checkpoint(fp32_path, vocab)
    assert m_hash != m_hash_fp32  # different weights must never decode each other
    assert pred.model.lm_head.weight is pred.model.tok_emb.weight
    data = URDU_SAMPLE.encode("utf-8") * 2
    payload, _ = compress_bytes(data, pred, vocab, max_context=pred.max_context)
    dec, _h, _c = TransformerPredictor.from_checkpoint(int8_path, vocab)
    assert decompress_bytes(payload, dec, vocab, max_context=dec.max_context) == data

    bad = dict(int8_ckpt, format="int4-unknown")
    torch.save(bad, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="Unsupported checkpoint format"):
        TransformerPredictor.from_checkpoint(tmp_path / "bad.pt", vocab)


# ---------------------------------------------------------------------- dynamic evaluation
def test_adaptive_roundtrip_updates_and_is_deterministic(vocab: Vocab) -> None:
    data = (URDU_SAMPLE * 3).encode("utf-8")
    model = _tiny_model(vocab)
    init_state = {k: v.clone() for k, v in model.state_dict().items()}

    enc = AdaptiveTransformerPredictor(_tiny_model(vocab), lr=1e-2)
    payload, _ = compress_bytes(data, enc, vocab, max_context=enc.max_context)
    assert enc.num_updates > 0
    changed = any(not torch.equal(enc.model.state_dict()[k], init_state[k]) for k in init_state)
    assert changed, "online learning must actually change the weights"

    dec = AdaptiveTransformerPredictor(_tiny_model(vocab), lr=1e-2)
    assert decompress_bytes(payload, dec, vocab, max_context=dec.max_context) == data
    assert dec.num_updates == enc.num_updates

    enc.reset()
    assert enc.num_updates == 0
    for k, v in enc.model.state_dict().items():
        assert torch.equal(v, init_state[k])


def test_adaptive_lr_zero_matches_static_predictor(vocab: Vocab) -> None:
    data = (URDU_SAMPLE * 2).encode("utf-8")
    static = TransformerPredictor(_tiny_model(vocab))
    frozen = AdaptiveTransformerPredictor(_tiny_model(vocab), lr=0.0)
    p_static, _ = compress_bytes(data, static, vocab, max_context=static.max_context)
    p_frozen, _ = compress_bytes(data, frozen, vocab, max_context=frozen.max_context)
    assert p_static == p_frozen


@pytest.mark.parametrize("scope", ["all", "norms_head", "last_block"])
@pytest.mark.parametrize("optimizer", ["adam", "sgd"])
def test_adaptive_scopes_and_optimizers_roundtrip(vocab: Vocab, scope: str, optimizer: str) -> None:
    data = (URDU_SAMPLE * 2).encode("utf-8")
    kw = {"lr": 5e-3, "scope": scope, "optimizer": optimizer, "update_every": 2}
    enc = AdaptiveTransformerPredictor(_tiny_model(vocab), **kw)
    payload, _ = compress_bytes(data, enc, vocab, max_context=enc.max_context)
    dec = AdaptiveTransformerPredictor(_tiny_model(vocab), **kw)
    assert decompress_bytes(payload, dec, vocab, max_context=dec.max_context) == data
    n_sel = len(_select_params(enc.model, scope))
    assert 0 < n_sel <= len(list(enc.model.parameters()))


def test_adaptive_invalid_arguments(vocab: Vocab) -> None:
    with pytest.raises(ValueError):
        AdaptiveTransformerPredictor(_tiny_model(vocab), optimizer="lbfgs")
    with pytest.raises(ValueError):
        AdaptiveTransformerPredictor(_tiny_model(vocab), update_every=0)
    with pytest.raises(ValueError):
        AdaptiveTransformerPredictor(_tiny_model(vocab), lr=-1.0)
    with pytest.raises(ValueError):
        AdaptiveTransformerPredictor(_tiny_model(vocab), scope="everything")


def test_adaptive_separate_process_decode(tmp_path: Path, vocab: Vocab) -> None:
    """Gate G3 for online learning: a fresh interpreter must reproduce the stream."""
    ckpt = tmp_path / "tiny.pt"
    _save_ckpt(ckpt, _tiny_model(vocab), vocab)
    data = (URDU_SAMPLE * 3).encode("utf-8")
    enc, m_hash, _ = AdaptiveTransformerPredictor.from_checkpoint(ckpt, vocab, lr=1e-2)
    payload, _ = compress_bytes(data, enc, vocab, max_context=enc.max_context)
    (tmp_path / "payload.bin").write_bytes(payload)
    (tmp_path / "vocab.json").write_text(json.dumps(vocab.chars, ensure_ascii=False))
    script = f"""
import hashlib, json
from pathlib import Path
from urducomp.adaptive import AdaptiveTransformerPredictor
from urducomp.coder import decompress_bytes
from urducomp.vocab import Vocab
d = Path({str(tmp_path)!r})
vocab = Vocab(json.loads((d / "vocab.json").read_text()))
p, h, _ = AdaptiveTransformerPredictor.from_checkpoint(d / "tiny.pt", vocab, lr=1e-2)
out = decompress_bytes((d / "payload.bin").read_bytes(), p, vocab, max_context=p.max_context)
print(hashlib.sha256(out).hexdigest(), h.hex())
"""
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    digest, hash_hex = res.stdout.split()
    assert digest == hashlib.sha256(data).hexdigest()
    assert hash_hex == m_hash.hex()


# ------------------------------------------------------------------------- gated mixture
def test_gated_mixture_roundtrip_and_learns(vocab: Vocab) -> None:
    data = (URDU_SAMPLE * 3).encode("utf-8")

    def make() -> MixturePredictor:
        return MixturePredictor(
            TransformerPredictor(_tiny_model(vocab)),
            WittenBellNgramModel(vocab.vocab_size, order=3),
            mode="gated",
            lr=0.05,
            n_buckets=3,
        )

    enc = make()
    payload, _ = compress_bytes(data, enc, vocab, max_context=enc.max_context)
    assert not np.allclose(enc._weights, np.asarray([1.0, 0.0]))
    lo, hi = enc.weight_bounds
    assert float(enc._weights.min()) >= lo and float(enc._weights.max()) <= hi
    dec = make()
    assert decompress_bytes(payload, dec, vocab, max_context=dec.max_context) == data
    assert enc.config_dict()["mode"] == "gated"
    enc.reset()
    assert np.allclose(enc._weights, np.asarray([1.0, 0.0]))


def test_mixture_rejects_bad_mode(vocab: Vocab) -> None:
    tf = TransformerPredictor(_tiny_model(vocab))
    ng = WittenBellNgramModel(vocab.vocab_size, order=2)
    with pytest.raises(ValueError):
        MixturePredictor(tf, ng, mode="linear")
    with pytest.raises(ValueError):
        MixturePredictor(tf, ng, mode="gated", n_buckets=0)
    assert MixturePredictor(tf, ng).config_dict() == {
        "mode": "scalar",
        "init_logit": 1.0,
        "lr": 0.05,
    }


# ---------------------------------------------------------------------- parallel chunks
@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    st.text(alphabet="اردو زبان\nabc123😀", max_size=6000),
    st.integers(min_value=1024, max_value=3000),
)
def test_split_chunks_properties(text: str, chunk: int) -> None:
    raw = text.encode("utf-8")
    parts = split_chunks(raw, chunk)
    assert b"".join(parts) == raw
    assert all(len(p) <= chunk for p in parts)
    for p in parts:
        p.decode("utf-8")  # no chunk splits a multi-byte character


def test_split_chunks_rejects_tiny_chunks() -> None:
    with pytest.raises(ValueError):
        split_chunks(b"abc", 10)


@pytest.mark.parametrize("workers", [1, 2])
def test_chunked_roundtrip_with_invalid_utf8(vocab: Vocab, workers: int) -> None:
    raw = (URDU_SAMPLE.encode("utf-8") + b"\xff\xfe\x80") * 30
    spec = {"model": "ngram", "order": 3}
    payload, table, bits = compress_chunked(raw, spec, vocab, chunk_bytes=2048, workers=workers)
    assert len(table) > 1 and bits > 0
    assert sum(r for r, _p in table) == len(raw)
    assert decompress_chunked(payload, table, spec, vocab, workers=workers) == raw
    with pytest.raises(ValueError):
        decompress_chunked(payload + b"x", table, spec, vocab, workers=1)
    bad_table = [[table[0][0] + 1, table[0][1]], *table[1:]]
    with pytest.raises(ValueError):
        decompress_chunked(payload, bad_table, spec, vocab, workers=1)


# ------------------------------------------------------------------------------ factory
def test_normalize_spec_defaults_and_errors(tmp_path: Path, vocab: Vocab) -> None:
    assert normalize_spec({"model": "ngram"}) == {"model": "ngram", "order": 5}
    spec = normalize_spec({"model": "adaptive", "checkpoint": "x.pt"})
    assert spec["lr"] == 1e-4 and spec["optimizer"] == "adam"
    gated = normalize_spec({"model": "mixture_gated", "checkpoint": "x.pt", "adaptive": True})
    assert gated["adaptive"] is True and "lr" in gated and "mix_lr" in gated
    with pytest.raises(ValueError):
        normalize_spec({"model": "lstm"})
    with pytest.raises(ValueError):
        build_from_spec({"model": "transformer"}, vocab)

    ckpt = tmp_path / "tiny.pt"
    _save_ckpt(ckpt, _tiny_model(vocab), vocab)
    hashes = set()
    for s in (
        {"model": "order0"},
        {"model": "ngram", "order": 2},
        {"model": "transformer", "checkpoint": str(ckpt)},
        {"model": "adaptive", "checkpoint": str(ckpt)},
        {"model": "mixture", "checkpoint": str(ckpt), "order": 2},
        {"model": "mixture_gated", "checkpoint": str(ckpt), "order": 2},
        {"model": "mixture_gated", "checkpoint": str(ckpt), "order": 2, "adaptive": True},
    ):
        pred, m_hash, _cfg, _ctx = build_from_spec(s, vocab)
        assert pred.vocab_size == vocab.vocab_size
        hashes.add(m_hash)
    assert len(hashes) == 7  # every model variant binds a distinct container hash


# ---------------------------------------------------------------------------------- CLI
def test_cli_adaptive_gated_and_chunked(tmp_path: Path) -> None:
    vocab = Vocab.load(Path("models/vocab.json"))
    ckpt = tmp_path / "tiny.pt"
    _save_ckpt(ckpt, _tiny_model(vocab), vocab)
    src = tmp_path / "in.txt"
    src.write_bytes((URDU_SAMPLE * 40).encode("utf-8"))
    cases = [
        ["--model", "adaptive", "--checkpoint", str(ckpt), "--lr", "0.001"],
        ["--model", "mixture_gated", "--checkpoint", str(ckpt)],
        ["--model", "ngram", "--order", "3", "--chunk-size", "4096", "--jobs", "2"],
    ]
    for i, extra in enumerate(cases):
        out_uc = tmp_path / f"o{i}.uc"
        out_txt = tmp_path / f"o{i}.txt"
        assert cli_main(["compress", *extra, str(src), str(out_uc)]) == 0
        assert cli_main(["decompress", "--jobs", "2", str(out_uc), str(out_txt)]) == 0
        assert out_txt.read_bytes() == src.read_bytes()
    assert (
        cli_main(
            ["compress", "--model", "adaptive", "--primed", "x.ucng", str(src), str(tmp_path / "e")]
        )
        == 1
    )
    assert (
        cli_main(
            [
                "compress",
                "--model",
                "adaptive",
                "--no-exclusion",
                "--checkpoint",
                str(ckpt),
                str(src),
                str(tmp_path / "e2"),
            ]
        )
        == 1
    )
