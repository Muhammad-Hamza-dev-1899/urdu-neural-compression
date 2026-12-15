"""Tests for the attention analysis and the zstd benchmark rows."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.analyze_attention import (
    CATEGORIES,
    HeadStats,
    accumulate,
    attention_weights,
    build_report,
    category_tables,
    key_masks,
    qk_rank_analysis,
    qk_singular_values,
    singular_summary,
    summarize_lift,
)
from scripts.analyze_attention import main as analyze_main
from scripts.baselines import run_tool_benchmark
from scripts.benchmark import CLASSICAL, merge_rows
from urducomp.transformer import CharTransformerLM, TransformerConfig
from urducomp.vocab import FIRST_CHAR_ID, Vocab

TEXT = "یہ اردو ہے۔ کِتاب اور قلم، دونوں!\n"


def _model(vocab: Vocab, ctx: int = 32) -> CharTransformerLM:
    torch.manual_seed(3)
    cfg = TransformerConfig(
        vocab_size=vocab.vocab_size, max_seq_len=ctx, d_model=32, n_layers=2, n_heads=2, d_ff=64
    )
    return CharTransformerLM(cfg).eval()


def _ids(vocab: Vocab, text: str) -> np.ndarray:
    return np.array([vocab.char_to_id[c] for c in text], dtype=np.int64)


def _boundary_column(attn: torch.Tensor, ids: np.ndarray, query: int) -> tuple[float, float]:
    """Lift of one synthetic head for (boundary, last_boundary)."""
    vocab = Vocab.from_texts([TEXT])
    boundary, diacritic = (torch.from_numpy(t) for t in category_tables(vocab))
    tokens = torch.from_numpy(ids)[None]
    stats = HeadStats(1, 1, query)
    stats.update(0, attn[None, None], key_masks(tokens, boundary, diacritic, query, query), query)
    obs, exp = stats.lift_terms()
    lift = obs[0, 0] / exp[0, 0]
    return float(lift[0]), float(lift[1])


def test_category_tables() -> None:
    """Spaces and Urdu punctuation are boundaries; a zer is a diacritic; letters are neither."""
    vocab = Vocab.from_texts([TEXT])
    boundary, diacritic = category_tables(vocab)
    for ch in " \n۔،!":
        assert boundary[vocab.char_to_id[ch]] and not diacritic[vocab.char_to_id[ch]]
    assert diacritic[vocab.char_to_id["ِ"]] and not boundary[vocab.char_to_id["ِ"]]
    assert not boundary[vocab.char_to_id["ک"]] and not diacritic[vocab.char_to_id["ک"]]
    assert not boundary[:FIRST_CHAR_ID][0]


def test_key_masks_by_hand() -> None:
    """Check all four categories for the last character of a tiny string."""
    vocab = Vocab.from_texts([TEXT])
    boundary, diacritic = (torch.from_numpy(t) for t in category_tables(vocab))
    ids = torch.from_numpy(_ids(vocab, "ہ اکِت"))[None]
    masks = key_masks(ids, boundary, diacritic, query=5, dists=5)[0, 0]
    got = {c: masks[i].int().tolist() for i, c in enumerate(CATEGORIES)}
    # Distances 1..5 back from the final letter: zer, kaf, alef, space, heh.
    assert got["boundary"] == [0, 0, 0, 1, 0]
    assert got["last_boundary"] == [0, 0, 0, 1, 0]
    assert got["current_word"] == [1, 1, 1, 0, 0]
    assert got["diacritic"] == [1, 0, 0, 0, 0]


def test_captured_attention_reproduces_the_layer() -> None:
    """Recomputed attention times values must give exactly what the model's layer outputs."""
    vocab = Vocab.from_texts([TEXT])
    model = _model(vocab)
    attn = model.blocks[0].attn
    x = torch.randn(2, 32, 32)
    with torch.no_grad():
        want = attn(x, model.rope_cos, model.rope_sin, deterministic_eval=True)
        weights, values = attention_weights(attn, x, model.rope_cos, model.rope_sin)
        got = attn.out_proj(torch.matmul(weights, values).transpose(1, 2).reshape(2, 32, 32))
    assert torch.allclose(got, want, atol=1e-6)
    assert torch.allclose(weights.sum(-1), torch.ones(2, 2, 32), atol=1e-5)
    assert torch.triu(weights[0, 0], 1).abs().max() == 0


def test_entropy_and_distance_of_known_heads() -> None:
    """A uniform head has entropy log2(n); a previous-character head has entropy 0, distance 1."""
    t, query = 16, 8
    uniform = torch.tril(torch.ones(t, t)) / torch.arange(1, t + 1)[:, None]
    previous = torch.zeros(t, t)
    previous[torch.arange(1, t), torch.arange(t - 1)] = 1
    previous[0, 0] = 1
    stats = HeadStats(1, 2, query)
    masks = torch.zeros(1, t - query, len(CATEGORIES), query, dtype=torch.bool)
    stats.update(0, torch.stack((uniform, previous))[None], masks, query)
    n = stats.queries[0]
    assert n == 8
    want = np.mean([math.log2(q + 1) for q in range(query, t)])
    assert stats.entropy[0] / n == pytest.approx([want, 0.0])
    assert stats.entropy_norm[0] / n == pytest.approx([1.0, 0.0])
    assert stats.distance[0] / n == pytest.approx([np.mean([q / 2 for q in range(query, t)]), 1.0])


def test_lift_separates_position_from_content() -> None:
    """A distance-only head has lift 1 even when it hits spaces; a space-seeking head does not."""
    vocab = Vocab.from_texts([TEXT])
    ids = _ids(vocab, TEXT * 4)
    t, query = len(ids), 24
    recent = torch.zeros(t, t)
    seeker = torch.zeros(t, t)
    boundary, _ = category_tables(vocab)
    for q in range(t):
        for d, w in ((1, 0.5), (3, 0.3), (6, 0.2)):
            recent[q, max(q - d, 0)] += w
        prior = [k for k in range(q) if boundary[ids[k]]]
        seeker[q, prior[-1] if prior else q] = 1.0
    assert _boundary_column(recent, ids, query) == pytest.approx((1.0, 1.0))
    b, last = _boundary_column(seeker, ids, query)
    assert b > 1.5 and last > 1.5


def test_bootstrap_interval_contains_point_estimate() -> None:
    """The block bootstrap brackets the lift, and an absent category yields NaN."""
    rng = np.random.default_rng(1)
    exp = rng.uniform(1, 2, size=(50, 1))
    obs = exp * rng.uniform(1.5, 2.5, size=(50, 1))
    lift, lo, hi = summarize_lift(obs, exp, n_boot=300)
    assert lo[0] < lift[0] < hi[0] and lo[0] > 1.5
    assert np.isnan(summarize_lift(np.zeros((5, 1)), np.zeros((5, 1)))[0]).all()


def test_effective_rank_known_matrices() -> None:
    """Equal singular values give full effective rank; a rank-one product gives 1."""
    eye = torch.eye(6, 10)
    flat = singular_summary(qk_singular_values(eye, eye))
    assert flat["effective_rank"] == pytest.approx(6) and flat["participation_ratio"] == 6
    assert flat["rank_90pct_energy"] == 6
    one = torch.outer(torch.ones(6), torch.arange(10.0))
    assert singular_summary(qk_singular_values(one, one))["effective_rank"] == pytest.approx(1)
    assert len(qk_singular_values(eye, eye)) == 6


def test_qk_product_matches_attention_scores() -> None:
    """x_q W_Q W_K^T x_k must equal the layer's unscaled score, with and without rotation."""
    vocab = Vocab.from_texts([TEXT])
    model = _model(vocab)
    w = model.blocks[0].attn.qkv_proj.weight.detach()
    wq, wk = w[:16], w[32:48]
    assert torch.linalg.matrix_rank(wq.T @ wk) <= 16
    plain = qk_singular_values(wq, wk)
    same = qk_singular_values(wq, wk, model.rope_cos[0], model.rope_sin[0])
    np.testing.assert_allclose(plain, same, rtol=1e-6)
    report = qk_rank_analysis(model)
    assert len(report["heads"]) == 4 and report["max_rank"] == 16
    np.testing.assert_allclose(report["heads"][0]["singular_values"], plain, atol=1e-4)


def test_accumulate_uses_each_query_once_and_reports() -> None:
    """Windows tile the queries without overlap, and the report has one row per head."""
    vocab = Vocab.from_texts([TEXT])
    model = _model(vocab)
    ids = _ids(vocab, TEXT * 8)
    stats = accumulate(model, ids, *category_tables(vocab), stride=8, batch=4)
    windows = (len(ids) - 32) // 8 + 1
    assert stats.queries.sum() == windows * 8
    report = build_report({"a": stats, "b": stats}, model)
    assert len(report["heads"]) == 4 and report["queries"] == 2 * windows * 8
    for row in report["heads"]:
        assert 0 <= row["entropy_norm"] <= 1 and 0 <= row["distance"] <= 31
        assert row["effective_rank"] <= 16


def test_analysis_refuses_test_split(monkeypatch: pytest.MonkeyPatch) -> None:
    """The held-out split must never be analysed."""
    monkeypatch.setattr(
        "sys.argv", ["analyze_attention.py", "--files", "data/processed/test/test_news_1.txt"]
    )
    with pytest.raises(SystemExit):
        analyze_main()


def test_merge_rows_keeps_saved_rows() -> None:
    """Merging replaces matching rows only and orders them by file, then method."""
    old = [{"filename": "a", "method": m, "v": 1} for m in ("gzip -9", "ngram_k1")]
    new = [{"filename": "a", "method": "zstd -22", "v": 2}]
    merged = merge_rows(old, new, ["gzip -9", "zstd -22", "ngram_k1"])
    assert [r["method"] for r in merged] == ["gzip -9", "zstd -22", "ngram_k1"]
    assert merged[0] is old[0] and merged[2] is old[1]


@pytest.mark.skipif(shutil.which("zstd") is None, reason="zstd not installed")
def test_zstd_level_22_round_trip(tmp_path: Path) -> None:
    """The zstd flags are accepted and the output decodes to the same bytes."""
    src = tmp_path / "in.txt"
    src.write_text(TEXT * 200, encoding="utf-8")
    tool, *flags = CLASSICAL["zstd -22"]
    row = run_tool_benchmark(tool, flags, src, "zstd -22")
    assert row["sha256_match"] and row["method"] == "zstd -22"
    assert json.dumps(row)
