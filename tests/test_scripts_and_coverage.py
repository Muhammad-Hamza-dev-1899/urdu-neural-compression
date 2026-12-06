"""Tests covering CLI branches, scripts smoke checks, and remaining codec edge paths."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.benchmark import compute_fair_comparison, model_size_breakdown
from scripts.demo import run_demo
from scripts.plot_results import (
    plot_bpc_comparison,
    plot_ngram_ablation,
    plot_speed_vs_bpc,
    plot_training_curves,
    plot_transformer_ctx_ablation,
)
from scripts.train_transformer import main as train_main
from scripts.verify_report import verify_markdown_tables
from urducomp.cli import main as cli_main
from urducomp.coder import quantize_probs
from urducomp.container import ContainerError, pack_container, unpack_container
from urducomp.transformer import CharTransformerLM, TransformerConfig, TransformerPredictor
from urducomp.vocab import Vocab


def test_quantize_probs_edge_cases() -> None:
    """Cover non-finite/zero probability normalization and invalid shape/budget checks."""
    freqs = quantize_probs([float("nan"), -1.0, 0.0, 0.0], total=16)
    assert int(freqs.sum()) == 16
    assert np.all(freqs == 4)

    with pytest.raises(ValueError, match="1D"):
        quantize_probs(np.ones((2, 2)))
    with pytest.raises(ValueError, match=">= 1"):
        quantize_probs([])
    with pytest.raises(ValueError, match="MAX_TOTAL"):
        quantize_probs([0.5, 0.5], total=100_000)
    with pytest.raises(ValueError, match="exceeds"):
        quantize_probs([0.25] * 4, total=2)


def test_container_edge_errors() -> None:
    """Cover short/corrupt/unsupported container errors."""
    with pytest.raises(ContainerError, match="too small"):
        unpack_container(b"URDC")
    with pytest.raises(ValueError, match="32 raw bytes"):
        pack_container(b"abc", b"123", "order0", b"short")

    blob = pack_container(b"abc", b"123", "order0", b"\x11" * 32, {"k": 1})
    bad_ver = blob[:4] + b"\x99" + blob[5:]
    with pytest.raises(ContainerError, match="Unsupported container version"):
        unpack_container(bad_ver)


def test_cli_order0_and_error_paths(tmp_path: Path) -> None:
    """Exercise order0 CLI path, missing file, and invalid transformer args."""
    in_f = tmp_path / "in.txt"
    in_f.write_text("اردو 123 hello", encoding="utf-8")
    uc_f = tmp_path / "out.uc"
    dec_f = tmp_path / "dec.txt"
    v_f = tmp_path / "vocab.json"
    Vocab.from_texts(["اردو 123 hello"]).save(v_f)

    assert (
        cli_main(["compress", "--model", "order0", "--vocab", str(v_f), str(in_f), str(uc_f)]) == 0
    )
    assert cli_main(["decompress", str(uc_f), str(dec_f)]) == 0
    assert dec_f.read_bytes() == in_f.read_bytes()

    # Transformer without checkpoint must fail cleanly
    assert cli_main(["compress", "--model", "transformer", str(in_f), str(uc_f)]) == 1
    assert cli_main(["compress", str(tmp_path / "missing.txt"), str(uc_f)]) == 1


def test_train_smoke_cli_demo_plot_and_verify_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise tiny training smoke test, transformer CLI, demo, plotting, and report verify."""
    train_f = tmp_path / "train.txt"
    val_f = tmp_path / "val.txt"
    sample = "پاکستان میں اردو ادب اور سائنس کی ترقی۔\n" * 30
    train_f.write_text(sample, encoding="utf-8")
    val_f.write_text(sample, encoding="utf-8")

    vocab = Vocab.from_train_file(train_f, min_freq=1)
    vocab_f = tmp_path / "vocab.json"
    vocab.save(vocab_f)

    ckpt_64 = tmp_path / "tf_ctx64.pt"
    ckpt_256 = tmp_path / "tf_ctx256.pt"
    hist_prefix = tmp_path / "results" / "train_ctx64"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_transformer.py",
            "--train-file",
            str(train_f),
            "--val-file",
            str(val_f),
            "--vocab",
            str(vocab_f),
            "--out-ckpt",
            str(ckpt_64),
            "--history-prefix",
            str(hist_prefix),
            "--ctx",
            "64",
            "--d-model",
            "32",
            "--n-layers",
            "1",
            "--n-heads",
            "2",
            "--d-ff",
            "64",
            "--batch-size",
            "4",
            "--steps-per-epoch",
            "2",
            "--smoke-test",
        ],
    )
    assert train_main() == 0
    assert ckpt_64.is_file()
    ckpt_256.write_bytes(ckpt_64.read_bytes())

    # CLI compress/decompress with transformer checkpoint
    in_f = tmp_path / "mini.txt"
    in_f.write_text("پاکستان اردو۔\n", encoding="utf-8")
    uc_f = tmp_path / "mini.uc"
    out_f = tmp_path / "mini_back.txt"
    assert (
        cli_main(
            [
                "compress",
                "--model",
                "transformer",
                "--checkpoint",
                str(ckpt_64),
                "--vocab",
                str(vocab_f),
                str(in_f),
                str(uc_f),
            ]
        )
        == 0
    )
    assert cli_main(["decompress", str(uc_f), str(out_f)]) == 0
    assert out_f.read_bytes() == in_f.read_bytes()

    # Demo end-to-end
    demo_rows = run_demo(in_f.read_bytes(), vocab_f, ckpt_64, ckpt_256)
    assert len(demo_rows) >= 5
    assert all(r["match"] for r in demo_rows)

    # Benchmark summary helpers, plotting, and verify_report
    results_dir = tmp_path / "results"
    bench_rows = [
        {
            "filename": "test_combined.txt",
            "method": "bzip2 -9",
            "orig_bytes": 1000,
            "num_chars": 500,
            "compressed_bytes": 300,
            "bpc": 4.8,
            "compress_kbps": 1000.0,
        },
        {
            "filename": "test_combined.txt",
            "method": "ngram_k1",
            "orig_bytes": 1000,
            "num_chars": 500,
            "compressed_bytes": 280,
            "bpc": 4.48,
            "compress_kbps": 50.0,
        },
        {
            "filename": "test_combined.txt",
            "method": "ngram_k5",
            "orig_bytes": 1000,
            "num_chars": 500,
            "compressed_bytes": 250,
            "bpc": 4.0,
            "compress_kbps": 40.0,
        },
        {
            "filename": "test_combined.txt",
            "method": "transformer_ctx64",
            "orig_bytes": 1000,
            "num_chars": 500,
            "compressed_bytes": 200,
            "bpc": 3.2,
            "compress_kbps": 2.0,
        },
    ]
    (results_dir / "benchmark_test.json").write_text(
        json.dumps({"rows": bench_rows}), encoding="utf-8"
    )
    (results_dir / "ablations.json").write_text(
        json.dumps(
            {
                "ngram_orders": [bench_rows[1], bench_rows[2]],
                "transformer_context": [bench_rows[3]],
            }
        ),
        encoding="utf-8",
    )
    fair = compute_fair_comparison(bench_rows, vocab_f, ckpt_64, ckpt_256, tmp_path / "none.ucng")
    assert len(fair) == 4
    assert (
        model_size_breakdown("ngram_k5", vocab_f, ckpt_64, ckpt_256, tmp_path / "none")["fp32"] == 0
    )

    fig_dir = tmp_path / "figs"
    fig_dir.mkdir()
    plot_bpc_comparison(results_dir / "benchmark_test.json", fig_dir)
    plot_ngram_ablation(
        results_dir / "ablations.json", results_dir / "benchmark_test.json", fig_dir
    )
    plot_transformer_ctx_ablation(results_dir / "ablations.json", fig_dir)
    plot_speed_vs_bpc(results_dir / "benchmark_test.json", fig_dir)
    plot_training_curves(results_dir, fig_dir)
    assert len(list(fig_dir.glob("*.png"))) == 5

    report_md = tmp_path / "REPORT.md"
    report_md.write_text("| Method | bpc |\n|---|---|\n| ngram_k5 | 4.0 |\n", encoding="utf-8")
    assert verify_markdown_tables(report_md, results_dir) == []
    report_md.write_text("| Method | bpc |\n|---|---|\n| ngram_k5 | 9.9999 |\n", encoding="utf-8")
    assert len(verify_markdown_tables(report_md, results_dir)) == 1
    report_md.write_text(
        "| Method | Comp (KB/s) |\n|---|---|\n| ngram_k5 | 38.0 |\n", encoding="utf-8"
    )
    assert verify_markdown_tables(report_md, results_dir) == []
    report_md.write_text(
        "| Method | Comp (KB/s) |\n|---|---|\n| ngram_k5 | 999999.0 |\n", encoding="utf-8"
    )
    assert len(verify_markdown_tables(report_md, results_dir)) == 1


def test_transformer_double_get_freqs_and_reset() -> None:
    """Verify repeated get_freqs without update and reset() work deterministically."""
    torch.manual_seed(0)
    vocab = Vocab.from_texts(["اردو abc"])
    cfg = TransformerConfig(
        vocab_size=vocab.vocab_size,
        max_seq_len=16,
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        dropout=0.0,
    )
    pred = TransformerPredictor(CharTransformerLM(cfg))
    f1 = pred.get_freqs([])
    f2 = pred.get_freqs([])
    assert np.array_equal(f1, f2)
    pred.reset()
    f3 = pred.get_freqs([])
    assert np.array_equal(f1, f3)
