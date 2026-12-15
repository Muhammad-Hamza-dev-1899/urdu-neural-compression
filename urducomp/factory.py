"""Picklable predictor specifications shared by the CLI, benchmarks, and parallel workers.

A *spec* is a plain JSON-compatible dict such as::

    {"model": "adaptive", "checkpoint": "models/transformer_ctx256.pt", "lr": 1e-4}

``build_from_spec`` turns it into ``(predictor, model_hash, metadata, max_context)``.
Because every hash input is derived from the spec plus the checkpoint bytes, the
encoder and decoder (possibly in different processes) construct identical predictors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from urducomp.coder import Order0Model, Predictor
from urducomp.container import compute_model_hash
from urducomp.ngram import WittenBellNgramModel
from urducomp.vocab import Vocab

SPEC_MODELS = ("order0", "ngram", "transformer", "adaptive", "mixture", "mixture_gated")

ADAPT_DEFAULTS: dict[str, Any] = {
    "lr": 1e-4,
    "optimizer": "adam",
    "scope": "all",
    "update_every": 1,
    "grad_clip": 1.0,
}
GATED_DEFAULTS: dict[str, Any] = {"mix_lr": 0.02, "n_buckets": 6}


def _transformer(spec: dict[str, Any], vocab: Vocab, adaptive: bool) -> tuple[Any, bytes, dict]:
    if not spec.get("checkpoint"):
        raise ValueError(f"spec model {spec['model']!r} requires a 'checkpoint'")
    ckpt = Path(spec["checkpoint"])
    if adaptive:
        from urducomp.adaptive import AdaptiveTransformerPredictor

        kwargs = {k: spec.get(k, v) for k, v in ADAPT_DEFAULTS.items()}
        return AdaptiveTransformerPredictor.from_checkpoint(ckpt, vocab, **kwargs)
    from urducomp.transformer import TransformerPredictor

    return TransformerPredictor.from_checkpoint(ckpt, vocab)


def normalize_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Fill defaults so that logically identical specs hash identically."""
    model = spec.get("model")
    if model not in SPEC_MODELS:
        raise ValueError(f"Unknown spec model {model!r}; expected one of {SPEC_MODELS}")
    out: dict[str, Any] = {"model": model}
    if model in ("ngram", "mixture", "mixture_gated"):
        out["order"] = int(spec.get("order", 5))
    if model in ("transformer", "adaptive", "mixture", "mixture_gated"):
        out["checkpoint"] = str(spec["checkpoint"]) if spec.get("checkpoint") else None
    if model == "adaptive" or (model == "mixture_gated" and spec.get("adaptive", False)):
        for k, v in ADAPT_DEFAULTS.items():
            out[k] = spec.get(k, v)
    if model == "mixture_gated":
        out["adaptive"] = bool(spec.get("adaptive", False))
        for k, v in GATED_DEFAULTS.items():
            out[k] = spec.get(k, v)
    return out


def build_from_spec(
    spec: dict[str, Any], vocab: Vocab
) -> tuple[Predictor, bytes, dict[str, Any], int]:
    """Instantiate ``(predictor, model_hash, metadata, max_context)`` from a spec dict."""
    spec = normalize_spec(spec)
    model = spec["model"]
    vocab_sha = vocab.sha256()

    if model == "order0":
        pred = Order0Model(vocab.vocab_size)
        cfg = {"vocab_sha256": vocab_sha, "vocab_size": vocab.vocab_size}
        return pred, compute_model_hash("order0", cfg), cfg, 0

    if model == "ngram":
        ng = WittenBellNgramModel(vocab.vocab_size, order=spec["order"], exclusion=True)
        cfg = {**ng.config_dict(), "vocab_sha256": vocab_sha, "primed": False}
        return ng, compute_model_hash("ngram", cfg), cfg, ng.order

    if model in ("transformer", "adaptive"):
        pred, m_hash, cfg = _transformer(spec, vocab, adaptive=(model == "adaptive"))
        return pred, m_hash, cfg, pred.max_context

    from urducomp.mixture import MixturePredictor

    adaptive_tf = model == "mixture_gated" and spec["adaptive"]
    tf_pred, tf_hash, tf_cfg = _transformer(spec, vocab, adaptive=adaptive_tf)
    ng = WittenBellNgramModel(vocab.vocab_size, order=spec["order"], exclusion=True)
    if model == "mixture":
        mix = MixturePredictor(tf_pred, ng)
    else:
        mix = MixturePredictor(
            tf_pred, ng, mode="gated", lr=spec["mix_lr"], n_buckets=spec["n_buckets"]
        )
    cfg = {
        "transformer": tf_cfg,
        "ngram": ng.config_dict(),
        "mix": mix.config_dict(),
        "vocab_sha256": vocab_sha,
    }
    return mix, compute_model_hash(model, cfg, extra_bytes=tf_hash), cfg, mix.max_context
