"""Post-training int8 weight quantization for the character transformer.

Matrices (embeddings and linear layers) are stored as symmetric per-row int8 values
with one float32 scale per row; 1-D tensors (LayerNorm gains/biases) stay float32.
At load time weights are dequantized once to float32 (``q.float() * scale``), which
is an exact, deterministic operation, so compression/decompression still runs the
Gate G3 CPU float32 inference path unchanged. Only the stored model shrinks (~4x).
"""

from __future__ import annotations

from typing import Any

import torch

INT8_FORMAT = "int8-per-row-v1"
_QMAX = 127


def quantize_tensor(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D float tensor to symmetric per-row int8 values and float32 scales."""
    if weight.ndim != 2:
        raise ValueError(f"Expected a 2-D weight matrix, got shape {tuple(weight.shape)}")
    w = weight.detach().to(dtype=torch.float32, device="cpu")
    max_abs = w.abs().amax(dim=1)
    scale = torch.where(max_abs > 0, max_abs / float(_QMAX), torch.ones_like(max_abs))
    q = torch.round(w / scale[:, None]).clamp_(-_QMAX, _QMAX).to(torch.int8)
    return q, scale.to(torch.float32)


def dequantize_tensor(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Deterministically reconstruct a float32 matrix from int8 values and row scales."""
    return q.to(torch.float32) * scale.to(torch.float32)[:, None]


def quantize_state_dict(
    state_dict: dict[str, torch.Tensor], tied_keys: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Split a state dict into int8 matrices, their scales, and float32 1-D tensors."""
    q_tensors: dict[str, torch.Tensor] = {}
    scales: dict[str, torch.Tensor] = {}
    fp32: dict[str, torch.Tensor] = {}
    for key in sorted(state_dict):
        if key in tied_keys:
            continue
        tensor = state_dict[key]
        if tensor.is_floating_point() and tensor.ndim == 2:
            q_tensors[key], scales[key] = quantize_tensor(tensor)
        else:
            fp32[key] = tensor.detach().to(device="cpu").clone()
    return {"q": q_tensors, "scales": scales, "fp32": fp32, "tied_keys": list(tied_keys)}


def dequantize_state_dict(packed: dict[str, Any], tie_source: str) -> dict[str, torch.Tensor]:
    """Rebuild a float32 state dict from :func:`quantize_state_dict` output."""
    out: dict[str, torch.Tensor] = {}
    for key, q in packed["q"].items():
        out[key] = dequantize_tensor(q, packed["scales"][key])
    for key, tensor in packed["fp32"].items():
        out[key] = tensor.to(torch.float32) if tensor.is_floating_point() else tensor
    for key in packed.get("tied_keys", []):
        out[key] = out[tie_source]
    return out


def build_int8_checkpoint(ckpt: dict[str, Any]) -> dict[str, Any]:
    """Convert a float32 training checkpoint dict into a compact int8 checkpoint dict."""
    config = ckpt["config"]
    tied = ("lm_head.weight",) if config.get("tie_weights", True) else ()
    packed = quantize_state_dict(ckpt["model_state_dict"], tied_keys=tied)
    out: dict[str, Any] = {"format": INT8_FORMAT, "config": config, "packed": packed}
    if "vocab_sha256" in ckpt:
        out["vocab_sha256"] = ckpt["vocab_sha256"]
    return out
