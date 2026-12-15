"""From-scratch decoder-only PyTorch character transformer and deterministic CPU predictor."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from urducomp.coder import MAX_TOTAL, quantize_probs
from urducomp.container import compute_model_hash
from urducomp.vocab import EOF_ID, Vocab


@dataclass(frozen=True)
class TransformerConfig:
    """Configuration for the from-scratch character-level decoder-only transformer."""

    vocab_size: int
    max_seq_len: int = 256
    d_model: int = 224
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 896
    dropout: float = 0.1
    rope_theta: float = 10000.0
    tie_weights: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize config to JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TransformerConfig:
        """Reconstruct config from dictionary."""
        return cls(**data)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary positional embeddings to [B, H, T, D] tensor."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE and optional KV cache."""

    def __init__(self, config: TransformerConfig) -> None:
        """Initialize attention projection layers."""
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")

        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout_p = config.dropout
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
        pos_offset: int = 0,
        deterministic_eval: bool = False,
    ) -> torch.Tensor:
        """Run forward pass supporting training (full seq) and cached CPU inference."""
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(d_model, dim=-1)

        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        cos_slice = cos[pos_offset : pos_offset + seq_len].unsqueeze(0).unsqueeze(0)
        sin_slice = sin[pos_offset : pos_offset + seq_len].unsqueeze(0).unsqueeze(0)
        q = apply_rope(q, cos_slice, sin_slice)
        k = apply_rope(k, cos_slice, sin_slice)

        if k_cache is not None and v_cache is not None:
            end_pos = pos_offset + seq_len
            k_cache[:bsz, :, pos_offset:end_pos, :] = k
            v_cache[:bsz, :, pos_offset:end_pos, :] = v
            k_full = k_cache[:bsz, :, :end_pos, :]
            v_full = v_cache[:bsz, :, :end_pos, :]
        else:
            k_full = k
            v_full = v

        if deterministic_eval or (k_cache is not None and seq_len == 1):
            scores = torch.matmul(q, k_full.transpose(-2, -1)) * self.scale
            if seq_len > 1:
                total_len = k_full.shape[-2]
                mask = torch.triu(
                    torch.ones(seq_len, total_len, dtype=torch.bool, device=x.device),
                    diagonal=pos_offset + 1,
                )
                scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            attn = F.softmax(scores, dim=-1)
            out = torch.matmul(attn, v_full)
        else:
            out = F.scaled_dot_product_attention(
                q,
                k_full,
                v_full,
                attn_mask=None,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=(pos_offset == 0 and k_cache is None),
            )

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.resid_dropout(self.out_proj(out))


class TransformerBlock(nn.Module):
    """Pre-LN decoder transformer block with GELU feedforward network."""

    def __init__(self, config: TransformerConfig) -> None:
        """Initialize LayerNorms, causal self-attention, and MLP."""
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.fc1 = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.fc2 = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.mlp_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
        pos_offset: int = 0,
        deterministic_eval: bool = False,
    ) -> torch.Tensor:
        """Apply attention and feedforward residual sublayers."""
        x = x + self.attn(
            self.ln1(x),
            cos,
            sin,
            k_cache=k_cache,
            v_cache=v_cache,
            pos_offset=pos_offset,
            deterministic_eval=deterministic_eval,
        )
        h = self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x + self.mlp_dropout(h)


class CharTransformerLM(nn.Module):
    """Decoder-only character-level transformer trained strictly from scratch."""

    def __init__(self, config: TransformerConfig) -> None:
        """Construct embeddings, stacked decoder blocks, and output projection."""
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        head_dim = config.d_model // config.n_heads
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim))
        )
        positions = torch.arange(config.max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        self.register_buffer("rope_cos", torch.cos(freqs), persistent=False)
        self.register_buffer("rope_sin", torch.sin(freqs), persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        """Return count of unique learnable parameters."""
        return sum(p.numel() for p in {id(p): p for p in self.parameters()}.values())

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass returning logits [B, T, V] and optional cross-entropy loss (nats)."""
        _bsz, seq_len = idx.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len={self.config.max_seq_len}"
            )
        x = self.emb_dropout(self.tok_emb(idx))
        cos = self.rope_cos
        sin = self.rope_sin
        for block in self.blocks:
            x = block(x, cos, sin, deterministic_eval=not self.training)
        logits = self.lm_head(self.ln_f(x))

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def forward_cached(
        self,
        idx: torch.Tensor,
        k_caches: torch.Tensor,
        v_caches: torch.Tensor,
        pos_offset: int,
    ) -> torch.Tensor:
        """Deterministic CPU eval step updating pre-allocated KV cache in-place."""
        x = self.tok_emb(idx)
        cos = self.rope_cos
        sin = self.rope_sin
        for layer_idx, block in enumerate(self.blocks):
            x = block(
                x,
                cos,
                sin,
                k_cache=k_caches[layer_idx],
                v_cache=v_caches[layer_idx],
                pos_offset=pos_offset,
                deterministic_eval=True,
            )
        return self.lm_head(self.ln_f(x[:, -1, :]))


def enforce_cpu_determinism() -> None:
    """Enforce mandatory CPU single-thread float32 deterministic settings (Gate G3)."""
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    if not torch.are_deterministic_algorithms_enabled():
        torch.use_deterministic_algorithms(True)


class TransformerPredictor:
    """Deterministic CPU float32 Predictor wrapper with rolling KV cache for arithmetic coding."""

    def __init__(
        self,
        model: CharTransformerLM,
        keep_fraction: float = 0.75,
    ) -> None:
        """Wrap trained CharTransformerLM in CPU float32 deterministic eval mode."""
        enforce_cpu_determinism()
        self.model = model.to(device="cpu", dtype=torch.float32)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        self.config = model.config
        self.vocab_size = self.config.vocab_size
        self.max_context = self.config.max_seq_len
        self.keep_len = max(1, min(self.max_context - 1, int(self.max_context * keep_fraction)))

        head_dim = self.config.d_model // self.config.n_heads
        self._k_caches = torch.zeros(
            (self.config.n_layers, self.config.n_heads, self.max_context, head_dim),
            dtype=torch.float32,
            device="cpu",
        )
        self._v_caches = torch.zeros_like(self._k_caches)

        # Pre-extract weight tensors for fast functional single-token step (zero nn.Module overhead)
        self._tok_emb_w = self.model.tok_emb.weight
        self._lm_head_w = self.model.lm_head.weight
        self._ln_f_w = self.model.ln_f.weight
        self._ln_f_b = self.model.ln_f.bias
        self._cos = self.model.rope_cos
        self._sin = self.model.rope_sin
        self._norm_shape = (self.config.d_model,)
        self._scale = 1.0 / math.sqrt(head_dim)
        self._layer_params = [
            (
                b.ln1.weight,
                b.ln1.bias,
                b.attn.qkv_proj.weight,
                b.attn.out_proj.weight,
                b.ln2.weight,
                b.ln2.bias,
                b.fc1.weight,
                b.fc2.weight,
            )
            for b in self.model.blocks
        ]

        self._raw_context: list[int] = []
        self._cache_len: int = 0
        self._pending_token: int | None = EOF_ID
        self._cached_freqs: np.ndarray | None = None

    def reset(self) -> None:
        """Reset KV cache and sequential state for a fresh stream."""
        self._raw_context.clear()
        self._cache_len = 0
        self._pending_token = EOF_ID
        self._cached_freqs = None

    @torch.inference_mode()
    def _logits_to_freqs(self, logits_1d: torch.Tensor) -> np.ndarray:
        probs = F.softmax(logits_1d.to(dtype=torch.float32), dim=-1).numpy()
        return quantize_probs(probs, MAX_TOTAL)

    @torch.inference_mode()
    def _prefill(self, tokens: list[int]) -> torch.Tensor:
        self._k_caches.zero_()
        self._v_caches.zero_()
        inp = torch.tensor([tokens], dtype=torch.long, device="cpu")
        logits = self.model.forward_cached(
            inp,
            self._k_caches.unsqueeze(1),
            self._v_caches.unsqueeze(1),
            pos_offset=0,
        )
        self._cache_len = len(tokens)
        self._pending_token = None
        return logits[0]

    @torch.inference_mode()
    def _step(self, token: int) -> torch.Tensor:
        d_model = self.config.d_model
        n_heads = self.config.n_heads
        head_dim = d_model // n_heads
        half_dim = head_dim // 2
        pos = self._cache_len
        end_pos = pos + 1

        x = self._tok_emb_w[token]
        cos_t = self._cos[pos]
        sin_t = self._sin[pos]

        for l_idx, (
            ln1_w,
            ln1_b,
            qkv_w,
            out_w,
            ln2_w,
            ln2_b,
            fc1_w,
            fc2_w,
        ) in enumerate(self._layer_params):
            hn = F.layer_norm(x, self._norm_shape, ln1_w, ln1_b)
            q, k, v = F.linear(hn, qkv_w).split(d_model, dim=-1)
            q2 = q.view(n_heads, half_dim, 2)
            k2 = k.view(n_heads, half_dim, 2)
            qr = torch.stack(
                (q2[..., 0] * cos_t - q2[..., 1] * sin_t, q2[..., 0] * sin_t + q2[..., 1] * cos_t),
                dim=-1,
            ).view(n_heads, 1, head_dim)
            kr = torch.stack(
                (k2[..., 0] * cos_t - k2[..., 1] * sin_t, k2[..., 0] * sin_t + k2[..., 1] * cos_t),
                dim=-1,
            ).view(n_heads, head_dim)

            kc = self._k_caches[l_idx]
            vc = self._v_caches[l_idx]
            kc[:, pos, :] = kr
            vc[:, pos, :] = v.view(n_heads, head_dim)

            scores = torch.bmm(qr, kc[:, :end_pos, :].transpose(-2, -1)) * self._scale
            attn = F.softmax(scores, dim=-1)
            attn_out = torch.bmm(attn, vc[:, :end_pos, :]).view(d_model)

            x = x + F.linear(attn_out, out_w)
            hn2 = F.layer_norm(x, self._norm_shape, ln2_w, ln2_b)
            x = x + F.linear(F.gelu(F.linear(hn2, fc1_w)), fc2_w)

        logits = F.linear(
            F.layer_norm(x, self._norm_shape, self._ln_f_w, self._ln_f_b),
            self._lm_head_w,
        )
        self._cache_len = end_pos
        self._pending_token = None
        return logits

    def get_freqs(self, context: Sequence[int]) -> np.ndarray:
        """Return deterministic quantized integer frequencies for next symbol given context."""
        enforce_cpu_determinism()
        tail = [int(x) for x in context[-self.max_context :]]

        # Fast cached path when called sequentially during encode/decode
        if tail == self._raw_context[-self.max_context :]:
            if self._cached_freqs is not None:
                return self._cached_freqs
            if self._pending_token is None:
                # Reached only on rare redundant call; fall back to stateless
                pass
            elif self._cache_len < self.max_context:
                logits = self._step(self._pending_token)
                self._cached_freqs = self._logits_to_freqs(logits)
                return self._cached_freqs
            else:
                keep_tokens = self._raw_context[-self.keep_len :]
                logits = self._prefill(keep_tokens)
                self._cached_freqs = self._logits_to_freqs(logits)
                return self._cached_freqs

        # General stateless fallback for arbitrary out-of-order context queries
        seq = tail if tail else [EOF_ID]
        with torch.inference_mode():
            inp = torch.tensor([seq], dtype=torch.long, device="cpu")
            logits, _ = self.model(inp)
            return self._logits_to_freqs(logits[0, -1, :])

    def update(self, symbol: int) -> None:
        """Advance rolling context state with observed symbol ID."""
        sym = int(symbol)
        self._raw_context.append(sym)
        if len(self._raw_context) > self.max_context:
            del self._raw_context[0]
        self._pending_token = sym
        self._cached_freqs = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        vocab: Vocab,
        keep_fraction: float = 0.75,
    ) -> tuple[TransformerPredictor, bytes, dict[str, Any]]:
        """Load trained checkpoint deterministically on CPU and compute model hash."""
        enforce_cpu_determinism()
        ckpt_bytes = checkpoint_path.read_bytes()
        ckpt_sha = hashlib.sha256(ckpt_bytes).digest()
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        config = TransformerConfig.from_dict(ckpt["config"])
        if config.vocab_size != vocab.vocab_size:
            raise ValueError(
                f"Checkpoint vocab_size={config.vocab_size} != vocab.vocab_size={vocab.vocab_size}"
            )
        if "vocab_sha256" in ckpt and ckpt["vocab_sha256"] != vocab.sha256():
            raise ValueError("Checkpoint vocab_sha256 does not match loaded vocabulary.")

        model = CharTransformerLM(config)
        if ckpt.get("format") is not None:
            from urducomp.quantize import INT8_FORMAT, dequantize_state_dict

            if ckpt["format"] != INT8_FORMAT:
                raise ValueError(f"Unsupported checkpoint format {ckpt['format']!r}")
            state = dequantize_state_dict(ckpt["packed"], tie_source="tok_emb.weight")
        else:
            state = ckpt["model_state_dict"]
        model.load_state_dict(state)
        predictor = cls(model, keep_fraction=keep_fraction)

        meta_cfg = {
            "config": config.to_dict(),
            "vocab_sha256": vocab.sha256(),
            "keep_fraction": keep_fraction,
        }
        m_hash = compute_model_hash("transformer", meta_cfg, extra_bytes=ckpt_sha)
        return predictor, m_hash, meta_cfg
