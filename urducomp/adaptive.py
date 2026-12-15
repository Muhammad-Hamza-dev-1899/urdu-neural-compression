"""Dynamic evaluation: a character transformer that keeps learning while it compresses.

``AdaptiveTransformerPredictor`` extends :class:`TransformerPredictor` with online
gradient updates (Krause et al., 2018, "Dynamic Evaluation of Neural Sequence Models").
Every time the rolling KV cache slides, the model takes one optimizer step on the
characters it has just coded, using only symbols that the decoder has already
reconstructed. Encoder and decoder therefore perform the identical sequence of
CPU float32 forward/backward passes and parameter updates, so probabilities stay
bit-identical and decoding remains lossless.

Determinism relies on the same Gate G3 settings as static inference (CPU, float32,
``torch.set_num_threads(1)``, ``torch.use_deterministic_algorithms(True)``, no
dropout) plus a fixed, non-``foreach`` optimizer implementation.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from urducomp.container import compute_model_hash
from urducomp.transformer import (
    CharTransformerLM,
    TransformerPredictor,
    enforce_cpu_determinism,
)
from urducomp.vocab import Vocab

ADAPT_SCOPES = ("all", "norms_head", "last_block")
ADAPT_OPTIMIZERS = ("adam", "sgd")


def _select_params(model: CharTransformerLM, scope: str) -> list[torch.nn.Parameter]:
    """Return the deterministic, de-duplicated list of parameters adapted online."""
    if scope == "all":
        candidates = list(model.parameters())
    elif scope == "norms_head":
        # Tied embedding/LM head + every LayerNorm (cheap, low-variance adaptation).
        candidates = [model.tok_emb.weight, model.ln_f.weight, model.ln_f.bias]
        for block in model.blocks:
            candidates.extend([block.ln1.weight, block.ln1.bias, block.ln2.weight, block.ln2.bias])
    elif scope == "last_block":
        candidates = [model.tok_emb.weight, model.ln_f.weight, model.ln_f.bias]
        candidates.extend(model.blocks[-1].parameters())
    else:
        raise ValueError(f"Unknown adaptation scope {scope!r}; expected one of {ADAPT_SCOPES}")
    seen: set[int] = set()
    unique: list[torch.nn.Parameter] = []
    for p in candidates:
        if id(p) not in seen:
            seen.add(id(p))
            unique.append(p)
    return unique


class AdaptiveTransformerPredictor(TransformerPredictor):
    """Transformer predictor with deterministic online (dynamic-evaluation) weight updates.

    Adaptation happens only at cache-slide boundaries, where the parent class already
    re-prefills the KV cache. Taking the gradient step immediately before that prefill
    means the refreshed cache is computed with the updated weights, so no stale keys or
    values are ever mixed with new parameters.
    """

    def __init__(
        self,
        model: CharTransformerLM,
        keep_fraction: float = 0.75,
        lr: float = 1e-4,
        optimizer: str = "adam",
        scope: str = "all",
        update_every: int = 1,
        grad_clip: float = 1.0,
    ) -> None:
        """Wrap a trained model and configure the online optimizer."""
        super().__init__(model, keep_fraction=keep_fraction)
        if optimizer not in ADAPT_OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {ADAPT_OPTIMIZERS}, got {optimizer!r}")
        if update_every < 1:
            raise ValueError("update_every must be >= 1")
        if lr < 0.0:
            raise ValueError("lr must be >= 0")
        self.lr = float(lr)
        self.optimizer_name = optimizer
        self.scope = scope
        self.update_every = int(update_every)
        self.grad_clip = float(grad_clip)

        self._initial_state = copy.deepcopy(self.model.state_dict())
        self._params = _select_params(self.model, scope)
        for p in self._params:
            p.requires_grad_(True)
        self._opt = self._make_optimizer()
        self._new_since_adapt = 0
        self._slides_since_adapt = 0
        self.num_updates = 0

    def _make_optimizer(self) -> torch.optim.Optimizer:
        if self.optimizer_name == "adam":
            return torch.optim.Adam(
                self._params, lr=self.lr, betas=(0.9, 0.999), eps=1e-8, foreach=False
            )
        return torch.optim.SGD(self._params, lr=self.lr, momentum=0.0, foreach=False)

    def adapt_config(self) -> dict[str, Any]:
        """Return the online-learning configuration bound into the container model hash."""
        return {
            "lr": self.lr,
            "optimizer": self.optimizer_name,
            "scope": self.scope,
            "update_every": self.update_every,
            "grad_clip": self.grad_clip,
        }

    def reset(self) -> None:
        """Restore the original checkpoint weights, optimizer state, and stream state."""
        super().reset()
        with torch.no_grad():
            self.model.load_state_dict(self._initial_state)
        self._opt = self._make_optimizer()
        self._new_since_adapt = 0
        self._slides_since_adapt = 0
        self.num_updates = 0

    def update(self, symbol: int) -> None:
        """Advance stream state and count symbols not yet used for adaptation."""
        super().update(symbol)
        self._new_since_adapt += 1

    def _adapt(self, window: list[int]) -> None:
        """Take one deterministic optimizer step on the most recent coded symbols."""
        n_new = min(self._new_since_adapt, len(window) - 1)
        if n_new < 1 or self.lr == 0.0:
            self._new_since_adapt = 0
            return
        inp = torch.tensor([window[:-1]], dtype=torch.long, device="cpu")
        tgt = torch.tensor(window[1:], dtype=torch.long, device="cpu")
        with torch.enable_grad():
            logits, _ = self.model(inp)
            loss = F.cross_entropy(logits[0, -n_new:, :], tgt[-n_new:])
            self._opt.zero_grad(set_to_none=True)
            loss.backward()
            if self.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(self._params, self.grad_clip, foreach=False)
            self._opt.step()
        self._new_since_adapt = 0
        self.num_updates += 1

    @torch.inference_mode(False)
    def _prefill(self, tokens: list[int]) -> torch.Tensor:
        """Adapt on the full window (every ``update_every`` slides), then refill the cache."""
        if self._cache_len >= self.max_context:
            self._slides_since_adapt += 1
            if self._slides_since_adapt >= self.update_every:
                self._adapt(list(self._raw_context))
                self._slides_since_adapt = 0
        with torch.inference_mode():
            return TransformerPredictor._prefill(self, tokens)

    @classmethod
    def from_checkpoint(  # type: ignore[override]
        cls,
        checkpoint_path: Path,
        vocab: Vocab,
        keep_fraction: float = 0.75,
        lr: float = 1e-4,
        optimizer: str = "adam",
        scope: str = "all",
        update_every: int = 1,
        grad_clip: float = 1.0,
    ) -> tuple[AdaptiveTransformerPredictor, bytes, dict[str, Any]]:
        """Load a checkpoint (fp32 or int8) and bind the adaptation config into the hash."""
        enforce_cpu_determinism()
        base, _base_hash, meta_cfg = TransformerPredictor.from_checkpoint(
            checkpoint_path, vocab, keep_fraction=keep_fraction
        )
        predictor = cls(
            base.model,
            keep_fraction=keep_fraction,
            lr=lr,
            optimizer=optimizer,
            scope=scope,
            update_every=update_every,
            grad_clip=grad_clip,
        )
        meta = {**meta_cfg, "adapt": predictor.adapt_config()}
        m_hash = compute_model_hash("transformer_adaptive", meta, extra_bytes=_base_hash)
        return predictor, m_hash, meta
