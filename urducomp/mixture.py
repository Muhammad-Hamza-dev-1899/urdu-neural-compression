"""Online mixtures of the character Transformer and the adaptive n-gram model.

Two mixing rules share one class:

* ``mode="scalar"`` (default, the original M4 rule kept for exact reproducibility of the
  published results): a single convex log-linear weight ``alpha = sigmoid(w)`` updated with
  the *unnormalized* gradient ``alpha(1-alpha)(log p_tf(s) - log p_ng(s))``. That gradient
  omits the log-partition term, so it drifts toward whichever expert scored the observed
  symbol higher and rarely finds a useful blend.
* ``mode="gated"`` (extension): a gated product of experts. The weight pair
  ``(w_tf, w_ng)`` is selected from a small table indexed by a *confidence context*
  (bucketed max-probability of each expert), and the mixed distribution is
  ``p(x) ∝ p_tf(x)^w_tf * p_ng(x)^w_ng``. Weights follow the exact gradient of
  ``log p(s)`` *including* the normalizer: ``d/dw_tf = log p_tf(s) - E_p[log p_tf]``.

All arithmetic uses deterministic float64 NumPy on the already-quantized integer tables of
both experts, so encoder and decoder compute identical mixtures.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from urducomp.coder import MAX_TOTAL, quantize_probs
from urducomp.ngram import WittenBellNgramModel
from urducomp.transformer import TransformerPredictor

MIX_MODES = ("scalar", "gated")


def _confidence_bucket(freqs: np.ndarray, n_buckets: int) -> int:
    """Map an expert's max quantized probability onto one of ``n_buckets`` bins."""
    p_max = float(freqs.max()) / float(MAX_TOTAL)
    return min(n_buckets - 1, int(p_max * n_buckets))


class MixturePredictor:
    """Online mixture of a TransformerPredictor and a WittenBellNgramModel."""

    def __init__(
        self,
        transformer: TransformerPredictor,
        ngram: WittenBellNgramModel,
        init_logit: float = 1.0,
        lr: float = 0.05,
        mode: str = "scalar",
        n_buckets: int = 6,
        init_weights: tuple[float, float] = (1.0, 0.0),
        weight_bounds: tuple[float, float] = (-0.5, 2.0),
    ) -> None:
        """Initialize the mixture with matched-vocabulary experts."""
        if transformer.vocab_size != ngram.vocab_size:
            raise ValueError(
                f"Vocabulary size mismatch: transformer={transformer.vocab_size} "
                f"vs ngram={ngram.vocab_size}"
            )
        if mode not in MIX_MODES:
            raise ValueError(f"mode must be one of {MIX_MODES}, got {mode!r}")
        if n_buckets < 1:
            raise ValueError("n_buckets must be >= 1")
        self.transformer = transformer
        self.ngram = ngram
        self.vocab_size = transformer.vocab_size
        self.max_context = max(transformer.max_context, ngram.order)
        self.mode = mode
        self.lr = float(lr)
        self.init_logit = float(init_logit)
        self.n_buckets = int(n_buckets)
        self.init_weights = (float(init_weights[0]), float(init_weights[1]))
        self.weight_bounds = (float(weight_bounds[0]), float(weight_bounds[1]))

        self.logit_w = self.init_logit
        self._weights = np.tile(
            np.asarray(self.init_weights, dtype=np.float64), (self.n_buckets * self.n_buckets, 1)
        )
        self._last_log_tf: np.ndarray | None = None
        self._last_log_ng: np.ndarray | None = None
        self._last_probs: np.ndarray | None = None
        self._last_bucket: int = 0
        self._cached_freqs: np.ndarray | None = None

    def config_dict(self) -> dict[str, Any]:
        """Return the mixing configuration bound into the container model hash."""
        if self.mode == "scalar":
            return {"mode": "scalar", "init_logit": self.init_logit, "lr": self.lr}
        return {
            "mode": "gated",
            "lr": self.lr,
            "n_buckets": self.n_buckets,
            "init_weights": list(self.init_weights),
            "weight_bounds": list(self.weight_bounds),
        }

    def reset(self) -> None:
        """Reset both sub-predictors and mixture state."""
        self.transformer.reset()
        self.ngram.reset_history()
        self.logit_w = self.init_logit
        self._weights[:] = np.asarray(self.init_weights, dtype=np.float64)
        self._last_log_tf = None
        self._last_log_ng = None
        self._last_probs = None
        self._cached_freqs = None

    def get_freqs(self, context: Sequence[int]) -> np.ndarray:
        """Return quantized frequencies of the mixed next-symbol distribution."""
        if self._cached_freqs is not None:
            return self._cached_freqs

        tf_freqs = np.asarray(
            self.transformer.get_freqs(context[-self.transformer.max_context :]), dtype=np.int64
        )
        ng_freqs = np.asarray(
            self.ngram.get_freqs(context[-self.ngram.order :] if self.ngram.order else []),
            dtype=np.int64,
        )
        log_tf = np.log(tf_freqs.astype(np.float64) / float(MAX_TOTAL))
        log_ng = np.log(ng_freqs.astype(np.float64) / float(MAX_TOTAL))

        if self.mode == "scalar":
            alpha = 1.0 / (1.0 + math.exp(-self.logit_w))
            log_mix = alpha * log_tf + (1.0 - alpha) * log_ng
        else:
            bucket = _confidence_bucket(
                tf_freqs, self.n_buckets
            ) * self.n_buckets + _confidence_bucket(ng_freqs, self.n_buckets)
            self._last_bucket = bucket
            w_tf, w_ng = self._weights[bucket]
            log_mix = w_tf * log_tf + w_ng * log_ng

        log_mix -= float(np.max(log_mix))
        probs = np.exp(log_mix)
        if self.mode == "gated":
            # Normalized probabilities are needed for the exact gradient's expectation term.
            # (Scalar mode keeps the original unnormalized hand-off to quantize_probs so the
            # published M5 mixture results reproduce bit-for-bit.)
            probs /= float(np.sum(probs))

        self._last_log_tf = log_tf
        self._last_log_ng = log_ng
        self._last_probs = probs
        self._cached_freqs = quantize_probs(probs, MAX_TOTAL)
        return self._cached_freqs

    def update(self, symbol: int) -> None:
        """Update both experts and adapt the mixing weights on the observed symbol."""
        if self._last_log_tf is not None and self._last_log_ng is not None:
            if self.mode == "scalar":
                alpha = 1.0 / (1.0 + math.exp(-self.logit_w))
                grad = (
                    alpha
                    * (1.0 - alpha)
                    * float(self._last_log_tf[symbol] - self._last_log_ng[symbol])
                )
                self.logit_w = max(-3.0, min(3.0, self.logit_w + self.lr * grad))
            elif self._last_probs is not None:
                p = self._last_probs
                g_tf = float(self._last_log_tf[symbol]) - float(np.sum(p * self._last_log_tf))
                g_ng = float(self._last_log_ng[symbol]) - float(np.sum(p * self._last_log_ng))
                lo, hi = self.weight_bounds
                row = self._weights[self._last_bucket]
                row[0] = min(hi, max(lo, row[0] + self.lr * g_tf))
                row[1] = min(hi, max(lo, row[1] + self.lr * g_ng))

        self.transformer.update(symbol)
        self.ngram.update(symbol)
        self._last_log_tf = None
        self._last_log_ng = None
        self._last_probs = None
        self._cached_freqs = None
