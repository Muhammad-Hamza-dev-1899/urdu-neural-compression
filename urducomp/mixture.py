"""Online logistic mixture of character Transformer and adaptive Witten-Bell n-gram."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from urducomp.coder import MAX_TOTAL, quantize_probs
from urducomp.ngram import WittenBellNgramModel
from urducomp.transformer import TransformerPredictor


class MixturePredictor:
    """Online log-linear (logistic) mixture of TransformerPredictor and WittenBellNgramModel.

    Maintains a scalar logit weight w updated via online cross-entropy gradient descent
    using exact quantized probabilities so encoder and decoder remain bit-identical.
    """

    def __init__(
        self,
        transformer: TransformerPredictor,
        ngram: WittenBellNgramModel,
        init_logit: float = 1.0,
        lr: float = 0.05,
    ) -> None:
        """Initialize logistic mixture with matched vocabulary predictors."""
        if transformer.vocab_size != ngram.vocab_size:
            raise ValueError(
                f"Vocabulary size mismatch: transformer={transformer.vocab_size} "
                f"vs ngram={ngram.vocab_size}"
            )
        self.transformer = transformer
        self.ngram = ngram
        self.vocab_size = transformer.vocab_size
        self.max_context = max(transformer.max_context, ngram.order)
        self.logit_w = float(init_logit)
        self.lr = float(lr)
        self._last_log_tf: np.ndarray | None = None
        self._last_log_ng: np.ndarray | None = None
        self._cached_freqs: np.ndarray | None = None

    def reset(self) -> None:
        """Reset both sub-predictors and mixture state."""
        self.transformer.reset()
        self.ngram.reset_history()
        self._last_log_tf = None
        self._last_log_ng = None
        self._cached_freqs = None

    def get_freqs(self, context: Sequence[int]) -> np.ndarray:
        """Compute quantized frequencies by log-linearly mixing transformer and n-gram."""
        if self._cached_freqs is not None:
            return self._cached_freqs

        tf_freqs = self.transformer.get_freqs(context[-self.transformer.max_context :])
        ng_freqs = self.ngram.get_freqs(context[-self.ngram.order :] if self.ngram.order else [])

        log_tf = np.log(np.asarray(tf_freqs, dtype=np.float64) / float(MAX_TOTAL))
        log_ng = np.log(np.asarray(ng_freqs, dtype=np.float64) / float(MAX_TOTAL))

        alpha = 1.0 / (1.0 + math.exp(-self.logit_w))
        log_mix = alpha * log_tf + (1.0 - alpha) * log_ng
        log_mix -= float(np.max(log_mix))
        probs = np.exp(log_mix)

        self._last_log_tf = log_tf
        self._last_log_ng = log_ng
        self._cached_freqs = quantize_probs(probs, MAX_TOTAL)
        return self._cached_freqs

    def update(self, symbol: int) -> None:
        """Update sub-predictors and adapt logistic mixing weight on observed symbol."""
        if self._last_log_tf is not None and self._last_log_ng is not None:
            alpha = 1.0 / (1.0 + math.exp(-self.logit_w))
            # Gradient of log p_mix(symbol) w.r.t. logit_w = alpha*(1-alpha)*(log_tf - log_ng)
            grad = (
                alpha * (1.0 - alpha) * float(self._last_log_tf[symbol] - self._last_log_ng[symbol])
            )
            self.logit_w = max(-3.0, min(3.0, self.logit_w + self.lr * grad))

        self.transformer.update(symbol)
        self.ngram.update(symbol)
        self._last_log_tf = None
        self._last_log_ng = None
        self._cached_freqs = None
