"""Attention analysis of the trained transformer on validation text (never the test split).

For every head it reports:

* entropy: mean Shannon entropy (bits) of the attention row of each query.
* distance: mean of sum_k a(q, k) * (q - k), in characters (a character attending to itself = 0).
* boundary / diacritic tracking: attention that lands on a category of earlier characters,
  divided by what the same head would put there if it looked only at distance ("lift").
* effective rank of the query-key product W_Q W_K^T, from its singular values.

Measurement regime. Streaming compression keeps the last 192 tokens and fills the window up to
256, so each query sees 192-256 tokens. Windows of 256 tokens start every 64 tokens and only
the last 64 positions are used as queries, which reproduces that regime and uses every
character (after the first 192) as a query exactly once.

Why a distance-matched null. A head that always looks a few characters back hits spaces often
without knowing what a space is. The null keeps the head's average attention-by-distance
profile and ignores content, so a head that depends on distance alone has a lift of exactly 1.
Lift covers distances 1..192, which every query has available, and excludes the query itself.
"""

from __future__ import annotations

import argparse
import json
import math
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import torch

from urducomp.transformer import (
    CausalSelfAttention,
    CharTransformerLM,
    TransformerPredictor,
    apply_rope,
)
from urducomp.vocab import EOF_ID, FIRST_CHAR_ID, Vocab

# Decision rule, fixed before looking at any result.
LIFT_THRESHOLD = 1.5
CATEGORIES = ("boundary", "last_boundary", "current_word", "diacritic")


def is_boundary_char(ch: str) -> bool:
    """Return True for whitespace and punctuation, the characters that delimit Urdu words."""
    return ch.isspace() or unicodedata.category(ch)[0] in ("P", "Z")


def is_diacritic_char(ch: str) -> bool:
    """Return True for Arabic-script combining marks (araab and related signs)."""
    return unicodedata.category(ch) == "Mn" and "ARABIC" in unicodedata.name(ch, "")


def category_tables(vocab: Vocab) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean lookup tables (boundary, diacritic) indexed by symbol id."""
    boundary = np.zeros(vocab.vocab_size, dtype=bool)
    diacritic = np.zeros(vocab.vocab_size, dtype=bool)
    boundary[EOF_ID] = True
    for i, ch in enumerate(vocab.chars):
        boundary[i + FIRST_CHAR_ID] = is_boundary_char(ch)
        diacritic[i + FIRST_CHAR_ID] = is_diacritic_char(ch)
    return boundary, diacritic


def key_masks(
    tokens: torch.Tensor, boundary: torch.Tensor, diacritic: torch.Tensor, query: int, dists: int
) -> torch.Tensor:
    """Build [B, Q, C, D] masks; entry d-1 describes the character d positions before the query.

    Queries are positions query..T-1. Categories follow CATEGORIES: any boundary, the nearest
    earlier boundary, earlier characters of the query's own word, and any diacritic.
    """
    seq_len = tokens.shape[1]
    q = torch.arange(query, seq_len)
    keys = q[:, None] - torch.arange(1, dists + 1)[None, :]
    b = boundary[tokens][:, keys]
    d = diacritic[tokens][:, keys]
    seen = torch.cumsum(b.long(), dim=-1)
    last = b & (seen == 1)
    in_word = (seen == 0) & ~boundary[tokens][:, q][:, :, None]
    return torch.stack((b, last, in_word, d), dim=2)


def attention_weights(
    attn: CausalSelfAttention, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recompute a layer's attention [B, H, T, T] and its values, as the layer itself does."""
    bsz, seq_len, d_model = x.shape
    q, k, v = (
        t.view(bsz, seq_len, attn.n_heads, attn.head_dim).transpose(1, 2)
        for t in attn.qkv_proj(x).split(d_model, dim=-1)
    )
    q = apply_rope(q, cos[:seq_len][None, None], sin[:seq_len][None, None])
    k = apply_rope(k, cos[:seq_len][None, None], sin[:seq_len][None, None])
    mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device), 1)
    scores = (torch.matmul(q, k.transpose(-2, -1)) * attn.scale).masked_fill(mask, float("-inf"))
    return torch.softmax(scores, dim=-1), v


def collect_attention(model: CharTransformerLM, idx: torch.Tensor) -> list[torch.Tensor]:
    """Run the model and return every layer's attention weights [B, H, T, T]."""
    out: list[torch.Tensor] = []
    hooks = [
        block.attn.register_forward_pre_hook(
            lambda mod, inp: out.append(attention_weights(mod, inp[0], inp[1], inp[2])[0])
        )
        for block in model.blocks
    ]
    try:
        model(idx)
    finally:
        for h in hooks:
            h.remove()
    return out


class HeadStats:
    """Sums of per-head statistics, split into consecutive text blocks for the bootstrap."""

    def __init__(self, n_blocks: int, n_heads: int, dists: int) -> None:
        """Allocate zeroed accumulators for n_heads heads (layers flattened)."""
        c = len(CATEGORIES)
        self.dists = dists
        self.queries = np.zeros(n_blocks)
        self.entropy = np.zeros((n_blocks, n_heads))
        self.entropy_norm = np.zeros((n_blocks, n_heads))
        self.distance = np.zeros((n_blocks, n_heads))
        self.self_mass = np.zeros((n_blocks, n_heads))
        self.observed = np.zeros((n_blocks, n_heads, c))
        # Attention mass over distances 1..dists that the null redistributes, by distance.
        self.null_weight = np.zeros((n_blocks, n_heads, c, dists))
        # Distance profile over the queries that have at least one such character in reach.
        self.profile = np.zeros((n_heads, c, dists))
        self.any_profile = np.zeros((n_heads, dists))
        self.eligible = np.zeros(c, dtype=np.int64)
        self.key_count = np.zeros((n_blocks, c), dtype=np.int64)

    def update(self, block: int, attn: torch.Tensor, masks: torch.Tensor, query: int) -> None:
        """Add attention [B, H, T, T] for query positions query..T-1 of one text block."""
        seq_len = attn.shape[-1]
        a = attn[:, :, query:, :].double()
        q = torch.arange(query, seq_len)
        ent = -torch.special.xlogy(a, a).sum(-1) / math.log(2)
        dist = (q[:, None] - torch.arange(seq_len)[None, :]).clamp(min=0).double()
        self.queries[block] += a.shape[0] * a.shape[2]
        self.entropy[block] += ent.sum((0, 2)).numpy()
        self.entropy_norm[block] += (ent / torch.log2(q + 1.0)).sum((0, 2)).numpy()
        self.distance[block] += (a * dist).sum((0, 2, 3)).numpy()
        self.self_mass[block] += a[:, :, torch.arange(len(q)), q].sum((0, 2)).numpy()

        keys = q[:, None] - torch.arange(1, self.dists + 1)[None, :]
        by_dist = torch.gather(a, 3, keys.expand(*a.shape[:3], self.dists))
        mass = by_dist.sum(-1)
        m = masks.double()
        self.observed[block] += torch.einsum("bhqd,bqcd->hc", by_dist, m).numpy()
        self.null_weight[block] += torch.einsum("bhq,bqcd->hcd", mass, m).numpy()
        eligible = masks.any(-1)
        self.profile += torch.einsum("bhqd,bqc->hcd", by_dist, eligible.double()).numpy()
        self.any_profile += by_dist.sum((0, 2)).numpy()
        self.eligible += eligible.sum((0, 1)).numpy()
        self.key_count[block] += masks.sum((0, 1, 3)).numpy()

    def lift_terms(self) -> tuple[np.ndarray, np.ndarray]:
        """Return observed and distance-matched expected mass, both [blocks, heads, C]."""
        total = self.profile.sum(-1, keepdims=True)
        p = np.divide(self.profile, total, out=np.zeros_like(self.profile), where=total > 0)
        return self.observed, np.einsum("nhcd,hcd->nhc", self.null_weight, p)


def accumulate(
    model: CharTransformerLM,
    ids: np.ndarray,
    boundary: np.ndarray,
    diacritic: np.ndarray,
    stride: int = 64,
    batch: int = 32,
    device: str = "cpu",
) -> HeadStats:
    """Run the model over one document stream; one bootstrap block = one batch of windows."""
    cfg = model.config
    ctx = cfg.max_seq_len
    query = ctx - stride
    starts = np.arange(0, len(ids) - ctx + 1, stride)
    if len(starts) == 0:
        raise ValueError(f"text too short: need at least {ctx} symbols")
    n_blocks = math.ceil(len(starts) / batch)
    stats = HeadStats(n_blocks, cfg.n_layers * cfg.n_heads, query)
    b_table, d_table = torch.from_numpy(boundary), torch.from_numpy(diacritic)
    for block in range(n_blocks):
        chunk = starts[block * batch : (block + 1) * batch]
        tokens = torch.from_numpy(np.stack([ids[s : s + ctx] for s in chunk])).long()
        with torch.inference_mode():
            layers = [a.cpu() for a in collect_attention(model, tokens.to(device))]
            masks = key_masks(tokens, b_table, d_table, query, query)
            stats.update(block, torch.cat(layers, dim=1), masks, query)
    return stats


def summarize_lift(
    observed: np.ndarray, expected: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return lift and a 95% block-bootstrap interval for [blocks, heads] masses."""
    if expected.sum() <= 0:
        nan = np.full(observed.shape[1], np.nan)
        return nan, nan, nan
    rng = np.random.default_rng(seed)
    n = observed.shape[0]
    weights = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = (weights @ observed) / (weights @ expected)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return observed.sum(0) / expected.sum(0), lo, hi


def concentration(counts: np.ndarray) -> dict[str, float | int]:
    """Describe how unevenly a category is spread over text blocks."""
    total = counts.sum()
    return {
        "blocks": int(len(counts)),
        "blocks_with_category": int((counts > 0).sum()),
        "top_block_share": round(float(counts.max() / total), 3) if total else 0.0,
    }


def lift_range_without_one_block(observed: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Smallest and largest lift per head when any single text block is left out."""
    with np.errstate(divide="ignore", invalid="ignore"):
        left_out = (observed.sum(0) - observed) / (expected.sum(0) - expected)
    return np.stack((np.nanmin(left_out, axis=0), np.nanmax(left_out, axis=0)))


def singular_summary(sv: np.ndarray) -> dict[str, float | int]:
    """Summarise singular values: entropy effective rank, participation ratio, 90% energy rank."""
    p = sv / sv.sum()
    p = p[p > 0]
    energy = sv**2
    return {
        "effective_rank": round(float(np.exp(-(p * np.log(p)).sum())), 2),
        "participation_ratio": round(float(energy.sum() ** 2 / (energy**2).sum()), 2),
        "rank_90pct_energy": int(np.searchsorted(np.cumsum(energy) / energy.sum(), 0.9) + 1),
    }


def qk_singular_values(
    w_q: torch.Tensor, w_k: torch.Tensor, cos: torch.Tensor | None = None, sin=None
) -> np.ndarray:
    """Singular values of W_Q W_K^T for one head.

    PyTorch stores each projection as [head_dim, d_model], so with W_Q, W_K as [d_model,
    head_dim] matrices the product is w_q.T @ w_k: [d_model, d_model], rank <= head_dim.
    Passing cos/sin of one relative distance inserts the rotary rotation for that distance.
    """
    wq, wk = w_q.double(), w_k.double()
    if cos is not None:
        wq = apply_rope(wq.T, cos.double(), sin.double()).T
    return torch.linalg.svdvals(wq.T @ wk)[: wq.shape[0]].numpy()


def qk_rank_analysis(model: CharTransformerLM, seed: int = 0) -> dict[str, Any]:
    """Effective rank of every head's query-key product, with a random-matrix reference."""
    cfg = model.config
    hd = cfg.d_model // cfg.n_heads
    offsets = [d for d in (1, 8, 64) if d < cfg.max_seq_len]
    heads = []
    for layer, block in enumerate(model.blocks):
        w = block.attn.qkv_proj.weight.detach().cpu()
        w_q, w_k = w[: cfg.d_model], w[cfg.d_model : 2 * cfg.d_model]
        for h in range(cfg.n_heads):
            q, k = w_q[h * hd : (h + 1) * hd], w_k[h * hd : (h + 1) * hd]
            sv = qk_singular_values(q, k)
            heads.append(
                {
                    "layer": layer,
                    "head": h,
                    **singular_summary(sv),
                    "effective_rank_with_rope": {
                        str(d): singular_summary(
                            qk_singular_values(
                                q, k, model.rope_cos[d].cpu(), model.rope_sin[d].cpu()
                            )
                        )["effective_rank"]
                        for d in offsets
                    },
                    "singular_values": [round(float(s), 4) for s in sv],
                }
            )
    gen = torch.Generator().manual_seed(seed)
    rand = [
        singular_summary(
            qk_singular_values(
                torch.randn(hd, cfg.d_model, generator=gen),
                torch.randn(hd, cfg.d_model, generator=gen),
            )
        )
        for _ in range(20)
    ]
    return {
        "max_rank": hd,
        "random_init_reference": {
            key: round(float(np.mean([r[key] for r in rand])), 2) for key in rand[0]
        },
        "heads": heads,
    }


def build_report(stats: dict[str, HeadStats], model: CharTransformerLM) -> dict[str, Any]:
    """Combine per-domain statistics into per-head rows."""
    cfg = model.config
    all_stats = list(stats.values())
    total_q = sum(s.queries.sum() for s in all_stats)
    terms = {name: s.lift_terms() for name, s in stats.items()}
    observed = np.concatenate([t[0] for t in terms.values()])
    expected = np.concatenate([t[1] for t in terms.values()])
    lifts = {
        c: summarize_lift(observed[:, :, i], expected[:, :, i]) for i, c in enumerate(CATEGORIES)
    }
    ranges = {
        c: lift_range_without_one_block(observed[:, :, i], expected[:, :, i])
        for i, c in enumerate(CATEGORIES)
    }
    ranks = qk_rank_analysis(model)

    rows = []
    for i in range(cfg.n_layers * cfg.n_heads):
        row: dict[str, Any] = {"layer": i // cfg.n_heads, "head": i % cfg.n_heads}
        for field, digits in (
            ("entropy", 3),
            ("entropy_norm", 3),
            ("distance", 2),
            ("self_mass", 4),
        ):
            row[field] = round(
                float(sum(getattr(s, field)[:, i].sum() for s in all_stats) / total_q), digits
            )
            row[f"{field}_by_domain"] = {
                n: round(float(getattr(s, field)[:, i].sum() / s.queries.sum()), digits)
                for n, s in stats.items()
            }
        row["tracking"] = {}
        for j, cat in enumerate(CATEGORIES):
            lift, lo, hi = (arr[i] for arr in lifts[cat])
            if np.isnan(lift):
                row["tracking"][cat] = None
                continue
            row["tracking"][cat] = {
                "lift": round(float(lift), 2),
                "ci95": [round(float(lo), 2), round(float(hi), 2)],
                "leave_one_block_out": [round(float(v), 2) for v in ranges[cat][:, i]],
                "share_of_attention": round(float(observed[:, i, j].sum() / total_q), 4),
                "tracks": bool(lift >= LIFT_THRESHOLD and lo > 1.0),
            }
        rows.append({**row, **{k: v for k, v in ranks["heads"][i].items() if k not in row}})

    profile = sum(s.any_profile for s in all_stats) / total_q
    return {
        "queries": int(total_q),
        "queries_by_domain": {n: int(s.queries.sum()) for n, s in stats.items()},
        "queries_with_category_in_reach": {
            c: int(sum(s.eligible[j] for s in all_stats)) for j, c in enumerate(CATEGORIES)
        },
        "category_concentration": {
            c: concentration(np.concatenate([s.key_count[:, j] for s in all_stats]))
            for j, c in enumerate(CATEGORIES)
        },
        "tracking_rule": f"lift >= {LIFT_THRESHOLD} and 95% CI lower bound > 1",
        "effective_rank": {k: v for k, v in ranks.items() if k != "heads"},
        "heads": rows,
        "attention_by_distance": [[round(float(v), 6) for v in r] for r in profile],
    }


def main() -> int:
    """Analyse the checkpoint on validation text and save results/attention_analysis.json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=Path("models/transformer_ctx256.pt"))
    parser.add_argument("--vocab", type=Path, default=Path("models/vocab.json"))
    parser.add_argument(
        "--files",
        type=Path,
        nargs="+",
        default=[Path("data/processed/val/val_news.txt"), Path("data/processed/val/val_wiki.txt")],
    )
    parser.add_argument("--max-chars", type=int, default=None, help="Per file; default: all.")
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=Path("results/attention_analysis.json"))
    args = parser.parse_args()
    if any("processed/test" in p.resolve().as_posix() for p in args.files):
        parser.error("refusing to read the held-out test split; use validation text")

    vocab = Vocab.load(args.vocab)
    # The codec's loader pins one thread for bit-exact decoding; this analysis does not need that.
    threads = torch.get_num_threads()
    model = TransformerPredictor.from_checkpoint(args.checkpoint, vocab)[0].model.to(args.device)
    torch.set_num_threads(threads)
    boundary, diacritic = category_tables(vocab)
    stats, data = {}, {}
    for path in args.files:
        text = path.read_text(encoding="utf-8")[: args.max_chars]
        ids = np.array([EOF_ID, *(vocab.char_to_id.get(c, 0) for c in text)], dtype=np.int64)
        stats[path.stem] = accumulate(
            model, ids, boundary, diacritic, args.stride, args.batch, args.device
        )
        data[path.stem] = {
            "chars": len(text),
            "boundary_chars": int(boundary[ids[1:]].sum()),
            "diacritic_chars": int(diacritic[ids[1:]].sum()),
        }
        print(f"{path.name}: {data[path.stem]}", flush=True)

    report = {
        "checkpoint": args.checkpoint.as_posix(),
        "n_params": model.num_parameters(),
        "context": model.config.max_seq_len,
        "stride": args.stride,
        "data": data,
        **build_report(stats, model),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for r in report["heads"]:
        t = {c: (v["lift"], v["ci95"]) for c, v in r["tracking"].items() if v}
        print(
            f"L{r['layer']}H{r['head']} H={r['entropy']:.2f}b dist={r['distance']:6.2f} "
            f"erank={r['effective_rank']:5.2f} {t}"
        )
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
