"""Train from-scratch character-level transformer on Urdu train split (GPU AMP)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.amp import autocast

from urducomp.transformer import CharTransformerLM, TransformerConfig
from urducomp.vocab import ESCAPE_ID, Vocab


def encode_file_to_tokens(path: Path, vocab: Vocab) -> tuple[np.ndarray, int, int]:
    """Tokenize UTF-8 file using vocab.iter_encode_events (never reading processed/test)."""
    if "processed/test" in path.as_posix():
        raise ValueError(f"Refusing to read test split during training/tuning: {path} (Gate G4)")
    cache_path = path.parent / f".tokcache_{path.stem}_{vocab.sha256()[:12]}.npz"
    if cache_path.is_file():
        cached = np.load(cache_path)
        return cached["tokens"], int(cached["char_count"]), int(cached["escape_extra_bits"])

    raw = path.read_bytes()
    char_count = len(raw.decode("utf-8", errors="surrogateescape"))
    tokens: list[int] = []
    escape_extra_bits = 0
    for sym_id, raw_esc in vocab.iter_encode_events(raw):
        tokens.append(sym_id)
        if sym_id == ESCAPE_ID and raw_esc is not None:
            escape_extra_bits += 2 + 8 * len(raw_esc)
    # Drop final EOF_ID from continuous training stream
    if tokens:
        tokens.pop()
    arr = np.asarray(tokens, dtype=np.uint16)
    np.savez(cache_path, tokens=arr, char_count=char_count, escape_extra_bits=escape_extra_bits)
    return arr, char_count, escape_extra_bits


def get_batch(
    data: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random contiguous batch [B, seq_len] -> targets [B, seq_len]."""
    max_start = len(data) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    x = np.stack([data[s : s + seq_len] for s in starts]).astype(np.int64)
    y = np.stack([data[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
    return (
        torch.from_numpy(x).to(device, non_blocking=True),
        torch.from_numpy(y).to(device, non_blocking=True),
    )


@torch.no_grad()
def evaluate_val_bpc(
    model: CharTransformerLM,
    val_tokens: np.ndarray,
    val_chars: int,
    val_escape_bits: int,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
) -> float:
    """Compute validation cross-entropy in bits per character across chunks."""
    model.eval()
    n_tokens = len(val_tokens)
    stride = seq_len
    total_nats = 0.0
    total_pred_tokens = 0

    starts = list(range(0, n_tokens - 1, stride))
    for i in range(0, len(starts), batch_size):
        batch_starts = starts[i : i + batch_size]
        cur_lens = [min(seq_len, n_tokens - 1 - s) for s in batch_starts]
        max_len = max(cur_lens)
        x_arr = np.zeros((len(batch_starts), max_len), dtype=np.int64)
        y_arr = np.full((len(batch_starts), max_len), -100, dtype=np.int64)
        for row_idx, (s, clen) in enumerate(zip(batch_starts, cur_lens, strict=True)):
            x_arr[row_idx, :clen] = val_tokens[s : s + clen]
            y_arr[row_idx, :clen] = val_tokens[s + 1 : s + 1 + clen]

        x_t = torch.from_numpy(x_arr).to(device)
        y_t = torch.from_numpy(y_arr).to(device)
        with autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, _ = model(x_t)
            loss_sum = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y_t.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
        total_nats += float(loss_sum.item())
        total_pred_tokens += sum(cur_lens)

    model.train()
    total_bits = (total_nats / math.log(2.0)) + float(val_escape_bits)
    return total_bits / max(val_chars, 1)


def cosine_lr(
    step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float
) -> float:
    """Cosine learning rate schedule with linear warmup."""
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= total_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def main() -> int:
    """Run character transformer training from scratch and select checkpoint by val_bpc."""
    parser = argparse.ArgumentParser(description="Train from-scratch Urdu character transformer.")
    parser.add_argument(
        "--train-file", type=Path, default=Path("data/processed/train/train_combined.txt")
    )
    parser.add_argument(
        "--val-file", type=Path, default=Path("data/processed/val/val_combined.txt")
    )
    parser.add_argument("--vocab", type=Path, default=Path("models/vocab.json"))
    parser.add_argument("--out-ckpt", type=Path, default=Path("models/transformer_ctx256.pt"))
    parser.add_argument("--history-prefix", type=Path, default=Path("results/train_ctx256"))
    parser.add_argument("--ctx", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=224)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=896)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--steps-per-epoch", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    for p in (args.train_file, args.val_file, args.vocab):
        if "processed/test" in p.as_posix():
            raise ValueError(f"Gate G4 violation: training script cannot read {p}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device}, AMP(bf16): {use_amp}")

    vocab = Vocab.load(args.vocab)
    print(f"Loaded vocab ({vocab.vocab_size} symbols, sha256={vocab.sha256()[:12]}...)")

    train_tokens, train_chars, _ = encode_file_to_tokens(args.train_file, vocab)
    val_tokens, val_chars, val_esc_bits = encode_file_to_tokens(args.val_file, vocab)
    print(f"Train tokens: {len(train_tokens):,d} ({train_chars:,d} chars)")
    print(f"Val tokens:   {len(val_tokens):,d} ({val_chars:,d} chars, esc_bits={val_esc_bits})")

    cfg = TransformerConfig(
        vocab_size=vocab.vocab_size,
        max_seq_len=args.ctx,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        dropout=args.dropout,
    )
    model = CharTransformerLM(cfg).to(device)
    n_params = model.num_parameters()
    print(
        f"Model parameters: {n_params:,d} (ctx={args.ctx}, "
        f"d_model={args.d_model}, L={args.n_layers})"
    )

    epochs = 1 if args.smoke_test else args.epochs
    steps_per_epoch = min(args.steps_per_epoch, 50) if args.smoke_test else args.steps_per_epoch
    total_steps = epochs * steps_per_epoch

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    history: list[dict[str, Any]] = []
    best_val_bpc = float("inf")
    global_step = 0
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss_sum = 0.0
        ep_t0 = time.perf_counter()

        for _ in range(steps_per_epoch):
            lr_now = cosine_lr(global_step, total_steps, args.warmup_steps, args.lr, args.min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            x_t, y_t = get_batch(train_tokens, args.batch_size, args.ctx, rng, device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _logits, loss = model(x_t, y_t)
            assert loss is not None
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at step {global_step}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            ep_loss_sum += float(loss.item())
            global_step += 1

        train_bpc = (ep_loss_sum / steps_per_epoch) / math.log(2.0)
        val_bpc = evaluate_val_bpc(
            model, val_tokens, val_chars, val_esc_bits, args.ctx, args.batch_size, device, use_amp
        )
        ep_sec = time.perf_counter() - ep_t0
        wall_sec = time.perf_counter() - t_start
        max_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        )

        row = {
            "epoch": epoch,
            "step": global_step,
            "train_bpc": round(train_bpc, 5),
            "val_bpc": round(val_bpc, 5),
            "lr": round(lr_now, 7),
            "epoch_sec": round(ep_sec, 2),
            "wall_sec": round(wall_sec, 2),
            "peak_vram_mb": round(max_vram_mb, 1),
        }
        history.append(row)
        print(
            f"Epoch {epoch:2d}/{epochs} | step {global_step:6d} | "
            f"train_bpc={train_bpc:.4f} | val_bpc={val_bpc:.4f} | "
            f"lr={lr_now:.6f} | {ep_sec:.1f}s | VRAM={max_vram_mb:.0f}MB"
        )

        if val_bpc < best_val_bpc:
            best_val_bpc = val_bpc
            args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
            cpu_state = {
                k: v.detach().to(device="cpu", dtype=torch.float32)
                for k, v in model.state_dict().items()
            }
            torch.save(
                {
                    "config": cfg.to_dict(),
                    "vocab_sha256": vocab.sha256(),
                    "best_val_bpc": best_val_bpc,
                    "epoch": epoch,
                    "step": global_step,
                    "n_params": n_params,
                    "model_state_dict": cpu_state,
                },
                args.out_ckpt,
            )

    json_path = Path(f"{args.history_prefix}.json")
    csv_path = Path(f"{args.history_prefix}.csv")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "config": cfg.to_dict(),
        "n_params": n_params,
        "best_val_bpc": round(best_val_bpc, 5),
        "checkpoint": str(args.out_ckpt),
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "history": history,
    }
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    print(f"Training complete. Best val_bpc={best_val_bpc:.5f} saved to {args.out_ckpt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
