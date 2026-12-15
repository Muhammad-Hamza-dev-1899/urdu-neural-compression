"""Convert a float32 transformer checkpoint into a compact per-row int8 checkpoint.

Records real on-disk sizes and the max absolute weight reconstruction error in
``results/int8_quantization.json`` (replacing the previously projected int8 sizes).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from urducomp.quantize import build_int8_checkpoint, dequantize_state_dict


def main() -> int:
    """Quantize one or more checkpoints and save a size/error report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpts",
        type=Path,
        nargs="+",
        default=[Path("models/transformer_ctx256.pt"), Path("models/transformer_ctx64.pt")],
    )
    parser.add_argument("--out-json", type=Path, default=Path("results/int8_quantization.json"))
    args = parser.parse_args()

    report = []
    for src in args.ckpts:
        ckpt = torch.load(src, map_location="cpu", weights_only=False)
        int8_ckpt = build_int8_checkpoint(ckpt)
        dst = src.with_name(src.stem + "_int8.pt")
        torch.save(int8_ckpt, dst)

        restored = dequantize_state_dict(int8_ckpt["packed"], tie_source="tok_emb.weight")
        max_err = 0.0
        rel_err_sum = 0.0
        n = 0
        for key, ref in ckpt["model_state_dict"].items():
            if not ref.is_floating_point():
                continue
            diff = (restored[key] - ref.float()).abs()
            max_err = max(max_err, float(diff.max()))
            rel_err_sum += float(diff.norm() / ref.float().norm().clamp_min(1e-12))
            n += 1
        row = {
            "source": str(src),
            "int8_path": str(dst),
            "fp32_bytes": src.stat().st_size,
            "int8_bytes": dst.stat().st_size,
            "size_reduction_x": round(src.stat().st_size / dst.stat().st_size, 3),
            "max_abs_weight_error": max_err,
            "mean_relative_weight_error": rel_err_sum / max(n, 1),
            "n_int8_matrices": len(int8_ckpt["packed"]["q"]),
            "n_fp32_tensors": len(int8_ckpt["packed"]["fp32"]),
        }
        report.append(row)
        print(json.dumps(row))

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
