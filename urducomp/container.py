"""Binary container format with model-hash binding and SHA-256 integrity checks."""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from typing import Any

MAGIC = b"URDC"
FORMAT_VERSION = 1
_FIXED_PREFIX_FMT = ">4sBQ32sH32sI"
_FIXED_PREFIX_SIZE = struct.calcsize(_FIXED_PREFIX_FMT)


class ContainerError(ValueError):
    """Raised when container framing, magic, or version is invalid."""


class ModelMismatchError(ContainerError):
    """Raised when the decoder model ID or hash does not match the container header."""


class CorruptStreamError(ContainerError):
    """Raised when decompressed bytes fail original length or SHA-256 verification."""


@dataclass(frozen=True)
class ContainerHeader:
    """Metadata stored in the UrduComp binary container header."""

    version: int
    orig_len: int
    orig_sha256: bytes
    model_id: str
    model_hash: bytes
    metadata: dict[str, Any]


def compute_model_hash(model_id: str, config: dict[str, Any], extra_bytes: bytes = b"") -> bytes:
    """Return deterministic 32-byte SHA-256 hash identifying a model configuration and weights."""
    hasher = hashlib.sha256()
    hasher.update(model_id.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(
        json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
    )
    if extra_bytes:
        hasher.update(b"\x00")
        hasher.update(extra_bytes)
    return hasher.digest()


def pack_container(
    raw_input: bytes,
    payload: bytes,
    model_id: str,
    model_hash: bytes,
    metadata: dict[str, Any] | None = None,
) -> bytes:
    """Serialize header + compressed bitstream into a single .uc container blob."""
    if len(model_hash) != 32:
        raise ValueError(f"model_hash must be 32 raw bytes, got {len(model_hash)}")
    model_id_bytes = model_id.encode("utf-8")
    meta_bytes = json.dumps(
        metadata or {}, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    orig_sha = hashlib.sha256(raw_input).digest()

    prefix = struct.pack(
        _FIXED_PREFIX_FMT,
        MAGIC,
        FORMAT_VERSION,
        len(raw_input),
        orig_sha,
        len(model_id_bytes),
        model_hash,
        len(meta_bytes),
    )
    return prefix + model_id_bytes + meta_bytes + payload


def unpack_container(
    blob: bytes,
    expected_model_id: str | None = None,
    expected_model_hash: bytes | None = None,
) -> tuple[ContainerHeader, bytes]:
    """Parse container header, validate magic/version/model-hash, and return (header, payload)."""
    if len(blob) < _FIXED_PREFIX_SIZE:
        raise ContainerError("Container too small to contain valid header")

    magic, version, orig_len, orig_sha, model_id_len, model_hash, meta_len = struct.unpack(
        _FIXED_PREFIX_FMT, blob[:_FIXED_PREFIX_SIZE]
    )
    if magic != MAGIC:
        raise ContainerError(f"Invalid magic bytes: {magic!r} (expected {MAGIC!r})")
    if version != FORMAT_VERSION:
        raise ContainerError(f"Unsupported container version: {version}")

    offset = _FIXED_PREFIX_SIZE
    end_id = offset + model_id_len
    end_meta = end_id + meta_len
    if end_meta > len(blob):
        raise ContainerError("Truncated container header metadata")

    model_id = blob[offset:end_id].decode("utf-8")
    meta_raw = blob[end_id:end_meta].decode("utf-8")
    try:
        metadata = json.loads(meta_raw)
    except json.JSONDecodeError as exc:
        raise ContainerError("Corrupt JSON metadata in container header") from exc

    if expected_model_id is not None and model_id != expected_model_id:
        raise ModelMismatchError(f"Container expects model '{model_id}', got '{expected_model_id}'")
    if expected_model_hash is not None and model_hash != expected_model_hash:
        raise ModelMismatchError(
            f"Model hash mismatch: container has {model_hash.hex()[:12]}..., "
            f"decoder has {expected_model_hash.hex()[:12]}..."
        )

    header = ContainerHeader(
        version=version,
        orig_len=orig_len,
        orig_sha256=orig_sha,
        model_id=model_id,
        model_hash=model_hash,
        metadata=metadata,
    )
    return header, blob[end_meta:]


def verify_decompressed(raw_output: bytes, header: ContainerHeader) -> None:
    """Verify decoded byte length and SHA-256 match original header fields."""
    if len(raw_output) != header.orig_len:
        raise CorruptStreamError(
            f"Byte length mismatch: expected {header.orig_len}, got {len(raw_output)}"
        )
    actual_sha = hashlib.sha256(raw_output).digest()
    if actual_sha != header.orig_sha256:
        raise CorruptStreamError(
            f"SHA-256 mismatch: expected {header.orig_sha256.hex()}, got {actual_sha.hex()}"
        )
