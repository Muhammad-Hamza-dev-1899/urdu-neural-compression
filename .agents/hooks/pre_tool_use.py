#!/usr/bin/env python3
"""PreToolUse lifecycle hook enforcing data freeze and banned-package guards."""

from __future__ import annotations

import json
import re
import shlex
import sys
from pathlib import Path
from typing import Any

BANNED_PACKAGES: frozenset[str] = frozenset(
    {
        "transformers",
        "tokenizers",
        "constriction",
        "sentencepiece",
        "tiktoken",
        "huggingface-hub",
        "arithmetic-compressor",
        "dahuffman",
        "zstandard",
        "brotli",
        "py7zr",
    }
)

FILE_WRITE_TOOLS: frozenset[str] = frozenset(
    {
        "write_file",
        "edit_file",
        "write_to_file",
        "replace_file_content",
        "multi_replace_file_content",
    }
)

INSTALLER_PATTERN = re.compile(
    r"(?:^|[\s;|&(])"
    r"(?:"
    r"(?:python\d*(?:\.\d+)?\s+-m\s+pip|pip\d*|uv\s+pip|uv\s+tool|pipx)\s+install"
    r"|(?:uv|poetry)\s+add"
    r"|(?:conda|mamba|micromamba|pipenv)\s+install"
    r"|easy_install"
    r")\b",
    re.IGNORECASE,
)

SEGMENT_SPLIT_RE = re.compile(r"(?:\r?\n|&&|\|\||[;|])")
REQ_FLAGS = {"-r", "--requirement", "-c", "--constraint"}
VALUE_FLAGS = {
    "-i",
    "--index-url",
    "--extra-index-url",
    "-f",
    "--find-links",
    "-t",
    "--target",
    "--prefix",
    "--root",
    "-n",
    "--name",
    "-p",
    "--python",
    "-C",
    "--config-settings",
    "--cache-dir",
    "--platform",
    "--python-version",
    "--implementation",
    "--abi",
    "--group",
}


def resolve_repo_root(payload: dict[str, Any]) -> Path:
    """Resolve repository root from payload workspacePaths/cwd or script location."""
    for candidate in list(payload.get("workspacePaths") or []) + [payload.get("cwd")]:
        if candidate:
            path = Path(candidate).resolve()
            if (path / ".git").exists() or (path / ".agents").exists():
                return path
    return Path(__file__).resolve().parents[2]


def resolve_target_path(raw_path: str, base_dir: Path) -> Path:
    """Resolve a relative or absolute tool path cleanly without requiring existence."""
    path = Path(raw_path)
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve(strict=False)


def is_within(path: Path, parent: Path) -> bool:
    """Return True if path equals parent or resides inside parent."""
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def check_protected_file_write(raw_path: str, repo_root: Path, base_dir: Path) -> str | None:
    """Return denial reason if raw_path targets frozen test data or SPLITS.sha256."""
    if not raw_path:
        return None
    target = resolve_target_path(raw_path, base_dir)
    splits_sha = (repo_root / "data" / "SPLITS.sha256").resolve(strict=False)
    test_dir = (repo_root / "data" / "processed" / "test").resolve(strict=False)

    if target == splits_sha and splits_sha.exists():
        return (
            "Blocked (Gate G4): data/SPLITS.sha256 already exists and cannot be "
            "edited or overwritten once created."
        )

    if is_within(target, test_dir) and (splits_sha.exists() or target.exists()):
        return (
            "Blocked (Gate G4): data/processed/test is frozen once created and "
            "cannot be edited or overwritten."
        )

    return None


def extract_pkg_name(spec: str) -> str:
    """Normalize a requirement specifier or URL to a canonical package name."""
    token = spec.strip().strip("\"'")
    if not token or token.startswith("#"):
        return ""
    # Handle PEP 508 "name @ url" or VCS URLs like git+https://.../transformers.git
    if "@" in token and not token.startswith(("git+", "http://", "https://", "hg+", "svn+")):
        token = token.split("@", 1)[0]
    elif "://" in token or token.endswith(".git"):
        tail = token.rstrip("/").rsplit("/", 1)[-1]
        if tail.endswith(".git"):
            tail = tail[:-4]
        token = tail
    token = token.split("[", 1)[0]
    token = re.split(r"[=<>!~;]", token, maxsplit=1)[0]
    return token.strip().lower().replace("_", "-")


def check_requirements_file(req_path: Path) -> str | None:
    """Inspect a requirements file for banned packages."""
    if not req_path.is_file():
        return None
    try:
        lines = req_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return None
    for line in lines:
        stripped = line.split("#", 1)[0].strip()
        if not stripped or stripped.startswith("-"):
            continue
        pkg = extract_pkg_name(stripped)
        if pkg in BANNED_PACKAGES:
            return pkg
    return None


def check_banned_install(cmd: str, base_dir: Path) -> str | None:
    """Return denial reason if cmd attempts to install any banned package."""
    for segment in SEGMENT_SPLIT_RE.split(cmd):
        seg = segment.strip()
        if not seg:
            continue
        if not INSTALLER_PATTERN.search(seg):
            # Also catch python -c "...pip install ... transformers..."
            if re.search(r"\b(pip|uv|conda|mamba|poetry)\b", seg, re.IGNORECASE) and re.search(
                r"\b(install|add)\b", seg, re.IGNORECASE
            ):
                for pkg in BANNED_PACKAGES:
                    alt = pkg.replace("-", "[-_]")
                    if re.search(rf"\b{alt}\b", seg, re.IGNORECASE):
                        return (
                            f"Blocked (Gate G2): installing pretrained or compression "
                            f"package '{pkg}' is prohibited."
                        )
            continue

        try:
            tokens = shlex.split(seg)
        except ValueError:
            tokens = seg.split()

        skip_next = False
        expect_req = False
        for tok in tokens:
            if expect_req:
                expect_req = False
                found = check_requirements_file(resolve_target_path(tok, base_dir))
                if found:
                    return (
                        f"Blocked (Gate G2): requirements file references prohibited "
                        f"package '{found}'."
                    )
                continue
            if skip_next:
                skip_next = False
                continue
            if tok in REQ_FLAGS:
                expect_req = True
                continue
            if tok.startswith(("-r", "--requirement=")):
                req_val = tok.split("=", 1)[1] if "=" in tok else tok[2:]
                if req_val:
                    found = check_requirements_file(resolve_target_path(req_val, base_dir))
                    if found:
                        return (
                            f"Blocked (Gate G2): requirements file references prohibited "
                            f"package '{found}'."
                        )
                continue
            if tok in VALUE_FLAGS:
                skip_next = True
                continue
            if tok.startswith("-"):
                continue

            pkg = extract_pkg_name(tok)
            if pkg in BANNED_PACKAGES:
                return (
                    f"Blocked (Gate G2): installing pretrained or compression "
                    f"package '{pkg}' is prohibited."
                )
    return None


def check_shell_data_mutation(cmd: str, repo_root: Path) -> str | None:
    """Block shell commands that mutate frozen data/SPLITS.sha256 or data/processed/test."""
    splits_sha = repo_root / "data" / "SPLITS.sha256"
    test_dir = repo_root / "data" / "processed" / "test"

    splits_frozen = splits_sha.exists()
    test_exists = splits_frozen or (test_dir.exists() and any(test_dir.iterdir()))
    if not splits_frozen and not test_exists:
        return None

    protected_refs: list[tuple[str, str]] = []
    if splits_frozen:
        protected_refs.append((r"SPLITS\.sha256", "data/SPLITS.sha256"))
    if test_exists:
        protected_refs.append((r"processed/test\b", "data/processed/test"))

    for segment in SEGMENT_SPLIT_RE.split(cmd):
        seg = segment.strip()
        if not seg:
            continue
        for ref_pat, ref_label in protected_refs:
            if not re.search(ref_pat, seg):
                continue
            # Redirection or tee writing into protected path
            if re.search(rf"(?:>>?|\btee(?:\s+-a)?)\s+['\"]?[^\s;|&]*{ref_pat}", seg):
                return f"Blocked (Gate G4): shell write/redirect to {ref_label} is prohibited."
            # Destructive or in-place mutation commands targeting protected path
            if re.search(
                r"\b(?:rm|rmdir|unlink|shred|truncate|mv|touch|chmod|chown|dd)\b",
                seg,
            ) or re.search(r"\b(?:sed|perl)\s+[^|;&]*-i\b", seg):
                return f"Blocked (Gate G4): modifying or deleting {ref_label} is prohibited."
            # cp into protected destination (last arg matches protected ref)
            if re.search(rf"\bcp\b.*{ref_pat}\S*\s*$", seg):
                return f"Blocked (Gate G4): copying over {ref_label} is prohibited."
            # Inline python writing/deleting protected path
            if re.search(r"\bpython\d*(?:\.\d+)?\s+-c\b", seg) and re.search(
                r"(?:['\"][wax+]{1,2}['\"]|write_text|write_bytes|unlink|rmtree|rename|replace)",
                seg,
            ):
                return f"Blocked (Gate G4): inline Python write to {ref_label} is prohibited."

    return None


def main() -> int:
    """Validate PreToolUse event from stdin and emit JSON decision."""
    raw = sys.stdin.read().strip()
    if not raw:
        print(json.dumps({"decision": "allow"}))
        return 0

    try:
        payload: dict[str, Any] = json.loads(raw)
    except json.JSONDecodeError:
        print(json.dumps({"decision": "allow"}))
        return 0

    repo_root = resolve_repo_root(payload)
    base_dir = Path(payload.get("cwd") or repo_root).resolve()
    tool_call = payload.get("toolCall") or {}
    tool_name = str(tool_call.get("name") or "")
    args = tool_call.get("args") or {}

    if tool_name in FILE_WRITE_TOOLS:
        raw_path = str(
            args.get("Path")
            or args.get("TargetFile")
            or args.get("file_path")
            or args.get("path")
            or ""
        )
        reason = check_protected_file_write(raw_path, repo_root, base_dir)
        if reason:
            print(json.dumps({"decision": "deny", "reason": reason}))
            return 0

    if tool_name == "run_command":
        cmd = str(args.get("CommandLine") or args.get("command") or "")
        reason = check_banned_install(cmd, base_dir) or check_shell_data_mutation(cmd, repo_root)
        if reason:
            print(json.dumps({"decision": "deny", "reason": reason}))
            return 0

    print(json.dumps({"decision": "allow"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
