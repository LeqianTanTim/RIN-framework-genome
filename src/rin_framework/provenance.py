"""Shared file fingerprints and explicit source-verification modes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def file_stamp(path):
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def sha256_file(path):
    path = Path(path)
    before = file_stamp(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8*1024*1024), b""):
            digest.update(chunk)
    if file_stamp(path) != before:
        raise ValueError(f"File changed while hashing: {path}")
    return digest.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def verify_source(path, frozen, mode="full"):
    """Verify content, or explicitly reuse a frozen hash after a stat check.

    'stat' is weaker: it checks the frozen resolved path, size and mtime only.
    Its output never claims to have recomputed the content digest.
    """
    if mode not in ("full", "stat"):
        raise ValueError("input check must be 'full' or 'stat'")
    path = Path(path).resolve()
    before = file_stamp(path)
    digest = frozen.get("digest", "")
    if (frozen.get("algorithm") != "sha256" or not isinstance(digest, str)
            or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
        raise ValueError("Input cache must carry a full SHA256 source fingerprint")
    if before[2] != frozen["size_bytes"]:
        raise ValueError(f"Source file size differs from frozen input: {path}")
    if mode == "full":
        if sha256_file(path) != digest:
            raise ValueError(f"Source SHA256 differs from frozen input: {path}")
    elif (path != Path(frozen["path"]).resolve() or before[3] != frozen["mtime_ns"]):
        raise ValueError(f"Stat check requires the frozen path and mtime: {path}; use full verification")
    if file_stamp(path) != before:
        raise ValueError(f"Source changed during verification: {path}")
    observed = {"path": str(path), "size_bytes": before[2], "mtime_ns": before[3],
                "algorithm": "sha256", "digest": digest}
    return {"mode": mode, "content_sha256_recomputed": mode == "full", "observed": observed,
            "note": "Full content digest checked" if mode == "full" else "Frozen digest inherited; path/size/mtime checked only"}
