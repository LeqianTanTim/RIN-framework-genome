"""Lossless NPZ storage choices shared by the command-line entry points."""
from __future__ import annotations

import numpy as np

COMPRESSION_CHOICES = ("uncompressed", "compressed")
DEFAULT_COMPRESSION = "uncompressed"


def npz_writer(compression=DEFAULT_COMPRESSION):
    """Select storage without changing any array names, dtypes or values."""
    if compression not in COMPRESSION_CHOICES:
        raise ValueError("Compression must be 'uncompressed' or 'compressed'")
    return np.savez if compression == "uncompressed" else np.savez_compressed
