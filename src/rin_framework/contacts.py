"""Single-frame CA contacts in angstrom, with explicit CPU/CUDA selection.

Each input row is a distinct (subunit_id, residue_id) node. No periodic minimum
image is applied: supply the same unwrapped/fitted coordinates as the analysis.
Importing this module needs only NumPy and has no filesystem or GPU side effects.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

CA_CUTOFF_ANGSTROM = 8.0
SEQUENCE_EXCLUSION = 3
_INT32_MAX = np.iinfo(np.int32).max


def validate_contact_mode(mode):
    if mode not in ("intra", "inter", "both"):
        raise ValueError("Contact mode must be intra, inter or both")
    return mode


@dataclass(frozen=True)
class Contacts:
    """Lexicographically ordered edges; node indices refer to input row order.

    node_i/node_j are int32, distance is float64 in angstrom, is_intra is bool.
    Arrays have identical length, i < j, and no duplicated pairs.
    """

    node_i: np.ndarray
    node_j: np.ndarray
    distance: np.ndarray
    is_intra: np.ndarray

    def __len__(self) -> int:
        return len(self.node_i)

    def as_arrays(self) -> dict[str, np.ndarray]:
        """Return array references without copying the result."""
        return {"node_i": self.node_i, "node_j": self.node_j,
                "distance": self.distance, "is_intra": self.is_intra}


def _validate_nodes(coordinates, residue_ids, subunit_ids):
    xyz = np.asarray(coordinates)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.dtype.kind not in "iuf":
        raise ValueError("coordinates must be a real numeric array of shape (n, 3)")
    if len(xyz) > _INT32_MAX:
        raise ValueError("Node count exceeds int32 indexing capacity")
    xyz = np.ascontiguousarray(xyz, dtype=np.float64)
    if not np.isfinite(xyz).all():
        raise ValueError("coordinates contain non-finite values")
    ids = []
    for name, values in (("residue_ids", residue_ids), ("subunit_ids", subunit_ids)):
        values = np.asarray(values)
        if values.shape != (len(xyz),) or values.dtype.kind not in "iu":
            raise ValueError(f"{name} must be a one-dimensional integer array matching n")
        if values.size and (values.min() < 0 or values.max() > _INT32_MAX):
            raise ValueError(f"{name} must fit a nonnegative int32")
        ids.append(np.ascontiguousarray(values, dtype=np.int32))
    resids, copies = ids
    identity = (copies.astype(np.int64) << 32) | resids
    if len(np.unique(identity)) != len(identity):
        raise ValueError("Duplicate (subunit_id, residue_id) node identity")
    return xyz, resids, copies


def _canonicalize(pairs, distances, subunits) -> Contacts:
    pairs = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
    distances = np.asarray(distances, dtype=np.float64)
    # i*n+j has exactly the same ordering as lexsort((j,i)); one integer sort
    # avoids two sorting passes. n <= int32_max keeps the key within int64.
    if len(pairs):
        keys = pairs[:, 0].astype(np.int64)*len(subunits)+pairs[:, 1]
        order = np.argsort(keys, kind="stable")
        pairs, distances = pairs[order], distances[order]
    i, j = pairs.T
    return Contacts(i, j, distances, subunits[i] == subunits[j])


def compute_ca_contacts(
    coordinates, residue_ids, subunit_ids, *, backend: Literal["cpu", "cuda"] = "cpu", contact_mode="both"
) -> Contacts:
    """Compute exact CA contacts at <=8 Å, excluding same-copy gaps <=3.

    Input coordinates are converted to float64. Residue and subunit identifiers
    must be nonnegative int32-compatible integers; node identities must be unique.
    CPU requires SciPy. CUDA requires CuPy and a working CUDA runtime; its host
    grid is limited to two million cells. Backend errors are explicit, with no
    silent fallback or change of the scientific definition. Returns host arrays;
    CUDA transfers and work are complete when the function returns.
    """
    if backend not in ("cpu", "cuda"):
        raise ValueError("backend must be 'cpu' or 'cuda'")
    validate_contact_mode(contact_mode)
    xyz, resids, copies = _validate_nodes(coordinates, residue_ids, subunit_ids)
    if len(xyz) < 2:
        return _canonicalize(np.empty((0, 2), np.int32), np.empty(0, np.float64), copies)
    if backend == "cpu":
        try:
            from scipy.spatial import cKDTree
        except ImportError as error:
            raise ImportError("The CPU backend requires SciPy in the selected Python environment") from error
        pairs = cKDTree(xyz).query_pairs(CA_CUTOFF_ANGSTROM, output_type="ndarray")
        i, j = pairs.T
        keep = (copies[i] != copies[j]) | (np.abs(resids[i]-resids[j]) > SEQUENCE_EXCLUSION)
        if contact_mode != "both":
            keep &= (copies[i] == copies[j]) == (contact_mode == "intra")
        pairs = pairs[keep]
        distances = np.linalg.norm(xyz[pairs[:, 0]]-xyz[pairs[:, 1]], axis=1)
    else:
        from ._cuda import find_pairs
        pairs, distances = find_pairs(xyz, resids, copies, contact_mode=contact_mode)
    return _canonicalize(pairs, distances, copies)
