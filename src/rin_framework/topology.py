"""Load CA selection from a fingerprinted, GRO-derived topology cache.

This does not parse or infer topology. The preparation stage must have already
validated the GRO ordering and complete subunit signatures. Both the cache SHA256
and its embedded scientific metadata are checked before any indices are used.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .contacts import CA_CUTOFF_ANGSTROM, SEQUENCE_EXCLUSION, _validate_nodes
from .profiles import validate_branch
from .provenance import file_stamp, sha256_file


@dataclass(frozen=True)
class CATopology:
    branch: str
    atom_indices: np.ndarray
    residue_ids: np.ndarray
    residue_names: np.ndarray
    subunit_ids: np.ndarray
    source_metadata: dict
    cache_fingerprint: dict
    metadata_fingerprint: dict


def _integer_vector(array, name, upper_bound=None):
    if array.ndim != 1 or array.dtype.kind not in "iu" or not len(array):
        raise ValueError(f"{name} must be a nonempty one-dimensional integer array")
    if np.any(array < 0) or (upper_bound is not None and np.any(array >= upper_bound)):
        raise ValueError(f"{name} has indices outside source atom bounds")
    if np.any(array[1:] <= array[:-1]):
        raise ValueError(f"{name} must be unique and in GRO atom order")


def load_ca_topology(cache_path, metadata_path, branch):
    validate_branch(branch)
    cache_path, metadata_path = Path(cache_path), Path(metadata_path)
    before = file_stamp(cache_path), file_stamp(metadata_path)
    meta_hash = sha256_file(metadata_path)
    source = json.loads(metadata_path.read_text())
    cache_hash = sha256_file(cache_path)
    if source.get("artifact_sha256", {}).get(cache_path.name) != cache_hash:
        raise ValueError("Topology cache SHA256 disagrees with its metadata")
    if source.get("passed") is not True or source.get("branch") != branch:
        raise ValueError("Topology metadata must be validated and match the requested branch")
    if source.get("state", "complete") != "complete":
        raise ValueError("Topology preparation must be complete before use")
    with np.load(cache_path, allow_pickle=False) as archive:
        embedded_raw = archive["metadata_json"]
        if embedded_raw.size != 1:
            raise ValueError("Topology cache has malformed embedded metadata")
        embedded = json.loads(str(embedded_raw.item()))
        for key in ("branch", "passed", "inputs", "trajectory", "topology_summary", "contact_definition"):
            if embedded[key] != source[key]:
                raise ValueError(f"Embedded topology metadata disagrees with sidecar: {key}")
        if str(archive["branch"].item()) != branch:
            raise ValueError("Cache array branch disagrees with requested branch")
        indices, resids, copies, names = (archive[k] for k in ("ca_indices", "ca_resids", "ca_subunits", "ca_resnames"))
        # Protein mapping is present in GRO-prepared caches. Early CA fixtures
        # without it remain readable; a partial mapping is never accepted.
        keys = ("protein_atom_indices", "protein_resids", "protein_subunits", "protein_resnames", "protein_atom_names")
        present = [k in archive for k in keys]
        if any(present) and not all(present):
            raise ValueError("Incomplete protein atom mapping in topology cache")
        protein = {k: archive[k] for k in keys} if all(present) else None
        bounds = [archive["residue_min"].item(), archive["residue_max"].item()]
    if (file_stamp(cache_path), file_stamp(metadata_path)) != before:
        raise ValueError("Topology cache or metadata changed while loading")
    summary, trajectory = source["topology_summary"], source["trajectory"]
    if summary["branch"] != branch or bounds != summary["residue_range"]:
        raise ValueError("Topology branch or residue range is inconsistent")
    atoms, frames = trajectory["expected_atom_count"], trajectory["expected_frame_count"]
    for value in (atoms, frames, summary["ca_atoms"], summary["ca_per_subunit"], summary["n_subunits"]):
        if type(value) is not int or value <= 0:
            raise ValueError("Topology dimensions must be positive integers")
    _integer_vector(indices, "ca_indices", atoms)
    if len(indices) != summary["ca_atoms"]:
        raise ValueError("CA atom count disagrees with topology metadata")
    if protein is not None:
        pindices = protein["protein_atom_indices"]
        _integer_vector(pindices, "protein_atom_indices", atoms)
        if any(a.shape != pindices.shape for a in protein.values()):
            raise ValueError("Protein atom mapping dimensions disagree")
        if protein["protein_atom_names"].dtype.kind not in "SU":
            raise ValueError("Invalid protein atom names")
        selected = protein["protein_atom_names"].astype("U") == "CA"
        for values, key in ((indices, "protein_atom_indices"), (resids, "protein_resids"),
                            (copies, "protein_subunits"), (names, "protein_resnames")):
            if not np.array_equal(values, protein[key][selected]):
                raise ValueError("CA selection disagrees with protein atom mapping")
    _, resids, copies = _validate_nodes(np.zeros((len(indices), 3)), resids, copies)
    lo, hi = bounds
    if (type(lo) is not int or type(hi) is not int or lo < 0 or hi < lo
            or hi-lo+1 != summary["residues_per_subunit"]
            or summary["ca_per_subunit"] != summary["residues_per_subunit"]):
        raise ValueError("Residue range and CA count per subunit disagree")
    ncopy, nres = summary["n_subunits"], summary["ca_per_subunit"]
    if not np.array_equal(copies, np.repeat(np.arange(ncopy), nres)):
        raise ValueError("CA nodes do not form the recorded contiguous subunits")
    if not np.array_equal(resids, np.tile(np.arange(lo, hi+1), ncopy)):
        raise ValueError("CA residue signatures disagree across subunits")
    if names.shape != (len(indices),) or names.dtype.kind not in "SU":
        raise ValueError("Invalid CA residue-name signature")
    if not np.all(names.reshape(ncopy, nres) == names[:nres]):
        raise ValueError("CA residue-name signatures differ across subunits")
    definition = source["contact_definition"]
    if (definition["representation"] != "physical_copy_aware"
            or definition["node_identity"] != ["subunit_id", "residue_id"]
            or definition["cutoff_angstrom_inclusive"] != CA_CUTOFF_ANGSTROM
            or definition["exclude_same_subunit_sequence_gap_le"] != SEQUENCE_EXCLUSION):
        raise ValueError("Cached contact definition does not match the CA implementation")
    dt, origin = trajectory["dt_ns"], trajectory["time_origin_ns"]
    if not np.isfinite([dt, origin]).all() or dt <= 0:
        raise ValueError("Explicit trajectory timing must be finite with dt_ns > 0")
    if not np.allclose(source["source_time_ns"], [origin, origin+(frames-1)*dt], rtol=0, atol=1e-9):
        raise ValueError("Source time range is inconsistent with frame count and explicit dt")
    for key in ("topology", "trajectory"):
        fingerprint = source["inputs"][key]
        if not all(k in fingerprint for k in ("path", "size_bytes", "mtime_ns", "algorithm", "digest")):
            raise ValueError("Source GRO/DCD fingerprints are required in topology metadata")
    if Path(source["inputs"]["topology"]["path"]).suffix.lower() != ".gro":
        raise ValueError("CA topology cache must originate from a GRO file")
    return CATopology(branch, indices, resids, names, copies, source,
                      {"path": str(cache_path.resolve()), "sha256": cache_hash},
                      {"path": str(metadata_path.resolve()), "sha256": meta_hash})
