"""Validated, portable occupancy inputs for downstream network analysis.

Only the three occupancy artifacts are read. Raw trajectory/contact validation
is inherited from their provenance, never claimed to be repeated here.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .layers import layer_from_scope, sequence_exclusion
from .contacts import CA_CUTOFF_ANGSTROM, SEQUENCE_EXCLUSION, validate_contact_mode
from .occupancy import _checked_npz, _integer, _nodes, _require, _scalar, _vector
from .profiles import validate_branch
from .provenance import file_stamp, sha256_file, signature
from .selection import select_node_rows


def array_signature(arrays):
    return signature({name: {"dtype": a.dtype.str, "shape": list(a.shape),
                      "sha256": hashlib.sha256(a.tobytes()).hexdigest()}
                      for name, a in sorted(arrays.items())})


@dataclass(frozen=True)
class OccupancyInput:
    directory: Path
    metadata: dict
    metadata_sha256: str
    nodes: dict
    edges: dict
    contact_kind: str
    contact_mode: str
    stamps: dict

    def check_unchanged(self):
        for path, stamp in self.stamps.items():
            _require(file_stamp(path) == stamp, f"Input changed during analysis: {path}")


def load_occupancy(directory, branch):
    validate_branch(branch)
    directory = Path(directory).resolve()
    meta_path = directory/"metadata.json"
    stamps = {meta_path: file_stamp(meta_path)}
    digest = sha256_file(meta_path)
    m = json.loads(meta_path.read_text())
    _require(m["schema_version"] == 1 and m["state"] == "complete", "Require a complete occupancy result")
    kind = layer_from_scope(m, "occupancy")
    _require(m["branch"] == m["topology_summary"]["branch"] == branch, "Branch mismatch")
    _require(m["stage"] in ("smoke", "exploration", "production"), "Invalid upstream stage")
    _require(m["representation"] == "physical_copy_aware", "Require physical copy-aware nodes")
    _require(m["occupancy_definition"] == "frames_present / selected_frame_count; empty frames included; no threshold",
             "Unsupported occupancy definition")
    definition = m["contact_definition"]
    spec = m["trajectory"]
    total = _integer(spec["expected_frame_count"], "source frame count", 1)
    _require(m["actual_frame_count"] == total and m["actual_atom_count"] ==
             _integer(spec["expected_atom_count"], "source atom count", 1), "Source counts disagree")
    frames = m["full_frames"]
    f = _integer(m["frame_count"], "selected frame count", 1)
    _require(isinstance(frames, list) and len(frames) == f, "Frame denominator mismatch")
    for frame in frames:
        _require(_integer(frame, "source frame") < total, "Frame outside source bounds")
    _require(all(a < b for a, b in zip(frames, frames[1:])), "Frames must be unique and increasing")
    dt, origin = spec["dt_ns"], spec["time_origin_ns"]
    _require(np.isfinite([dt, origin]).all() and dt > 0, "Invalid explicit timing")
    _require(m["time_ns"] == [origin+x*dt for x in frames]
             and m["source_time_ns"] == [origin, origin+(total-1)*dt], "Time mapping mismatch")
    mode = validate_contact_mode(m.get("contact_mode", "both"))
    frozen = {"inputs_sha256": {k: v["digest"] for k, v in m["inputs"].items()},
              "topology_cache_sha256": m["topology_cache"]["sha256"], "branch": branch,
              "full_frames": frames, "dt_ns": dt, "time_origin_ns": origin, "contact_definition": definition}
    for key in ("contact_mode", "node_selection"):
        if key in m:
            frozen[key] = m[key]
    _require(signature(frozen) == m["source_contacts"]["reproducibility_signature"], "Upstream scientific signature mismatch")
    _require(set(m["artifact_sha256"]) == {"nodes.npz", "occupancy.npz"}, "Unexpected occupancy artifact schema")
    nodes = _checked_npz(directory/"nodes.npz", m["artifact_sha256"]["nodes.npz"], stamps)
    # Reuse node validation; occupancy metadata carries the upstream dimensions,
    # but does not itself claim to contain or revalidate any coordinates.
    count = (m["node_selection"]["node_count"] if "node_selection" in m else
             m["topology_summary"]["ca_atoms"])
    n = _nodes(nodes, dict(m, coordinate_shape_per_frame=[count, 3]), branch)
    _require(m["node_array_shape"] == [n], "Node dimension mismatch")
    _require(mode != "inter" or len(np.unique(nodes["subunits"])) >= 2, "Inter input requires at least two VPs")
    e = _checked_npz(directory/"occupancy.npz", m["artifact_sha256"]["occupancy.npz"], stamps)
    _require(set(e) == {"node_i", "node_j", "frames_present", "occupancy", "is_intra", "full_frames", "time_ns", "branch"},
             "Invalid occupancy array schema")
    size = _integer(m["union_edges"], "union edges")
    _require(m["edge_array_shape"] == [size], "Edge dimension mismatch")
    _require(size == 0 or f <= np.iinfo(np.int64).max//(2*size), "Frame-count sums exceed int64")
    for name, dtype in (("node_i", "int32"), ("node_j", "int32"), ("frames_present", "int64"),
                        ("occupancy", "float64"), ("is_intra", "bool")):
        _vector(e[name], dtype, size, name)
    _vector(e["full_frames"], "int64", f, "full_frames")
    _vector(e["time_ns"], "float64", f, "time_ns")
    _scalar(e["branch"], branch, "occupancy branch")
    _require(np.array_equal(e["full_frames"], frames) and np.array_equal(e["time_ns"], m["time_ns"]), "Array frame/time mismatch")
    i, j = e["node_i"], e["node_j"]
    _require(np.all((i >= 0) & (i < j) & (j < n)), "Noncanonical or out-of-bounds edges")
    keys = i.astype(np.int64)*n+j
    _require(np.all(keys[1:] > keys[:-1]), "Duplicate or unsorted edges")
    intra = nodes["subunits"][i] == nodes["subunits"][j]
    _require(np.array_equal(intra, e["is_intra"]), "Incorrect intra/inter classification")
    if mode != "both":
        _require(np.all(intra == (mode == "intra")), "Edges violate upstream contact mode")
    _require(not np.any(intra & (np.abs(nodes["resids"][i].astype(np.int64)-nodes["resids"][j]) <= sequence_exclusion(kind))),
             "Forbidden same-copy sequence pair")
    counts = e["frames_present"]
    _require(np.all((counts >= 1) & (counts <= f)), "Invalid edge presence counts")
    _require(np.array_equal(e["occupancy"], counts/f), "Occupancy disagrees with frame denominator")
    totals = dict(edge_appearances=int(counts.sum()), intra_union_edges=int(intra.sum()),
                  inter_union_edges=int((~intra).sum()), intra_appearances=int(counts[intra].sum()),
                  inter_appearances=int(counts[~intra].sum()))
    for key, value in totals.items():
        _require(_integer(m[key], key) == value, f"Incorrect {key}")
    semantic = array_signature({**nodes, **e})
    _require(semantic == m["array_content_signature"], "Occupancy array signature mismatch")
    _require(signature({"source": m["source_contacts"]["reproducibility_signature"],
                        "rule": "presence_per_selected_frame_v1", "arrays": semantic}) == m["reproducibility_signature"],
             "Occupancy scientific signature mismatch")
    result = OccupancyInput(directory, m, digest, nodes, e, kind, mode, stamps)
    result.check_unchanged()
    return result


@dataclass(frozen=True)
class OccupancySelection:
    """Induced subgraph with row mappings into the validated input artifacts."""
    node_rows: np.ndarray
    edge_rows: np.ndarray
    node_i: np.ndarray
    node_j: np.ndarray
    metadata: dict
    contact_mode: str
    included_categories: list[str]


def select_occupancy(source, *, subunits=None, residues=None, residue_range=None,
                     vp_residues=None, contact_mode=None):
    """Narrow available nodes/categories without changing the frame denominator."""
    nodes, edges = source.nodes, source.edges
    selection = select_node_rows(nodes["resids"], nodes["subunits"], subunits=subunits, residues=residues,
                                 residue_range=residue_range, vp_residues=vp_residues)
    rows = selection.source_node_indices
    mode = validate_contact_mode(contact_mode if contact_mode is not None else
                                 ("intra" if len(selection.metadata["subunits"]) == 1 else source.contact_mode))
    if mode == "inter" and len(selection.metadata["subunits"]) < 2:
        raise ValueError("Inter-subunit analysis requires at least two selected VPs")
    categories = {"both": {"intra", "inter"}, "intra": {"intra"}, "inter": {"inter"}}
    if not categories[mode] <= categories[source.contact_mode]:
        raise ValueError(f"Source contains only {source.contact_mode} contacts; cannot recover requested {mode} categories")
    remap = np.full(len(nodes["resids"]), -1, dtype=np.int32)
    remap[rows] = np.arange(len(rows), dtype=np.int32)
    i, j = remap[edges["node_i"]], remap[edges["node_j"]]
    keep = (i >= 0) & (j >= 0)
    if mode != "both":
        keep &= edges["is_intra"] == (mode == "intra")
    return OccupancySelection(rows, np.flatnonzero(keep).astype(np.int64), i[keep], j[keep],
                              selection.metadata, mode, sorted(categories[mode]))
