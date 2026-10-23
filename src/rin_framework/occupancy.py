"""Frame-presence occupancy from separately validated contact layers."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shlex
import sys
import time

import numpy as np

from . import __version__
from .layers import layer_from_scope, AROMATIC_LAYERS, sequence_exclusion, distance_limit, event_total_key
from .profiles import validate_branch
from .contacts import CA_CUTOFF_ANGSTROM, SEQUENCE_EXCLUSION, validate_contact_mode
from .selection import subunit_contact_summary
from .provenance import file_stamp, sha256_file, signature
from .storage import COMPRESSION_CHOICES, DEFAULT_COMPRESSION, npz_writer


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, name, minimum=0):
    _require(type(value) is int and value >= minimum, f"Invalid integer {name}")
    return value


def _checked_npz(path, expected, stamps):
    before = file_stamp(path)
    _require(sha256_file(path) == expected, f"SHA256 mismatch: {path}")
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    _require(file_stamp(path) == before, f"Input changed while reading: {path}")
    stamps[path] = before
    return arrays


def _vector(array, dtype, size, name):
    _require(array.dtype == np.dtype(dtype) and array.shape == (size,), f"Invalid {name} dtype/shape")


def _scalar(array, value, name):
    _require(array.shape == () and array.item() == value, f"Inconsistent {name}")


def _source_metadata(source, branch):
    _require(source["schema_version"] == 1 and source["state"] == "complete"
             and source["analysis_scope"].startswith("multi_frame_"), "Require a complete contact run")
    layer_from_scope(source, "contacts")
    _require(source["branch"] == branch and source["topology_summary"]["branch"] == branch, "Branch mismatch")
    _require(source["stage"] in ("smoke", "exploration", "production"), "Invalid source stage")
    method = source["contact_definition"]
    spec = source["trajectory"]
    total = _integer(spec["expected_frame_count"], "frame count", 1)
    _integer(spec["expected_atom_count"], "atom count", 1)
    _require(source["actual_frame_count"] == total
             and source["actual_atom_count"] == spec["expected_atom_count"], "Source counts disagree")
    dt, origin = spec["dt_ns"], spec["time_origin_ns"]
    _require(np.isfinite(dt) and dt > 0 and np.isfinite(origin), "Invalid explicit timing")
    frames = source["full_frames"]
    _require(isinstance(frames, list) and len(frames) > 0, "Require selected frames")
    for frame in frames:
        _require(_integer(frame, "frame") < total, "Frame outside source bounds")
    _require(all(b > a for a, b in zip(frames, frames[1:])), "Frames must be distinct and increasing")
    times = [origin + f*dt for f in frames]
    _require(source["time_ns"] == times and source["source_time_ns"] == [origin, origin+(total-1)*dt],
             "Time mapping disagrees with full frame indices")
    _require(len(source["frames"]) == len(frames), "Missing frame records")
    invariant = {"inputs_sha256": {k: v["digest"] for k, v in source["inputs"].items()},
                 "topology_cache_sha256": source["topology_cache"]["sha256"],
                 "branch": branch, "full_frames": frames, "dt_ns": dt, "time_origin_ns": origin,
                 "contact_definition": method}
    for key in ("contact_mode", "node_selection"):
        if key in source:
            invariant[key] = source[key]
    validate_contact_mode(source.get("contact_mode", "both"))
    _require(signature(invariant) == source["reproducibility_signature"], "Source scientific signature mismatch")
    return frames, times


def _nodes(arrays, source, branch):
    selection = source.get("node_selection")
    n = _integer(source["topology_summary"]["ca_atoms"] if selection is None else selection["node_count"], "node count", 1)
    _require(n <= np.iinfo(np.int32).max, "Too many nodes for int32 indices")
    expected = {"atom_indices", "resids", "resnames", "subunits", "branch"}
    if selection is not None:
        expected.add("source_node_indices")
    _require(set(arrays) == expected, "Invalid node schema")
    _scalar(arrays["branch"], branch, "node branch")
    for name in ("atom_indices", "resids", "subunits"):
        _vector(arrays[name], "int32", n, name)
        _require(np.all(arrays[name] >= 0), f"Negative {name}")
    atoms, resids, subunits = (arrays[k] for k in ("atom_indices", "resids", "subunits"))
    _require(np.all(atoms[1:] > atoms[:-1]) and atoms[-1] < source["actual_atom_count"], "Invalid atom indices")
    _require(arrays["resnames"].shape == (n,) and arrays["resnames"].dtype.kind == "U", "Invalid residue names")
    topo = source["topology_summary"]
    if selection is not None:
        _selected_nodes(arrays, source)
        return n
    copies = _integer(topo["n_subunits"], "subunits", 1)
    size = _integer(topo["residues_per_subunit"], "residues per subunit", 1)
    lo, hi = topo["residue_range"]
    _require(copies*size == n and hi-lo+1 == size and topo["ca_per_subunit"] == size,
             "Topology dimensions disagree")
    _require(source["coordinate_shape_per_frame"] == [n, 3], "Coordinate dimensions disagree")
    _require(np.array_equal(subunits, np.repeat(np.arange(copies), size))
             and np.array_equal(resids, np.tile(np.arange(lo, hi+1), copies)), "Invalid copy-aware node ordering")
    _require(np.all(arrays["resnames"].reshape(copies, size) == arrays["resnames"][:size]),
             "Residue signatures differ between copies")
    return n


def _selected_nodes(arrays, source):
    """Validate the frozen subset against the full cache's identity domain."""
    s, topo = source["node_selection"], source["topology_summary"]
    atom_count_key = "ca_anchor_atom_count" if source["contact_definition"].get("layer") else "distance_atom_count"
    expected = {"schema_version", "scope", "vp_numbering", "subunits", "residues_by_subunit",
                "source_node_count", "node_count", atom_count_key}
    _require(set(s) == expected and s["schema_version"] == 1 and s["scope"] == "within_selected_nodes"
             and s["vp_numbering"] == "zero_based_source_subunit_id", "Invalid node selection schema")
    n = s["node_count"]
    copies = _integer(topo["n_subunits"], "source subunits", 1)
    size = _integer(topo["residues_per_subunit"], "source residues per VP", 1)
    lo, hi = topo["residue_range"]
    _require(topo["ca_atoms"] == copies*size == s["source_node_count"]
             and hi-lo+1 == topo["ca_per_subunit"] == size, "Invalid source topology dimensions")
    selected = s["subunits"]
    _require(isinstance(selected, list) and len(selected) > 0, "Missing selected VPs")
    for vp in selected:
        _require(_integer(vp, "VP") < copies, "Selected VP outside source topology")
    _require(selected == sorted(set(selected)) and set(s["residues_by_subunit"]) == {str(v) for v in selected},
             "Invalid selected VP mapping")
    expected_subunits, expected_resids = [], []
    for vp in selected:
        residues = s["residues_by_subunit"][str(vp)]
        _require(isinstance(residues, list) and len(residues) > 0, "Missing selected residues")
        for residue in residues:
            _require(lo <= _integer(residue, "residue") <= hi, "Selected residue outside source cache")
        _require(residues == sorted(set(residues)), "Selected residues must be sorted and unique")
        expected_subunits.extend([vp]*len(residues)); expected_resids.extend(residues)
    _require(len(expected_resids) == n and np.array_equal(arrays["resids"], expected_resids)
             and np.array_equal(arrays["subunits"], expected_subunits), "Nodes disagree with frozen selection")
    rows = arrays["source_node_indices"]
    _vector(rows, "int32", n, "source_node_indices")
    _require(np.array_equal(rows, arrays["subunits"].astype(np.int64)*size+arrays["resids"]-lo),
             "Source node row mapping disagrees with physical IDs")
    count = _integer(s[atom_count_key], "node anchor atoms", 1)
    _require(count == n
             and source["coordinate_shape_per_frame"] == [count, 3], "Selected coordinate dimensions disagree")
    _require(source.get("contact_mode", "both") != "inter" or len(selected) >= 2,
             "Inter-subunit contacts require at least two selected VPs")


def _frame_keys(arrays, record, frame, time_ns, nodes, branch, n, contact_mode="both", contact_kind="ca"):
    expected = {"node_i", "node_j", "distance", "is_intra", "full_frame", "time_ns", "branch"}
    if contact_kind != "ca":
        expected.add("event_count")
        if contact_kind == "hbond":
            expected.update(("max_angle", "donor_i_events", "donor_j_events"))
    if contact_kind == "pi_pi":
        expected.update(("normal_angle", "approach_i", "approach_j", "orientation"))
    elif contact_kind == "cation_pi":
        expected.update(("cation_node", "ring_node", "approach_angle", "vertical_displacement", "lateral_displacement"))
    _require(set(arrays) == expected, "Invalid contact array schema")
    _require(record["full_frame"] == frame and record["time_ns"] == time_ns, "Frame record mapping mismatch")
    _require(arrays["full_frame"].dtype == np.dtype("int64")
             and arrays["time_ns"].dtype == np.dtype("float64"), "Invalid frame scalar dtype")
    for name, value in (("full_frame", frame), ("time_ns", time_ns), ("branch", branch)):
        _scalar(arrays[name], value, name)
    edges = _integer(record["edges"], "edge count")
    _require(record["contact_array_shape"] == [edges], "Contact shape metadata mismatch")
    for name, dtype in (("node_i", "int32"), ("node_j", "int32"), ("distance", "float64"), ("is_intra", "bool")):
        _vector(arrays[name], dtype, edges, name)
    i, j = arrays["node_i"], arrays["node_j"]
    _require(np.all((i >= 0) & (i < j) & (j < n)), "Noncanonical or out-of-bounds pairs")
    keys = i.astype(np.int64)*n+j
    _require(np.all(keys[1:] > keys[:-1]), "Duplicate or unsorted contact pairs")
    intra = nodes["subunits"][i] == nodes["subunits"][j]
    _require(np.array_equal(intra, arrays["is_intra"]), "Incorrect intra/inter classification")
    if contact_mode != "both":
        _require(np.all(intra == (contact_mode == "intra")), "Contact violates selected intra/inter mode")
    _require(not np.any(intra & (np.abs(nodes["resids"][i].astype(np.int64)-nodes["resids"][j]) <= sequence_exclusion(contact_kind))),
             "Forbidden same-copy local sequence pair")
    distance = arrays["distance"]
    cutoff = distance_limit(contact_kind)
    _require(np.all(np.isfinite(distance) & (distance >= 0) & (distance <= cutoff)), f"Invalid layer distance")
    _require(record["intra_edges"] == int(intra.sum()) and record["inter_edges"] == int((~intra).sum()),
             "Frame intra/inter totals disagree")
    if contact_kind != "ca":
        _vector(arrays["event_count"], "int64", edges, "event_count")
        _require(np.all(arrays["event_count"] >= 1), "Invalid atom event multiplicity")
        _require(record[event_total_key(contact_kind)] == int(arrays["event_count"].sum()), "Atom event total mismatch")
        if contact_kind == "hbond":
            _vector(arrays["max_angle"], "float64", edges, "max_angle")
            _require(np.all(np.isfinite(arrays["max_angle"]) & (arrays["max_angle"] >= 120)
                     & (arrays["max_angle"] <= 180)), "Invalid accepted D-H-A angle")
            for name in ("donor_i_events", "donor_j_events"):
                _vector(arrays[name], "int64", edges, name)
                _require(np.all(arrays[name] >= 0), "Invalid donor direction count")
            _require(np.array_equal(arrays["event_count"], arrays["donor_i_events"] + arrays["donor_j_events"]),
                     "Donor direction counts disagree")
    if contact_kind == 'arg_arg':
        _require(np.all(arrays['event_count'] == 1), 'Expected one CZ pair per Arg-Arg edge')
        _require(np.all(nodes['resnames'][i] == 'ARG') and np.all(nodes['resnames'][j] == 'ARG'),
                 'Invalid Arg-Arg endpoint')
    if contact_kind in AROMATIC_LAYERS:
        _require(np.all(distance > 0) and np.all(arrays["event_count"] == 1),
                 "Fused aromatic edges require positive distances and one event per pair")
        angle_names = ("normal_angle", "approach_i", "approach_j") if contact_kind == "pi_pi" else ("approach_angle",)
        for name in angle_names:
            _vector(arrays[name], "float64", edges, name)
            _require(np.all(np.isfinite(arrays[name]) & (arrays[name] >= 0) & (arrays[name] <= 90)),
                     "Invalid aromatic acute angle")
        if contact_kind == "pi_pi":
            from .aromatic import orientation_codes, RINGS
            _vector(arrays["orientation"], "int8", edges, "orientation")
            _require(np.array_equal(arrays["orientation"], orientation_codes(
                arrays["normal_angle"], arrays["approach_i"], arrays["approach_j"])), "Incorrect pi-pi orientation")
            _require(np.all(np.isin(nodes["resnames"][i], list(RINGS)))
                     and np.all(np.isin(nodes["resnames"][j], list(RINGS))), "Invalid aromatic endpoint")
        else:
            from .aromatic import RINGS
            for name in ("cation_node", "ring_node"):
                _vector(arrays[name], "int32", edges, name)
            c, r = arrays["cation_node"], arrays["ring_node"]
            _require(np.array_equal(np.minimum(c, r), i) and np.array_equal(np.maximum(c, r), j),
                     "Cation/ring roles disagree with edge endpoints")
            _require(np.all(np.isin(nodes["resnames"][c], ["ARG", "LYS"]))
                     and np.all(np.isin(nodes["resnames"][r], list(RINGS))), "Invalid cation/ring identities")
            _require(np.all(arrays["approach_angle"] <= 60.0+1e-12), "Cation-pi angle exceeds cutoff")
            for name in ("vertical_displacement", "lateral_displacement"):
                _vector(arrays[name], "float64", edges, name)
                _require(np.all(np.isfinite(arrays[name]) & (arrays[name] >= 0)), "Invalid cation-pi displacement")
            v, lateral = arrays["vertical_displacement"], arrays["lateral_displacement"]
            _require(np.allclose(v*v+lateral*lateral, distance*distance, rtol=0, atol=1e-10),
                     "Cation-pi displacements disagree with distance")
    return keys


def _write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n")
    temporary.replace(path)


def run_contact_occupancy(*, contacts_dir, branch, output_dir, compression=DEFAULT_COMPRESSION, command=None):
    """Count each physical edge once per selected frame, including empty frames.

    All input contact hashes and schemas are checked. Only the current frame
    and running union/count arrays are retained, not all frame appearances.
    The stage is inherited; a sample cannot be relabelled as production here.
    This verifies contact artifacts, without rereading raw coordinates.
    """
    started = time.perf_counter()
    output_dir, contacts_dir = Path(output_dir).resolve(), Path(contacts_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    save = npz_writer(compression)
    validate_branch(branch)
    meta_path = contacts_dir/"metadata.json"
    stamps = {meta_path: file_stamp(meta_path)}
    source_hash = sha256_file(meta_path)
    source = json.loads(meta_path.read_text())
    frames, times = _source_metadata(source, branch)
    kind = layer_from_scope(source, "contacts")
    nodes = _checked_npz(contacts_dir/"nodes.npz", source["nodes_sha256"], stamps)
    n = _nodes(nodes, source, branch)
    union = np.empty(0, dtype=np.int64)
    counts = np.empty(0, dtype=np.int64)
    appearances = 0
    read_ms, aggregate_ms = 0., 0.
    for frame, time_ns, record in zip(frames, times, source["frames"], strict=True):
        t = time.perf_counter()
        relative = f"frames/frame_{frame:06d}.npz"
        _require(record["output"] == relative, "Unexpected frame file path")
        path = (contacts_dir/relative).resolve()
        _require(path.is_relative_to(contacts_dir), "Frame file must remain inside input directory")
        arrays = _checked_npz(path, record["sha256"], stamps)
        keys = _frame_keys(arrays, record, frame, time_ns, nodes, branch, n,
                           source.get("contact_mode", "both"), kind)
        read_ms += (time.perf_counter()-t)*1000
        t = time.perf_counter()
        merged = np.union1d(union, keys)
        updated = np.zeros(len(merged), dtype=np.int64)
        updated[np.searchsorted(merged, union)] = counts
        updated[np.searchsorted(merged, keys)] += 1  # keys are unique within this frame
        union, counts = merged, updated
        appearances += len(keys)
        aggregate_ms += (time.perf_counter()-t)*1000
        del arrays, keys
    for path, stamp in stamps.items():
        _require(file_stamp(path) == stamp, f"Input changed during aggregation: {path}")
    i, j = (union//n).astype(np.int32), (union % n).astype(np.int32)
    intra = nodes["subunits"][i] == nodes["subunits"][j]
    _require(int(counts.sum()) == appearances and np.all((counts >= 1) & (counts <= len(frames))),
             "Internal presence-count invariant failed")
    arrays = dict(node_i=i, node_j=j, frames_present=counts, occupancy=counts/len(frames), is_intra=intra,
                  full_frames=np.asarray(frames, dtype=np.int64), time_ns=np.asarray(times, dtype=np.float64),
                  branch=np.asarray(branch))
    semantic_hash = signature({name: {"dtype": a.dtype.str, "shape": list(a.shape),
                               "sha256": hashlib.sha256(a.tobytes()).hexdigest()}
                               for name, a in sorted({**nodes, **arrays}.items())})
    metadata = {key: source[key] for key in ("inputs", "topology_cache", "topology_metadata", "topology_summary",
                "trajectory", "actual_atom_count", "actual_frame_count", "source_time_ns", "contact_definition",
                "precision", "source_random_seed", "stage")}
    metadata.update(schema_version=1, package_version=__version__, state="running", branch=branch,
        analysis_scope=f"{kind}_contact_occupancy", contact_kind=kind, full_frames=frames, time_ns=times, frame_count=len(frames),
        occupancy_definition="frames_present / selected_frame_count; empty frames included; no threshold",
        representation="physical_copy_aware", random_seed=None,
        storage={"format": "npz", "compression": compression, "lossless": True},
        source_contacts={"path": str(contacts_dir), "metadata_sha256": source_hash,
                         "reproducibility_signature": source["reproducibility_signature"],
                         "package_version": source["package_version"], "nodes_sha256": source["nodes_sha256"],
                         "frames": [{k: r[k] for k in ("full_frame", "output", "sha256")} for r in source["frames"]]},
        input_check={"contact_files": "full SHA256, schema, timing, pair and classification validation",
                     "raw_inputs_rechecked": False, "upstream_raw_input_check": source["input_check"]},
        input_stamps_unchanged=True, union_edges=len(union), edge_appearances=appearances,
        intra_union_edges=int(intra.sum()), inter_union_edges=int((~intra).sum()),
        intra_appearances=int(counts[intra].sum()), inter_appearances=int(counts[~intra].sum()),
        edge_array_shape=[len(union)], node_array_shape=[n], array_content_signature=semantic_hash,
        reproducibility_signature=signature({"source": source["reproducibility_signature"],
                                             "rule": "presence_per_selected_frame_v1", "arrays": semantic_hash}),
        command=command, python_executable=sys.executable, created_utc=datetime.now(timezone.utc).isoformat(),
        versions={"python": platform.python_version(), "numpy": np.__version__},
        code_sha256={str(p.relative_to(Path(__file__).resolve().parents[1])): sha256_file(p)
                     for p in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))},
        timings_ms={"read_hash_validate_ms": read_ms, "aggregate_ms": aggregate_ms})
    for key in ("contact_mode", "node_selection"):
        if key in source:
            metadata[key] = source[key]
    for key in ("chemical_templates", "chemical_templates_sha256", "node_coordinate_role", "chemical_coordinate_shape_per_frame"):
        if key in source:
            metadata[key] = source[key]
    metadata["subunit_contact_summary"] = subunit_contact_summary(i, j, counts, nodes["subunits"], len(frames),
                                                                 source.get("contact_mode", "both"))
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        _write_json(output_dir/"metadata.json", metadata)
        t = time.perf_counter()
        save(output_dir/"nodes.npz", **nodes)
        save(output_dir/"occupancy.npz", **arrays)
        metadata["artifact_sha256"] = {name: sha256_file(output_dir/name) for name in ("nodes.npz", "occupancy.npz")}
        metadata["timings_ms"]["write_hash_ms"] = (time.perf_counter()-t)*1000
        metadata["timings_ms"]["elapsed_before_final_metadata_write_ms"] = (time.perf_counter()-started)*1000
        metadata["state"] = "complete"
        _write_json(output_dir/"metadata.json", metadata)
    except BaseException as error:
        metadata.update(state="incomplete", error=f"{type(error).__name__}: {error}")
        _write_json(output_dir/"metadata.json", metadata)
        raise
    return metadata


def run_ca_occupancy(**kwargs):
    return run_contact_occupancy(**kwargs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=f"Count per-layer edge presence across a complete selected-frame contact run.")
    parser.add_argument("--contacts-dir", type=Path, required=True)
    parser.add_argument("--branch", type=validate_branch, required=True, help="Selection name recorded in the contact metadata")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--compression", choices=COMPRESSION_CHOICES, default=DEFAULT_COMPRESSION)
    args = parser.parse_args(argv)
    command = shlex.join(sys.orig_argv) if argv is None else shlex.join([sys.executable, f"ca_occupancy.py", *argv])
    try:
        result = run_contact_occupancy(contacts_dir=args.contacts_dir, branch=args.branch, output_dir=args.output_dir,
                                  compression=args.compression, command=command)
    except (ValueError, TypeError, KeyError, IndexError, OSError) as error:
        parser.exit(2, f"Contact occupancy failed: {error}\n")
    print(json.dumps({k: result[k] for k in ("state", "branch", "frame_count", "union_edges", "edge_appearances", "timings_ms")}))
    return 0
