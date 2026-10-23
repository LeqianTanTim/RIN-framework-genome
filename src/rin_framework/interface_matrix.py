"""Rectangular, copy-aware CA contact matrices for an ordered pair of VPs."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shlex
import sys
import time

import numpy as np

from . import __version__
from .occupancy import _require, _write_json
from .occupancy_io import array_signature, load_occupancy, select_occupancy
from .profiles import validate_branch
from .provenance import sha256_file, signature
from .selection import parse_vp_residues
from .storage import COMPRESSION_CHOICES, DEFAULT_COMPRESSION, npz_writer

AXIS_FIELDS = ("residue_id", "residue_name", "source_occupancy_node_index",
               "source_topology_node_index", "ca_atom_index")
AXIS_COLUMNS = ("axis", "axis_index", "subunit_id", *AXIS_FIELDS)
MATRIX_DEFINITION = {
    "representation": "physical_copy_aware",
    "node_identity": ["subunit_id", "residue_id"],
    "orientation": "First requested VP is the row axis, second is the column axis; reversing them transposes the matrix",
    "axis_order": "Selected nodes in input node-table order; all selected residues retained",
    "scope": "Inter-subunit edges only; both endpoints must be selected",
    "frames_present": "Integer count for each row/column residue pair; each edge stored once",
    "occupancy": "frames_present / frame_count; all input frames including zero-contact frames",
    "zero": "No contact observed for this selected residue pair under the inherited definition and frame window",
    "missing_selection": "Unavailable nodes or inter category are errors, never filled with zero",
    "occupancy_threshold": None,
    "symmetry": "A bipartite block, not a symmetric adjacency matrix; equal residue IDs on different VPs remain eligible",
    "axis_strength": "Sum integer counts along the opposite axis then divide by frame_count for exact inter Strength",
}


def run_ca_interface_matrix(*, occupancy_dir, branch, output_dir, subunits,
                            residues=None, residue_range=None, vp_residues=None,
                            compression=DEFAULT_COMPRESSION, command=None):
    """Save a two-VP matrix and explicit axes without rereading coordinates.

    ``subunits`` must contain exactly two distinct available IDs. Its order is
    significant; residue argument order is normalized by the shared selector.
    """
    started = time.perf_counter()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    save = npz_writer(compression)
    try:
        subunits = list(subunits)
    except TypeError as error:
        raise ValueError("Select exactly two distinct VPs in row, column order") from error
    _require(len(subunits) == 2, "Select exactly two distinct VPs in row, column order")
    source = load_occupancy(occupancy_dir, branch)
    if source.contact_kind != "ca":
        raise ValueError("This CA matrix/overview renderer requires a CA layer")
    selection = select_occupancy(source, subunits=subunits, residues=residues,
                                 residue_range=residue_range, vp_residues=vp_residues, contact_mode="inter")
    # The shared selector validates integer IDs before this conversion.
    row_vp, column_vp = map(int, subunits)
    m, nodes, edges = source.metadata, source.nodes, source.edges
    selected = selection.node_rows
    row_nodes = selected[nodes["subunits"][selected] == row_vp]
    column_nodes = selected[nodes["subunits"][selected] == column_vp]
    nr, nc, f = len(row_nodes), len(column_nodes), m["frame_count"]
    positions = np.full(len(nodes["resids"]), -1, dtype=np.int32)
    positions[row_nodes] = np.arange(nr, dtype=np.int32)
    positions[column_nodes] = np.arange(nc, dtype=np.int32)
    i, j = (edges[key][selection.edge_rows] for key in ("node_i", "node_j"))
    i_is_row = nodes["subunits"][i] == row_vp
    a, b = np.where(i_is_row, i, j), np.where(i_is_row, j, i)
    _require(np.all(nodes["subunits"][a] == row_vp) and np.all(nodes["subunits"][b] == column_vp),
             "Selected edges do not belong to the requested VP pair")
    counts = np.zeros((nr, nc), dtype=np.int64)
    counts[positions[a], positions[b]] = edges["frames_present"][selection.edge_rows]
    _require(np.count_nonzero(counts) == len(i) and int(counts.sum()) ==
             int(edges["frames_present"][selection.edge_rows].sum()), "Matrix edge/count conservation failed")
    arrays = dict(frames_present=counts, occupancy=counts/f,
                  row_subunit_id=np.asarray(row_vp, dtype=np.int32),
                  column_subunit_id=np.asarray(column_vp, dtype=np.int32),
                  frame_count=np.asarray(f, dtype=np.int64), full_frames=edges["full_frames"], time_ns=edges["time_ns"],
                  branch=np.asarray(branch), contact_kind=np.asarray("ca"), contact_mode=np.asarray("inter"))
    topology_rows = nodes.get("source_node_indices", np.arange(len(nodes["resids"]), dtype=np.int32))
    for axis, rows in (("row", row_nodes), ("column", column_nodes)):
        for field, values in zip(AXIS_FIELDS, (nodes["resids"][rows], nodes["resnames"][rows], rows,
                                              topology_rows[rows], nodes["atom_indices"][rows]), strict=True):
            arrays[f"{axis}_{field}"] = values
    semantic = array_signature(arrays)
    incident_rows = int(np.any(counts, axis=1).sum())
    incident_columns = int(np.any(counts, axis=0).sum())
    summary = dict(selected_nodes=nr+nc, row_nodes=nr, column_nodes=nc, edges=len(i),
                   edge_appearances=int(counts.sum()), mean_contacts_per_frame=int(counts.sum())/f,
                   incident_rows=incident_rows, incident_columns=incident_columns,
                   isolated_rows=nr-incident_rows, isolated_columns=nc-incident_columns,
                   matrix_nbytes=int(counts.nbytes+arrays["occupancy"].nbytes))
    metadata = {key: m[key] for key in ("inputs", "topology_cache", "topology_metadata", "topology_summary", "trajectory",
                "actual_atom_count", "actual_frame_count", "source_time_ns", "full_frames", "time_ns", "frame_count",
                "contact_definition", "precision", "stage")}
    metadata.update(schema_version=1, package_version=__version__, state="running", branch=branch,
        analysis_scope="ca_interface_matrix", contact_kind="ca", contact_mode="inter", included_categories=["inter"],
        upstream_contact_mode=source.contact_mode, representation="physical_copy_aware",
        analysis_selection=selection.metadata, upstream_node_selection=m.get("node_selection"),
        row_subunit_id=row_vp, column_subunit_id=column_vp, matrix_definition=MATRIX_DEFINITION,
        source_occupancy={"path": str(source.directory), "relative_path": os.path.relpath(source.directory, output_dir),
                          "metadata_sha256": source.metadata_sha256, "artifact_sha256": m["artifact_sha256"],
                          "reproducibility_signature": m["reproducibility_signature"], "package_version": m["package_version"]},
        input_check={"occupancy_files": "Full SHA256; array schemas, source/scientific signatures, frames and graph invariants",
                     "raw_inputs_rechecked": False, "contact_frames_rechecked": False, "upstream_input_check": m["input_check"]},
        matrix_shape=[nr, nc], axes_csv_shape=[nr+nc, len(AXIS_COLUMNS)], axes_csv_columns=list(AXIS_COLUMNS),
        array_schema={key: {"shape": list(value.shape), "dtype": value.dtype.str} for key, value in arrays.items()},
        summary=summary, storage={"format": "npz and utf-8 axis CSV", "compression": compression, "lossless": True},
        array_content_signature=semantic,
        reproducibility_signature=signature({"source": m["reproducibility_signature"], "selection": selection.metadata,
            "row_subunit_id": row_vp, "column_subunit_id": column_vp, "rule": MATRIX_DEFINITION, "arrays": semantic}),
        random_seed=None, command=command, python_executable=sys.executable,
        created_utc=datetime.now(timezone.utc).isoformat(),
        versions={"python": platform.python_version(), "numpy": np.__version__},
        code_sha256={str(p.relative_to(Path(__file__).resolve().parents[1])): sha256_file(p)
                     for p in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))})
    source.check_unchanged()
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        _write_json(output_dir/"metadata.json", metadata)
        save(output_dir/"interface_matrix.npz", **arrays)
        with (output_dir/"residue_axes.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(AXIS_COLUMNS)
            for axis, vp, size in (("row", row_vp, nr), ("column", column_vp, nc)):
                for index in range(size):
                    writer.writerow([axis, index, vp, *(arrays[f"{axis}_{field}"][index].item() for field in AXIS_FIELDS)])
        (output_dir/"README.md").write_text(
            "# Two-VP CA contact occupancy matrix\n\n"
            f"Branch: {branch}; rows: VP {row_vp} ({nr} residues); columns: VP {column_vp} ({nc} residues).\n"
            f"Inter-subunit edges only; {f} frames, {m['time_ns'][0]:g}–{m['time_ns'][-1]:g} ns.\n\n"
            "interface_matrix.npz contains frames_present (int64) and occupancy (float64) with shape (rows, columns). "
            "occupancy = frames_present / frame_count; all input frames, including empty ones, remain in the denominator.\n"
            "The first --subunits ID selects rows, the second columns. Swapping IDs transposes the matrix. "
            "This is a bipartite block, not a symmetric adjacency matrix; equal residue IDs on different VPs are valid pairs.\n"
            "row_* and column_* arrays give each axis's residue IDs/names, source occupancy node rows, "
            "source topology node rows and CA atom indices. residue_axes.csv lists the same mapping with an axis_index. "
            "VP IDs and indices are zero-based; residue IDs keep their original numbering. Each axis preserves input node order.\n"
            "All selected residues are retained, including zero-contact rows/columns. A zero means no contact observed "
            "under this definition/window; unavailable residues or missing inter categories are rejected. "
            "No occupancy threshold or VP collapse is applied.\n\n"
            "frames_present.sum(axis=1) / frame_count gives row residue inter Strength; axis=0 gives column Strength. "
            "Direct floating occupancy sums may differ in the last bits due to summation rounding. "
            "Count nonzero entries along the opposite axis for inter Degree. These metrics refer only to this selected VP pair.\n\n"
            "NPZ also records full_frames, time_ns, frame_count, branch, contact_kind, contact_mode and the two VP IDs. "
            "metadata.json records selection, definitions, array schemas, input/code/artifact hashes and the exact command. "
            "source_occupancy.relative_path is relative to this directory. Only occupancy artifacts were reread; "
            "raw trajectory validation is inherited. No time window change, distance search or geometric interface detection is performed.\n",
            encoding="utf-8")
        metadata["artifact_sha256"] = {name: sha256_file(output_dir/name) for name in
                                       ("interface_matrix.npz", "residue_axes.csv", "README.md")}
        source.check_unchanged()
        metadata.update(state="complete", input_stamps_unchanged=True,
                        elapsed_before_final_metadata_write_seconds=time.perf_counter()-started)
        _write_json(output_dir/"metadata.json", metadata)
    except BaseException as error:
        metadata.update(state="incomplete", error=f"{type(error).__name__}: {error}")
        _write_json(output_dir/"metadata.json", metadata)
        raise
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build a CA inter-subunit occupancy matrix for two ordered VPs.")
    parser.add_argument("--occupancy-dir", type=Path, required=True)
    parser.add_argument("--branch", type=validate_branch, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subunits", type=int, nargs=2, required=True, metavar=("ROW_VP", "COLUMN_VP"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--residues", type=int, nargs="+")
    group.add_argument("--residue-range", type=int, nargs=2, metavar=("START", "END"))
    group.add_argument("--vp-residues", action="append", metavar="VP:RESID,RESID")
    parser.add_argument("--compression", choices=COMPRESSION_CHOICES, default=DEFAULT_COMPRESSION)
    args = parser.parse_args(argv)
    command = shlex.join(sys.orig_argv) if argv is None else shlex.join([sys.executable, "ca_interface_matrix.py", *argv])
    try:
        metadata = run_ca_interface_matrix(occupancy_dir=args.occupancy_dir, branch=args.branch, output_dir=args.output_dir,
            subunits=args.subunits, residues=args.residues, residue_range=args.residue_range,
            vp_residues=parse_vp_residues(args.vp_residues), compression=args.compression, command=command)
    except (ValueError, TypeError, KeyError, IndexError, OSError) as error:
        parser.exit(2, f"CA interface matrix failed: {error}\n")
    print(json.dumps({key: metadata[key] for key in
          ("state", "branch", "row_subunit_id", "column_subunit_id", "frame_count", "matrix_shape", "summary")}))
    return 0
