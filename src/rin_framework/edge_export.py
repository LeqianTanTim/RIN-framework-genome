"""Export validated, copy-aware CA contact occupancy as a readable edge table."""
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
from .occupancy import _write_json
from .occupancy_io import array_signature, load_occupancy, select_occupancy
from .profiles import validate_branch
from .provenance import sha256_file, signature
from .selection import parse_vp_residues

COLUMNS = {
    "subunit_i": "Original zero-based VP ID of endpoint i",
    "residue_i": "Original residue ID of endpoint i",
    "residue_name_i": "Residue name of endpoint i",
    "subunit_j": "Original zero-based VP ID of endpoint j",
    "residue_j": "Original residue ID of endpoint j",
    "residue_name_j": "Residue name of endpoint j",
    "contact_type": "intra for equal VP IDs, inter otherwise",
    "frames_present": "Number of selected input frames containing this edge",
    "frame_count": "All selected input frames, including zero-contact frames",
    "occupancy": "frames_present / frame_count, unchanged from the input",
    "source_edge_index": "Zero-based row in the source occupancy.npz edge arrays",
    "source_node_i": "Zero-based row of endpoint i in the source nodes.npz",
    "source_node_j": "Zero-based row of endpoint j in the source nodes.npz",
    "ca_atom_i": "Zero-based source GRO/DCD CA atom index of endpoint i",
    "ca_atom_j": "Zero-based source GRO/DCD CA atom index of endpoint j",
}
EXPORT_DEFINITION = {
    "representation": "physical_copy_aware",
    "node_identity": ["subunit_id", "residue_id"],
    "scope": "Induced subgraph on selected nodes; both endpoints must be selected",
    "edge_order": "Input canonical edge order; source_node_i < source_node_j; no duplicates",
    "occupancy_threshold": None,
    "frame_selection": "All input occupancy frames; denominator and timing are inherited",
    "isolated_nodes": "No artificial edge rows; selected node identities and counts remain in metadata",
    "empty_graph": "CSV header only; not an error",
    "distance": "Not exported; per-frame distances are not present in an occupancy cache",
}


def export_ca_edges(*, occupancy_dir, branch, output_dir, subunits=None, residues=None,
                    residue_range=None, vp_residues=None, contact_mode=None, command=None):
    """Write edges.csv, metadata.json and README.md in a new output directory.

    Read only the validated occupancy artifacts. Selection cannot expand the
    available nodes or edge categories. CSV floats round-trip to float64 exactly.
    """
    started = time.perf_counter()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    source = load_occupancy(occupancy_dir, branch)
    selection = select_occupancy(source, subunits=subunits, residues=residues, residue_range=residue_range,
                                 vp_residues=vp_residues, contact_mode=contact_mode)
    m, nodes, edges = source.metadata, source.nodes, source.edges
    rows = selection.edge_rows
    i, j = edges["node_i"][rows], edges["node_j"][rows]
    intra, counts = edges["is_intra"][rows], edges["frames_present"][rows]
    f, n = m["frame_count"], len(selection.node_rows)
    table = dict(subunit_i=nodes["subunits"][i], residue_i=nodes["resids"][i], residue_name_i=nodes["resnames"][i],
                 subunit_j=nodes["subunits"][j], residue_j=nodes["resids"][j], residue_name_j=nodes["resnames"][j],
                 contact_type=np.where(intra, "intra", "inter"), frames_present=counts,
                 frame_count=np.full(len(rows), f, dtype=np.int64), occupancy=edges["occupancy"][rows],
                 source_edge_index=rows, source_node_i=i, source_node_j=j,
                 ca_atom_i=nodes["atom_indices"][i], ca_atom_j=nodes["atom_indices"][j])
    content_signature = array_signature(table)
    incident_nodes = len(np.unique(np.concatenate((selection.node_i, selection.node_j))))
    summary = dict(selected_nodes=n, incident_nodes=incident_nodes, isolated_nodes=n-incident_nodes,
                   edges=len(rows), intra_edges=int(intra.sum()), inter_edges=int((~intra).sum()),
                   edge_appearances=int(counts.sum()), intra_appearances=int(counts[intra].sum()),
                   inter_appearances=int(counts[~intra].sum()))
    metadata = {key: m[key] for key in ("inputs", "topology_cache", "topology_metadata", "topology_summary", "trajectory",
                "actual_atom_count", "actual_frame_count", "source_time_ns", "full_frames", "time_ns", "frame_count",
                "contact_definition", "precision", "stage")}
    metadata.update(schema_version=1, package_version=__version__, state="running", branch=branch,
        analysis_scope=f"{source.contact_kind}_edge_export", contact_kind=source.contact_kind, representation="physical_copy_aware",
        contact_mode=selection.contact_mode, upstream_contact_mode=source.contact_mode,
        included_categories=selection.included_categories, analysis_selection=selection.metadata,
        upstream_node_selection=m.get("node_selection"), export_definition=EXPORT_DEFINITION,
        source_occupancy={"path": str(source.directory), "relative_path": os.path.relpath(source.directory, output_dir),
                          "metadata_sha256": source.metadata_sha256, "artifact_sha256": m["artifact_sha256"],
                          "reproducibility_signature": m["reproducibility_signature"], "package_version": m["package_version"]},
        input_check={"occupancy_files": "Full SHA256; array schemas, source/scientific signatures, frames and graph invariants",
                     "raw_inputs_rechecked": False, "contact_frames_rechecked": False,
                     "upstream_input_check": m["input_check"]},
        csv_shape=[len(rows), len(COLUMNS)], csv_columns=list(COLUMNS), column_definitions=COLUMNS,
        summary=summary, storage={"format": "utf-8 CSV", "compression": "none", "float_format": ".17g", "lossless": True},
        array_content_signature=content_signature,
        reproducibility_signature=signature({"source": m["reproducibility_signature"], "selection": selection.metadata,
            "contact_mode": selection.contact_mode, "export_definition": EXPORT_DEFINITION,
            "columns": list(COLUMNS), "arrays": content_signature}),
        random_seed=None, command=command, python_executable=sys.executable,
        created_utc=datetime.now(timezone.utc).isoformat(),
        versions={"python": platform.python_version(), "numpy": np.__version__},
        code_sha256={str(p.relative_to(Path(__file__).resolve().parents[1])): sha256_file(p)
                     for p in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))})
    source.check_unchanged()
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        _write_json(output_dir/"metadata.json", metadata)
        with (output_dir/"edges.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(COLUMNS)
            for row in zip(*(table[k] for k in COLUMNS), strict=True):
                writer.writerow([format(x.item(), ".17g") if isinstance(x, np.floating) else x.item() for x in row])
        (output_dir/"README.md").write_text(
            f"# {source.contact_kind} contact edge table\n\n"
            f"Branch: {branch}; contact mode: {selection.contact_mode}.\n"
            f"{n} selected physical residue nodes, {len(rows)} edges; "
            f"{f} frames, {m['time_ns'][0]:g}–{m['time_ns'][-1]:g} ns.\n\n"
            "Each row is one undirected edge; physical identity is (subunit_id, residue_id). "
            "VP IDs and all source row/atom indices are zero-based; residue IDs retain original numbering. "
            "No VP collapse or occupancy threshold is applied.\n"
            "occupancy = frames_present / frame_count; zero-contact frames remain in the denominator. "
            "The CSV preserves float64 values on numeric readback.\n"
            "source_edge_index refers to the input occupancy.npz; source_node_i/j refer to its nodes.npz. "
            "These source indices are not renumbered after export selection. ca_atom_i/j refer to CA display anchors in the original GRO/DCD order; chemical contacts use their own atom geometry, never CA distances.\n"
            "Intra and inter classify equal and different VP IDs, respectively. "
            "Only edges with both endpoints selected and belonging to included categories are exported.\n"
            "Isolated selected nodes produce no edge rows; metadata records their number and the complete selected VP/residue lists. "
            "An empty graph produces a header-only CSV.\n\n"
            "metadata.json includes all column definitions, exact frame/time lists, methods, selection, provenance, "
            "code and artifact hashes. source_occupancy.relative_path is relative to this directory. "
            "Only occupancy artifacts were reread; this export does not reread trajectories, recompute distances or change the time window.\n",
            encoding="utf-8")
        metadata["artifact_sha256"] = {name: sha256_file(output_dir/name) for name in ("edges.csv", "README.md")}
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
    parser = argparse.ArgumentParser(description="Export per-layer occupancy edges and physical residue identities as CSV.")
    parser.add_argument("--occupancy-dir", type=Path, required=True)
    parser.add_argument("--branch", type=validate_branch, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subunits", type=int, nargs="+", help="Original zero-based VP IDs; default all available")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--residues", type=int, nargs="+")
    group.add_argument("--residue-range", type=int, nargs=2, metavar=("START", "END"))
    group.add_argument("--vp-residues", action="append", metavar="VP:RESID,RESID")
    parser.add_argument("--contact-mode", choices=["intra", "inter", "both"], help="Inherit input mode; one selected VP defaults to intra")
    args = parser.parse_args(argv)
    command = shlex.join(sys.orig_argv) if argv is None else shlex.join([sys.executable, "ca_edges.py", *argv])
    try:
        metadata = export_ca_edges(occupancy_dir=args.occupancy_dir, branch=args.branch, output_dir=args.output_dir,
            subunits=args.subunits, residues=args.residues, residue_range=args.residue_range,
            vp_residues=parse_vp_residues(args.vp_residues), contact_mode=args.contact_mode, command=command)
    except (ValueError, TypeError, KeyError, IndexError, OSError) as error:
        parser.exit(2, f"Contact edge export failed: {error}\n")
    print(json.dumps({k: metadata[k] for k in ("state", "branch", "contact_mode", "frame_count", "csv_shape", "summary")}))
    return 0
