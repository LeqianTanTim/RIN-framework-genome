"""Per-residue degree and occupancy-weighted strength from validated caches."""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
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

IDENTITY_COLUMNS = ("node_index", "source_occupancy_node_index", "source_topology_node_index",
                    "subunit_id", "residue_id", "residue_name", "ca_atom_index")
METRIC_COLUMNS = tuple(f"{metric}_{scope}" for metric in ("degree", "contact_frames", "strength")
                       for scope in ("total", "intra", "inter"))
STATISTICS_DEFINITION = {
    "degree": "Number of distinct neighbours contacted in at least one selected frame; unnormalised",
    "contact_frames": "Sum of incident edge frames_present; exact integer count",
    "strength": "contact_frames / selected_frame_count; sum of incident occupancies; mean instantaneous degree",
    "scope": "Induced subgraph on selected physical nodes; each undirected edge contributes to both endpoints",
    "occupancy_threshold": None, "isolated_nodes": "Retained with zero values",
    "excluded_categories": "Zero contribution to this selected graph; not evidence of physical absence",
}


def _statistics(n, i, j, counts, intra, frame_count):
    metrics = {}
    for scope, keep in (("intra", intra), ("inter", ~intra)):
        a, b, c = i[keep], j[keep], counts[keep]
        degree = (np.bincount(a, minlength=n)+np.bincount(b, minlength=n)).astype(np.int64)
        appearances = np.zeros(n, dtype=np.int64)
        np.add.at(appearances, a, c)
        np.add.at(appearances, b, c)
        metrics[f"degree_{scope}"] = degree
        metrics[f"contact_frames_{scope}"] = appearances
    for metric in ("degree", "contact_frames"):
        metrics[f"{metric}_total"] = metrics[f"{metric}_intra"]+metrics[f"{metric}_inter"]
    for scope in ("total", "intra", "inter"):
        metrics[f"strength_{scope}"] = metrics[f"contact_frames_{scope}"]/frame_count
    _require(int(metrics["degree_total"].sum()) == 2*len(i), "Degree sum invariant failed")
    _require(int(metrics["contact_frames_total"].sum()) == 2*int(counts.sum()), "Contact-frame sum invariant failed")
    return metrics


def run_residue_statistics(*, occupancy_dir, branch, output_dir, subunits=None, residues=None,
                           residue_range=None, vp_residues=None, contact_mode=None,
                           compression=DEFAULT_COMPRESSION, command=None):
    """Summarise a fixed occupancy window without reading coordinates.

    Selection can only narrow the available nodes and edge categories. Without
    a mode override, inherit the upstream mode, except one selected VP uses
    intra. A missing upstream category is an error, even if its table is empty.
    """
    started = time.perf_counter()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    save = npz_writer(compression)
    source = load_occupancy(occupancy_dir, branch)
    m, nodes, edges = source.metadata, source.nodes, source.edges
    selection = select_occupancy(source, subunits=subunits, residues=residues, residue_range=residue_range,
                                 vp_residues=vp_residues, contact_mode=contact_mode)
    rows, mode = selection.node_rows, selection.contact_mode
    i, j = selection.node_i, selection.node_j
    counts, intra = edges["frames_present"][selection.edge_rows], edges["is_intra"][selection.edge_rows]
    f, n = m["frame_count"], len(rows)
    metrics = _statistics(n, i, j, counts, intra, f)
    topology_rows = nodes.get("source_node_indices", np.arange(len(nodes["resids"]), dtype=np.int32))
    table = dict(node_index=np.arange(n, dtype=np.int32), source_occupancy_node_index=rows,
                 source_topology_node_index=topology_rows[rows], subunit_id=nodes["subunits"][rows],
                 residue_id=nodes["resids"][rows], residue_name=nodes["resnames"][rows],
                 ca_atom_index=nodes["atom_indices"][rows], **metrics)
    arrays = dict(**table, full_frames=edges["full_frames"], time_ns=edges["time_ns"],
                  branch=np.asarray(branch), contact_kind=np.asarray(source.contact_kind), contact_mode=np.asarray(mode))
    content_signature = array_signature(arrays)
    summary = dict(nodes=n, isolated_nodes=int((metrics["degree_total"] == 0).sum()), union_edges=len(i),
                   edge_appearances=int(counts.sum()), intra_union_edges=int(intra.sum()), inter_union_edges=int((~intra).sum()),
                   intra_appearances=int(counts[intra].sum()), inter_appearances=int(counts[~intra].sum()))
    for scope in ("total", "intra", "inter"):
        summary[f"degree_sum_{scope}"] = int(metrics[f"degree_{scope}"].sum())
        summary[f"contact_frames_sum_{scope}"] = int(metrics[f"contact_frames_{scope}"].sum())
        summary[f"strength_sum_{scope}"] = float(metrics[f"strength_{scope}"].sum())
        summary[f"mean_degree_{scope}"] = float(metrics[f"degree_{scope}"].mean())
        summary[f"mean_strength_{scope}"] = float(metrics[f"strength_{scope}"].mean())
    metadata = {key: m[key] for key in ("inputs", "topology_cache", "topology_metadata", "topology_summary", "trajectory",
                "actual_atom_count", "actual_frame_count", "source_time_ns", "full_frames", "time_ns", "frame_count",
                "contact_definition", "precision", "stage")}
    metadata.update(schema_version=1, package_version=__version__, state="running", branch=branch,
        analysis_scope="residue_degree_strength", contact_kind=source.contact_kind, contact_mode=mode,
        upstream_contact_mode=source.contact_mode, included_categories=selection.included_categories,
        representation="physical_copy_aware", analysis_selection=selection.metadata,
        upstream_node_selection=m.get("node_selection"), statistics_definition=STATISTICS_DEFINITION,
        source_occupancy={"path": str(source.directory), "relative_path": os.path.relpath(source.directory, output_dir),
                          "metadata_sha256": source.metadata_sha256, "artifact_sha256": m["artifact_sha256"],
                          "reproducibility_signature": m["reproducibility_signature"], "package_version": m["package_version"]},
        input_check={"occupancy_files": "Full SHA256; array schemas, source/scientific signatures, frames and graph invariants",
                     "raw_inputs_rechecked": False, "contact_frames_rechecked": False,
                     "upstream_input_check": m["input_check"]},
        node_array_shape=[n], time_array_shape=[f], csv_shape=[n, len(IDENTITY_COLUMNS)+len(METRIC_COLUMNS)+1],
        csv_columns=[*IDENTITY_COLUMNS, "contact_mode", *METRIC_COLUMNS], summary=summary,
        storage={"format": "npz and utf-8 CSV", "compression": compression, "lossless": True},
        array_content_signature=content_signature,
        reproducibility_signature=signature({"source": m["reproducibility_signature"], "selection": selection.metadata,
            "contact_mode": mode, "statistics_definition": STATISTICS_DEFINITION, "arrays": content_signature}),
        random_seed=None, command=command, python_executable=sys.executable,
        created_utc=datetime.now(timezone.utc).isoformat(),
        versions={"python": platform.python_version(), "numpy": np.__version__},
        code_sha256={str(p.relative_to(Path(__file__).resolve().parents[1])): sha256_file(p)
                     for p in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))})
    source.check_unchanged()
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        _write_json(output_dir/"metadata.json", metadata)
        save(output_dir/"residue_statistics.npz", **arrays)
        with (output_dir/"residue_statistics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(metadata["csv_columns"])
            for row in range(n):
                writer.writerow([*(table[k][row].item() for k in IDENTITY_COLUMNS), mode,
                    *(format(table[k][row].item(), ".17g") if table[k].dtype.kind == "f" else table[k][row].item()
                      for k in METRIC_COLUMNS)])
        (output_dir/"README.md").write_text(
            "# Residue degree and strength\n\n"
            f"Branch: {branch}; contact layer: {source.contact_kind}; contact mode: {mode}.\n"
            f"{n} physical residue nodes; {f} frames, {m['time_ns'][0]:g}–{m['time_ns'][-1]:g} ns.\n\n"
            "degree = distinct neighbours contacted at least once in this window.\n"
            "contact_frames = summed incident edge presence counts.\n"
            "strength = contact_frames / frame_count = mean instantaneous number of neighbours.\n"
            "Each metric is reported as total, intra and inter. Zero-degree nodes are retained.\n"
            "The contact_mode column records included categories; an excluded category contributes zero,"
            " which is not evidence that such contacts are physically absent.\n\n"
            "residue_statistics.csv and residue_statistics.npz contain the same per-node values;"
            " NPZ also includes the exact frame/time arrays. No occupancy threshold, normalisation or VP collapse is applied.\n"
            "Physical VP/residue IDs are unchanged. source_occupancy_node_index refers to the input node table;"
            " source_topology_node_index refers to the original cache's node table; ca_atom_index is a source atom index.\n\n"
            "metadata.json preserves method, selection, input and code fingerprints, commands and file hashes."
            " source_occupancy.relative_path is relative to this directory. Only the occupancy artifacts were reread.\n"
            "These are graph summaries, not validated hubs or biological mechanisms.\n", encoding="utf-8")
        metadata["artifact_sha256"] = {name: sha256_file(output_dir/name) for name in
                                       ("residue_statistics.npz", "residue_statistics.csv", "README.md")}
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
    parser = argparse.ArgumentParser(description="Compute residue degree/strength directly from CA occupancy.")
    parser.add_argument("--occupancy-dir", type=Path, required=True)
    parser.add_argument("--branch", type=validate_branch, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subunits", type=int, nargs="+", help="Original zero-based VP IDs; default all available")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--residues", type=int, nargs="+")
    group.add_argument("--residue-range", type=int, nargs=2, metavar=("START", "END"))
    group.add_argument("--vp-residues", action="append", metavar="VP:RESID,RESID")
    parser.add_argument("--contact-mode", choices=["intra", "inter", "both"], help="Inherit input mode; one selected VP defaults to intra")
    parser.add_argument("--compression", choices=COMPRESSION_CHOICES, default=DEFAULT_COMPRESSION)
    args = parser.parse_args(argv)
    command = shlex.join(sys.orig_argv) if argv is None else shlex.join([sys.executable, "residue_statistics.py", *argv])
    try:
        metadata = run_residue_statistics(occupancy_dir=args.occupancy_dir, branch=args.branch, output_dir=args.output_dir,
            subunits=args.subunits, residues=args.residues, residue_range=args.residue_range,
            vp_residues=parse_vp_residues(args.vp_residues), contact_mode=args.contact_mode,
            compression=args.compression, command=command)
    except (ValueError, TypeError, KeyError, IndexError, OSError) as error:
        parser.exit(2, f"Residue statistics failed: {error}\n")
    print(json.dumps({k: metadata[k] for k in
          ("state", "branch", "contact_kind", "contact_mode", "frame_count", "summary")}))
    return 0
