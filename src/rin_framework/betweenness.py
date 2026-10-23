"""Copy-aware node betweenness on a validated aggregate occupancy graph."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import random
import shlex
import sys
import time

import numpy as np

from . import __version__
from .occupancy import _require, _write_json
from .occupancy_io import array_signature, load_occupancy, select_occupancy
from .profiles import validate_branch
from .provenance import sha256_file, signature
from .residue_stats import IDENTITY_COLUMNS, _statistics
from .selection import parse_vp_residues
from .storage import COMPRESSION_CHOICES, DEFAULT_COMPRESSION, npz_writer

BC_DEFINITION = {
    "graph": "Undirected induced graph on selected physical (subunit_id, residue_id) nodes",
    "edge_cost": "1 / occupancy", "occupancy_threshold": None,
    "endpoints": False, "normalized": True,
    "normalization": "2 / ((N-1)*(N-2)) for unordered pairs; N includes all selected nodes and isolates",
    "small_graphs": "Zero for N < 3", "unreachable_pairs": "Zero contribution; no component renormalization",
    "estimator": "Uniform source sampling without replacement; all targets; normalized subset BC multiplied by N/k",
    "sampling_order": "Canonical selected occupancy node order; random.Random(seed).sample(range(N), k)",
    "precision": "Float64 reciprocal occupancy; NetworkX floating-point shortest-path equality; no rounding tolerance",
    "rank": "Competition rank (1,1,3); exact float ties; CSV ties ordered by original node index",
    "interpretation": "Aggregate-window shortest paths, not time-respecting paths, energy or a validated mechanism",
}
VALUE_COLUMNS = ("betweenness", "betweenness_rank", "degree", "strength", "component_id",
                 "component_size", "component_sampled_sources", "is_sampled_source")


def _sampling_parameters(sample_nodes, seed):
    if sample_nodes is not None and (type(sample_nodes) is not int or sample_nodes < 1):
        raise ValueError("sample_nodes must be a positive integer or None for exact computation")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")


def _compute(n, i, j, occupancy, sample_nodes, seed):
    """Inputs are canonical arrays validated by load_occupancy/select_occupancy."""
    try:
        import networkx as nx
    except ImportError as error:
        raise ValueError("Betweenness requires NetworkX in this Python environment (validated with 3.3)") from error
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_weighted_edges_from(
        ((int(a), int(b), 1.0 / float(p)) for a, b, p in zip(i, j, occupancy)), weight="cost")
    k = n if sample_nodes is None else min(sample_nodes, n)
    approximate = k < n
    sources = random.Random(seed).sample(range(n), k) if approximate else list(range(n))
    sampled = np.zeros(n, dtype=bool)
    sampled[sources] = True
    component_id = np.empty(n, dtype=np.int32)
    component_size = np.empty(n, dtype=np.int32)
    component_sources = np.empty(n, dtype=np.int32)
    components = []
    for cid, component in enumerate(nx.connected_components(graph)):
        rows = sorted(component)
        hits = int(sampled[rows].sum())
        component_id[rows], component_size[rows], component_sources[rows] = cid, len(rows), hits
        components.append({"component_id": cid, "nodes": len(rows), "sampled_sources": hits})
    values = np.zeros(n, dtype=np.float64)
    started = time.perf_counter()
    if n > 2 and len(i):
        # Explicit subset scaling preserves the legacy N/k estimator even when
        # NetworkX changes the sampling correction in betweenness_centrality(k=...).
        result = nx.betweenness_centrality_subset(
            graph, sources=sources, targets=list(range(n)), normalized=True, weight="cost")
        values = np.asarray([result[v] for v in range(n)], dtype=np.float64) * (n / k)
    elapsed = time.perf_counter() - started
    _require(np.isfinite(values).all() and np.all(values >= 0), "Invalid betweenness values")
    if not approximate:
        _require(np.all(values <= 1 + 1e-12), "Exact normalized betweenness exceeds one")
    # Stable descending ranks; equal values share rank, including zero isolates.
    order = np.argsort(-values, kind="stable")
    starts = np.r_[True, values[order][1:] != values[order][:-1]]
    ranks = np.empty(n, dtype=np.int32)
    ranks[order] = np.maximum.accumulate(np.where(starts, np.arange(n) + 1, 0))
    return dict(betweenness=values, betweenness_rank=ranks, component_id=component_id,
                component_size=component_size, component_sampled_sources=component_sources,
                is_sampled_source=sampled), sources, components, elapsed, nx.__version__


def run_residue_betweenness(*, occupancy_dir, branch, output_dir, subunits=None, residues=None,
                           residue_range=None, vp_residues=None, contact_mode=None,
                           sample_nodes=200, seed=42, compression=DEFAULT_COMPRESSION, command=None):
    """Compute BC after narrowing the graph. sample_nodes=None requests exact BC.

    Reuse cached occupancy only; preserve its frame denominator, contact rules
    and all selected nodes. Outputs require a fresh directory.
    """
    started = time.perf_counter()
    _sampling_parameters(sample_nodes, seed)
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    save = npz_writer(compression)
    source = load_occupancy(occupancy_dir, branch)
    m, nodes, edges = source.metadata, source.nodes, source.edges
    selection = select_occupancy(source, subunits=subunits, residues=residues, residue_range=residue_range,
                                 vp_residues=vp_residues, contact_mode=contact_mode)
    rows, erows, mode = selection.node_rows, selection.edge_rows, selection.contact_mode
    n, f = len(rows), m["frame_count"]
    i, j = selection.node_i, selection.node_j
    counts, intra = edges["frames_present"][erows], edges["is_intra"][erows]
    topology_rows = nodes.get("source_node_indices", np.arange(len(nodes["resids"]), dtype=np.int32))
    metrics, sources, components, compute_seconds, nx_version = _compute(
        n, i, j, edges["occupancy"][erows], sample_nodes, seed)
    sampled_count = len(sources)
    approximate = sampled_count < n
    stats = _statistics(n, i, j, counts, intra, f)
    table = dict(node_index=np.arange(n, dtype=np.int32), source_occupancy_node_index=rows,
                 source_topology_node_index=topology_rows[rows], subunit_id=nodes["subunits"][rows],
                 residue_id=nodes["resids"][rows], residue_name=nodes["resnames"][rows],
                 ca_atom_index=nodes["atom_indices"][rows], degree=stats["degree_total"],
                 strength=stats["strength_total"], **metrics)
    arrays = dict(**table, sampled_source_node_index=np.asarray(sources, dtype=np.int32),
                  full_frames=edges["full_frames"], time_ns=edges["time_ns"],
                  branch=np.asarray(branch), contact_kind=np.asarray(source.contact_kind), contact_mode=np.asarray(mode))
    content_signature = array_signature(arrays)
    sampling = dict(requested_sample_nodes=sample_nodes, source_count=sampled_count, approximate=approximate,
                    seed=seed if approximate else None, source_node_indices=sources,
                    source_identities=[[int(table["subunit_id"][v]), int(table["residue_id"][v])] for v in sources])
    summary = dict(nodes=n, union_edges=len(i), isolated_nodes=int((table["degree"] == 0).sum()),
                   intra_union_edges=int(intra.sum()), inter_union_edges=int((~intra).sum()),
                   component_count=len(components), largest_component_nodes=max(c["nodes"] for c in components),
                   components_without_sampled_source=sum(c["sampled_sources"] == 0 for c in components),
                   nontrivial_components_without_sampled_source=sum(c["nodes"] > 2 and c["sampled_sources"] == 0 for c in components),
                   nodes_in_nontrivial_unsampled_components=sum(c["nodes"] for c in components if c["nodes"] > 2 and c["sampled_sources"] == 0),
                   positive_betweenness_nodes=int((table["betweenness"] > 0).sum()),
                   max_betweenness=float(table["betweenness"].max()))
    metadata = {key: m[key] for key in ("inputs", "topology_cache", "topology_metadata", "topology_summary", "trajectory",
                "actual_atom_count", "actual_frame_count", "source_time_ns", "full_frames", "time_ns", "frame_count",
                "contact_definition", "precision", "stage")}
    metadata.update(schema_version=1, package_version=__version__, state="running", branch=branch,
        analysis_scope="residue_betweenness", contact_kind=source.contact_kind, contact_mode=mode,
        upstream_contact_mode=source.contact_mode, included_categories=selection.included_categories,
        representation="physical_copy_aware", analysis_selection=selection.metadata,
        upstream_node_selection=m.get("node_selection"), betweenness_definition=BC_DEFINITION,
        sampling=sampling, components=components, backend="networkx_cpu",
        source_occupancy={"path": str(source.directory), "relative_path": os.path.relpath(source.directory, output_dir),
                          "metadata_sha256": source.metadata_sha256, "artifact_sha256": m["artifact_sha256"],
                          "reproducibility_signature": m["reproducibility_signature"], "package_version": m["package_version"]},
        input_check={"occupancy_files": "Full SHA256; schemas, scientific signatures, frames and graph invariants",
                     "raw_inputs_rechecked": False, "contact_frames_rechecked": False,
                     "upstream_input_check": m["input_check"]},
        node_array_shape=[n], time_array_shape=[f], sampled_source_array_shape=[sampled_count],
        csv_shape=[n, len(IDENTITY_COLUMNS)+len(VALUE_COLUMNS)+1],
        csv_columns=[*IDENTITY_COLUMNS, "contact_mode", *VALUE_COLUMNS],
        csv_order="Descending betweenness, then ascending original node index; NPZ retains canonical node order",
        summary=summary, storage={"format": "npz and utf-8 CSV", "compression": compression, "lossless": True},
        array_content_signature=content_signature,
        reproducibility_signature=signature({"source": m["reproducibility_signature"], "selection": selection.metadata,
            "contact_mode": mode, "definition": BC_DEFINITION, "sampling": sampling, "arrays": content_signature}),
        random_seed=sampling["seed"], command=command, python_executable=sys.executable,
        created_utc=datetime.now(timezone.utc).isoformat(),
        timings_seconds={"betweenness_compute": compute_seconds},
        versions={"python": platform.python_version(), "numpy": np.__version__, "networkx": nx_version},
        code_sha256={str(p.relative_to(Path(__file__).resolve().parents[1])): sha256_file(p)
                     for p in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))})
    source.check_unchanged()
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        _write_json(output_dir/"metadata.json", metadata)
        save(output_dir/"residue_betweenness.npz", **arrays)
        with (output_dir/"residue_betweenness.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(metadata["csv_columns"])
            for row in np.argsort(-table["betweenness"], kind="stable"):
                writer.writerow([*(table[k][row].item() for k in IDENTITY_COLUMNS), mode,
                    *(format(table[k][row].item(), ".17g") if table[k].dtype.kind == "f" else table[k][row].item()
                      for k in VALUE_COLUMNS)])
        (output_dir/"README.md").write_text(
            "# Residue betweenness centrality\n\n"
            f"Branch {branch}; layer {source.contact_kind}; mode {mode}; {n} physical nodes; {len(i)} edges.\n"
            f"{f} frames, {m['time_ns'][0]:g}–{m['time_ns'][-1]:g} ns.\n"
            f"{'Approximate' if approximate else 'Exact'} CPU BC using {sampled_count} source nodes; seed {sampling['seed']}.\n\n"
            "Undirected shortest paths use cost=1/occupancy on all observed edges, with no occupancy threshold.\n"
            "Endpoints are excluded. Normalization uses ALL selected nodes, including isolates, not each component.\n"
            "Selection precedes path finding: a selected VP/interface result is not a row filter of full-capsid BC.\n"
            "Exact means all sources, still using legacy float64 costs; floating-point ties can affect path counts.\n"
            "Approximation samples sources uniformly without replacement and scales subset BC by N/k.\n"
            "Components without sampled sources have zero estimates, not established zero exact BC; inspect coverage.\n"
            "Approximate values may exceed one and are not clipped. Increase source count or use exact for sensitivity.\n\n"
            "CSV is sorted by decreasing BC; ties share competition rank and are ordered by node index.\n"
            "NPZ retains canonical node order and records sampled source order plus full frame/time arrays.\n"
            "degree and strength refer to this selected graph; strength is the sum of incident occupancies.\n"
            "All source indices and original VP/residue identities are retained. Metadata records graph/method,\n"
            "source identities, component coverage, hashes, versions and command. Only occupancy was reread.\n\n"
            "These are aggregate-window network roles, not temporal paths, validated hubs or biological mechanisms.\n",
            encoding="utf-8")
        metadata["artifact_sha256"] = {name: sha256_file(output_dir/name) for name in
                                       ("residue_betweenness.npz", "residue_betweenness.csv", "README.md")}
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
    parser = argparse.ArgumentParser(description="Compute occupancy-weighted residue betweenness (CPU); no trajectory read.")
    parser.add_argument("--occupancy-dir", type=Path, required=True)
    parser.add_argument("--branch", type=validate_branch, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subunits", type=int, nargs="+", help="Original zero-based VP IDs; default all available")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--residues", type=int, nargs="+")
    group.add_argument("--residue-range", type=int, nargs=2, metavar=("START", "END"))
    group.add_argument("--vp-residues", action="append", metavar="VP:RESID,RESID")
    parser.add_argument("--contact-mode", choices=["intra", "inter", "both"], help="Inherit input; one VP defaults to intra")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--sample-nodes", type=int, default=200, help="Source samples, default 200; >=N gives exact BC")
    sampling.add_argument("--exact", action="store_true", help="All sources; can be slow on a whole capsid")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compression", choices=COMPRESSION_CHOICES, default=DEFAULT_COMPRESSION)
    args = parser.parse_args(argv)
    command = shlex.join(sys.orig_argv) if argv is None else shlex.join([sys.executable, "residue_betweenness.py", *argv])
    try:
        metadata = run_residue_betweenness(occupancy_dir=args.occupancy_dir, branch=args.branch, output_dir=args.output_dir,
            subunits=args.subunits, residues=args.residues, residue_range=args.residue_range,
            vp_residues=parse_vp_residues(args.vp_residues), contact_mode=args.contact_mode,
            sample_nodes=None if args.exact else args.sample_nodes, seed=args.seed,
            compression=args.compression, command=command)
    except (ValueError, TypeError, KeyError, IndexError, OSError) as error:
        parser.exit(2, f"Residue betweenness failed: {error}\n")
    print(json.dumps({k: metadata[k] for k in
          ("state", "branch", "contact_kind", "contact_mode", "frame_count", "summary", "timings_seconds")}))
    return 0
