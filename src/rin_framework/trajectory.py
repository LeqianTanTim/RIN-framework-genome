"""Stream DCD frames through copy-aware CA contact calculators."""
from __future__ import annotations

import argparse
import hashlib
import json
import operator
import os
from pathlib import Path
import platform
import shlex
import sys
import time
from datetime import datetime, timezone

import numpy as np

from . import __version__
from .contacts import compute_ca_contacts, validate_contact_mode
from .dcd import DCDReader
from .profiles import validate_branch
from .provenance import file_stamp, sha256_file, signature, verify_source
from .topology import load_ca_topology
from .storage import COMPRESSION_CHOICES, DEFAULT_COMPRESSION, npz_writer
from .selection import select_topology, parse_vp_residues


def _write_json(path, value):
    # Replace only metadata owned by this newly created run directory.
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n")
    temporary.replace(path)


def _requested_frames(frames, count):
    selected = []
    for frame in frames:
        if isinstance(frame, (bool, np.bool_)):
            raise TypeError("Frame indices must be integers, not booleans")
        frame = operator.index(frame)
        if frame < 0 or frame >= count:
            raise ValueError(f"Frame {frame} is outside source bounds [0, {count-1}]")
        selected.append(frame)
    if not selected or any(b <= a for a, b in zip(selected, selected[1:])):
        raise ValueError("Frames must be nonempty, distinct and in increasing source-trajectory order")
    return selected


def _select_frame(reader, frame, indices):
    start = time.perf_counter()
    # The shared reader checks finite coordinates for every atom in this frame.
    selected = np.ascontiguousarray(reader.read_frame(frame)[indices])
    digest = hashlib.sha256(selected.tobytes()).hexdigest()
    return selected, (time.perf_counter()-start)*1000, digest


def run_contact_trajectory(*, trajectory_path, topology_cache, branch, frames, backend,
                      output_dir, topology_metadata=None, topology_gro=None,
                      input_check="full", stage="smoke", command=None, cuda_cache_dir=None,
                      compression=DEFAULT_COMPRESSION, subunits=None,
                      residues=None, residue_range=None, vp_residues=None, contact_mode=None):
    """Calculate requested source frames in one process, saving each immediately.

    Source fingerprints default to full SHA256 verification. Explicit input_check
    'stat' reuses known hashes after frozen-path/size/mtime checks and is recorded
    as such. The topology cache is always SHA256-checked. Timing metadata includes
    one representative-frame backend warmup; all returned frames are then timed
    after warmup. NPZ storage defaults to uncompressed; optional compression is
    lossless. Existing output directories are never overwritten.
    """
    started = time.perf_counter()
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    save_npz = npz_writer(compression)
    if backend not in ("cpu", "cuda") or input_check not in ("full", "stat"):
        raise ValueError("Choose explicit cpu/cuda backend and full/stat input check")
    if stage not in ("smoke", "exploration", "production"):
        raise ValueError("Stage must be smoke, exploration or production")
    validate_branch(branch)
    trajectory_path, topology_cache = Path(trajectory_path).resolve(), Path(topology_cache).resolve()
    metadata_path = Path(topology_metadata).resolve() if topology_metadata else topology_cache.with_name("metadata.json")
    t = time.perf_counter()
    topology = load_ca_topology(topology_cache, metadata_path, branch)
    definition = topology.source_metadata["contact_definition"]
    topology, selection = select_topology(topology, subunits=subunits, residues=residues,
                                          residue_range=residue_range, vp_residues=vp_residues)
    def calculate(xyz):
        return compute_ca_contacts(xyz, topology.residue_ids, topology.subunit_ids,
                                   backend=backend, contact_mode=mode)
    copies = np.unique(topology.subunit_ids)
    mode = validate_contact_mode(contact_mode if contact_mode is not None else ("intra" if len(copies) == 1 else "both"))
    if mode == "inter" and len(copies) < 2:
        raise ValueError("Inter-subunit contacts require at least two selected VPs")
    indices = topology.atom_indices
    topology_ms = (time.perf_counter()-t)*1000
    source = topology.source_metadata
    spec = source["trajectory"]
    selected_frames = _requested_frames(frames, spec["expected_frame_count"])
    gro_path = Path(topology_gro or source["inputs"]["topology"]["path"]).resolve()
    if gro_path.suffix.lower() != ".gro":
        raise ValueError("Topology source must be a GRO file")
    tracked = [trajectory_path, gro_path, topology_cache, metadata_path]
    stamps = {path: file_stamp(path) for path in tracked}
    t = time.perf_counter()
    validation = {"topology": verify_source(gro_path, source["inputs"]["topology"], input_check),
                  "trajectory": verify_source(trajectory_path, source["inputs"]["trajectory"], input_check)}
    input_ms = (time.perf_counter()-t)*1000
    dt, origin = spec["dt_ns"], spec["time_origin_ns"]
    timings = {"topology_load_ms": topology_ms, "source_verification_ms": input_ms,
               "dcd_structure_scan_ms": 0., "backend_warmup_ms": 0.,
               "read_select_hash_ms": 0., "contact_compute_ms": 0., "output_write_ms": 0.}
    metadata = {
        "schema_version": 1, "package_version": __version__, "state": "running",
        "stage": stage, "branch": branch, "backend": backend,
        "storage": {"format": "npz", "compression": compression, "lossless": True},
        "analysis_scope": f"multi_frame_ca_contacts", "input_check": validation,
        "inputs": {key: value["observed"] for key, value in validation.items()},
        "topology_cache": topology.cache_fingerprint, "topology_metadata": topology.metadata_fingerprint,
        "topology_summary": source["topology_summary"], "trajectory": spec,
        "source_time_ns": [origin, origin+(spec["expected_frame_count"]-1)*dt],
        "full_frames": selected_frames, "time_ns": [origin+f*dt for f in selected_frames],
        "coordinate_shape_per_frame": [len(indices), 3],
        "contact_definition": definition, "contact_mode": mode,
        "precision": "float64; CUDA fmad=false; no fast math; no periodic minimum-image transform",
        "random_seed": None, "source_random_seed": source.get("seed"),
        "command": command, "python_executable": sys.executable,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "code_sha256": {str(p.relative_to(Path(__file__).resolve().parents[1])): sha256_file(p)
                         for p in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))},
        "frames": [], "timings_ms": timings,
        "timing_scope": {
            "backend_warmup_ms": "One complete computation of the first selected frame, including backend import/context/kernel compilation; excluded from the subsequent contact timings but included in total runtime",
            "read_select_hash_ms": "DCD payload read, all-atom finite check, selected atom coordinates and hash",
            "contact_compute_ms": "Warm public API including validation, conversion, tree/grid, H2D/D2H, search, allocations and canonical sort",
            "output_write_ms": "Node/edge serialization, optional lossless compression, writes and output hashing; metadata updates excluded",
            "elapsed_before_final_metadata_write_ms": "All internal stages including warmup, input verification and intermediate metadata writes; excludes interpreter/module startup and final metadata write",
        },
    }
    invariant = {"inputs_sha256": {k: v["observed"]["digest"] for k,v in validation.items()},
                 "topology_cache_sha256": topology.cache_fingerprint["sha256"],
                 "branch": branch, "full_frames": selected_frames, "dt_ns": dt, "time_origin_ns": origin,
                 "contact_definition": definition, "contact_mode": mode}
    if selection is not None:
        metadata["node_selection"] = selection.metadata
        invariant["node_selection"] = selection.metadata
    metadata["reproducibility_signature"] = signature(invariant)
    t = time.perf_counter()
    reader = DCDReader(trajectory_path)
    timings["dcd_structure_scan_ms"] = (time.perf_counter()-t)*1000
    with reader:
        if (reader.header.magic != "CORD" or reader.atom_count != spec["expected_atom_count"]
                or reader.n_frames != spec["expected_frame_count"]):
            raise ValueError("DCD coordinate type or actual atom/frame counts disagree with topology metadata")
        metadata["dcd_header"] = reader.header.to_dict()
        metadata["actual_atom_count"] = reader.atom_count
        metadata["actual_frame_count"] = reader.n_frames
        # Read the first requested frame once, reuse it for warmup and its saved calculation.
        first_xyz, first_read_ms, first_hash = _select_frame(reader, selected_frames[0], indices)
        if backend == "cuda":
            cache = Path(cuda_cache_dir) if cuda_cache_dir else output_dir.parent/"cache"/"cuda"
            os.environ["CUPY_CACHE_DIR"] = str(cache.resolve())
        t = time.perf_counter()
        warm = calculate(first_xyz)
        timings["backend_warmup_ms"] = (time.perf_counter()-t)*1000
        metadata["warmup"] = {"full_frame": selected_frames[0], "edges": len(warm), "included_in_output_twice": False}
        del warm
        versions = {"python": platform.python_version(), "numpy": np.__version__}
        if backend == "cuda":
            import cupy as cp
            versions.update(cupy=cp.__version__, cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                            cuda_driver_api=cp.cuda.runtime.driverGetVersion(),
                            gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode())
        else:
            import scipy
            versions["scipy"] = scipy.__version__
        metadata["versions"] = versions
        output_dir.mkdir(parents=True, exist_ok=False)
        try:
            _write_json(output_dir/"metadata.json", metadata)
            (output_dir/"frames").mkdir()
            t = time.perf_counter()
            extra_nodes = {} if selection is None else {"source_node_indices": selection.source_node_indices}
            save_npz(output_dir/"nodes.npz", atom_indices=topology.atom_indices,
                                resids=topology.residue_ids, resnames=topology.residue_names,
                                subunits=topology.subunit_ids, branch=np.asarray(branch), **extra_nodes)
            metadata["nodes_sha256"] = sha256_file(output_dir/"nodes.npz")
            timings["output_write_ms"] += (time.perf_counter()-t)*1000
            for position, frame in enumerate(selected_frames):
                if position == 0:
                    xyz, read_ms, coordinate_hash = first_xyz, first_read_ms, first_hash
                    del first_xyz
                else:
                    xyz, read_ms, coordinate_hash = _select_frame(reader, frame, indices)
                timings["read_select_hash_ms"] += read_ms
                t = time.perf_counter()
                contacts = calculate(xyz)
                compute_ms = (time.perf_counter()-t)*1000
                timings["contact_compute_ms"] += compute_ms
                output = output_dir/"frames"/f"frame_{frame:06d}.npz"
                t = time.perf_counter()
                save_npz(output, **contacts.as_arrays(), full_frame=np.int64(frame),
                                    time_ns=np.float64(origin+frame*dt), branch=np.asarray(branch))
                digest = sha256_file(output)
                write_ms = (time.perf_counter()-t)*1000
                timings["output_write_ms"] += write_ms
                metadata["frames"].append({
                    "full_frame": frame, "time_ns": origin+frame*dt, "edges": len(contacts),
                    "intra_edges": int(contacts.is_intra.sum()), "inter_edges": int((~contacts.is_intra).sum()),
                    "contact_array_shape": [len(contacts)], "output": str(output.relative_to(output_dir)), "sha256": digest,
                    f"ca_coordinates_sha256": coordinate_hash,
                    "read_select_hash_ms": read_ms, "contact_compute_ms": compute_ms, "write_hash_ms": write_ms,
                })
                del xyz, contacts
                _write_json(output_dir/"metadata.json", metadata)
            for path, before in stamps.items():
                if file_stamp(path) != before:
                    raise ValueError(f"Input changed during computation: {path}")
            metadata["state"] = "complete"
            metadata["input_stamps_unchanged"] = True
            timings["elapsed_before_final_metadata_write_ms"] = (time.perf_counter()-started)*1000
            _write_json(output_dir/"metadata.json", metadata)
        except BaseException as error:
            metadata["state"] = "incomplete"
            metadata["error"] = f"{type(error).__name__}: {error}"
            _write_json(output_dir/"metadata.json", metadata)
            raise
    return metadata


def run_ca_trajectory(**kwargs):
    return run_contact_trajectory(**kwargs)


def main(argv=None):
    p = argparse.ArgumentParser(description=f"Read selected DCD frames and calculate ca contacts in one process.")
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--topology-cache", type=Path, required=True)
    p.add_argument("--topology-metadata", type=Path, help="Defaults to metadata.json beside the topology cache")
    p.add_argument("--topology-gro", type=Path, help="Optional relocation of the GRO recorded in the topology metadata")
    p.add_argument("--frames", type=int, nargs="+", required=True, help="Increasing, zero-based full-trajectory indices")
    p.add_argument("--branch", type=validate_branch, required=True, help="Selection name recorded in the topology cache")
    p.add_argument("--backend", choices=["cpu", "cuda"], required=True)
    p.add_argument("--subunits", type=int, nargs="+", help="Original zero-based VP copy IDs; default all cached VPs")
    selections = p.add_mutually_exclusive_group()
    selections.add_argument("--residues", type=int, nargs="+", help="Original residue IDs, applied to each selected VP")
    selections.add_argument("--residue-range", type=int, nargs=2, metavar=("START", "END"), help="Inclusive interval within the cache")
    selections.add_argument("--vp-residues", action="append", metavar="VP:RESID,RESID",
                            help="Per-VP list; repeat for different VPs; requires --subunits; omitted VPs retain all cached residues")
    p.add_argument("--contact-mode", choices=["intra", "inter", "both"],
                   help="Default intra for one selected VP, both for multiple VPs; inter requires at least two")
    p.add_argument("--compression", choices=COMPRESSION_CHOICES, default=DEFAULT_COMPRESSION,
                   help="NPZ storage; default uncompressed, compressed is lossless")
    p.add_argument("--input-check", choices=["full", "stat"], default="full",
                   help="full recomputes source SHA256; stat explicitly reuses frozen hashes after path/size/mtime checks")
    p.add_argument("--stage", choices=["smoke", "exploration", "production"], default="smoke")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cuda-cache-dir", type=Path)
    args = p.parse_args(argv)
    command = shlex.join(sys.orig_argv) if argv is None else shlex.join([sys.executable, f"ca_trajectory.py", *argv])
    try:
        metadata = run_contact_trajectory(
            trajectory_path=args.trajectory, topology_cache=args.topology_cache,
            topology_metadata=args.topology_metadata, topology_gro=args.topology_gro,
            branch=args.branch, frames=args.frames, backend=args.backend, input_check=args.input_check,
            stage=args.stage, output_dir=args.output_dir, command=command, cuda_cache_dir=args.cuda_cache_dir,
            compression=args.compression, subunits=args.subunits,
            residues=args.residues, residue_range=args.residue_range, vp_residues=parse_vp_residues(args.vp_residues),
            contact_mode=args.contact_mode)
    except (ValueError, TypeError, KeyError, IndexError, ImportError, OSError, RuntimeError) as error:
        p.exit(2, f"ca trajectory failed: {error}\n")
    print(json.dumps({"state": metadata["state"], "branch": args.branch, "backend": args.backend,
                      "contact_mode": metadata["contact_mode"], "node_selection": metadata.get("node_selection"),
                      "full_frames": metadata["full_frames"], "edges_per_frame": [r["edges"] for r in metadata["frames"]],
                      "timings_ms": metadata["timings_ms"], "output": str(args.output_dir.resolve())}))
    return 0
