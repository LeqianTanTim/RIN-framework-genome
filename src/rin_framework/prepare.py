"""Prepare reproducible residue selections from source GRO/DCD."""
from __future__ import annotations

import argparse
from dataclasses import fields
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
from .contacts import CA_CUTOFF_ANGSTROM, SEQUENCE_EXCLUSION
from .dcd import DCDReader
from .gro import parse_gro, summarize_gro, validate_primary_gro, build_branch_topology, branch_summary, write_branch_cache, load_branch_cache
from .profiles import AAV8_SOURCE_FRAMES, AAV8_TOPOLOGY, PROFILE_CHOICES, resolve_selection, validate_branch
from .provenance import file_stamp, sha256_file, signature
from .storage import COMPRESSION_CHOICES, DEFAULT_COMPRESSION, npz_writer
from .topology import load_ca_topology


def _write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n")
    temporary.replace(path)


def _fingerprint(path):
    before = file_stamp(path)
    digest = sha256_file(path)
    if before != file_stamp(path):
        raise ValueError(f"Source changed while fingerprinting: {path}")
    return {"path": str(path), "size_bytes": before[2], "mtime_ns": before[3],
            "algorithm": "sha256", "digest": digest}


def prepare_topology(*, topology_gro, trajectory_path, dt_ns, output_dir, branch=None,
                     residue_range=None, profile="aav8_960ns", time_origin_ns=0.,
                     compression=DEFAULT_COMPRESSION, command=None):
    """Validate sources and write a new topology cache plus a provenance sidecar.

    The default AAV8 profile fixes source dimensions and defaults to full_vp3.
    The explicit gro_homomer profile requires inclusive residue_range bounds and
    reads source dimensions from matching GRO/DCD with identical protein copies.
    DCD timing is supplied explicitly. All frame record boundaries are scanned;
    only the first and last coordinate frames are read for finite/bounds checks.
    No contacts or coordinate sample cache are produced. Source hashing is full.
    """
    started = time.perf_counter()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    npz_writer(compression)  # Reject invalid storage before any output is made.
    branch, bounds = resolve_selection(profile, branch, residue_range)
    if (isinstance(dt_ns, (bool, np.bool_)) or isinstance(time_origin_ns, (bool, np.bool_))
            or not np.isfinite([dt_ns, time_origin_ns]).all() or dt_ns <= 0):
        raise ValueError("Explicit dt_ns must be finite and positive, time_origin_ns finite")
    dt_ns, time_origin_ns = float(dt_ns), float(time_origin_ns)
    gro, dcd = Path(topology_gro).resolve(), Path(trajectory_path).resolve()
    if gro.suffix.lower() != ".gro":
        raise ValueError("Topology source must be GRO")
    stamps = {p: file_stamp(p) for p in (gro, dcd)}
    t = time.perf_counter()
    inputs = {"topology": _fingerprint(gro), "trajectory": _fingerprint(dcd)}
    hash_ms = (time.perf_counter()-t)*1000
    t = time.perf_counter()
    parsed = parse_gro(gro)
    observed = validate_primary_gro(parsed) if profile == "aav8_960ns" else summarize_gro(parsed)
    selected = build_branch_topology(parsed, branch, *bounds)
    summary = branch_summary(selected, parsed.n_subunits)
    parse_ms = (time.perf_counter()-t)*1000
    t = time.perf_counter()
    with DCDReader(dcd) as reader:
        if (reader.header.magic != "CORD" or reader.atom_count != parsed.declared_atom_count
                or (profile == "aav8_960ns" and reader.n_frames != AAV8_SOURCE_FRAMES)):
            raise ValueError("GRO/DCD atom counts, coordinate type or expected full-source frame count disagree")
        for indices in (selected.protein_atom_indices, selected.ca_indices):
            if np.any(indices < 0) or np.any(indices >= reader.atom_count) or np.any(indices[1:] <= indices[:-1]):
                raise ValueError("Topology indices must be unique, increasing and inside DCD bounds")
        checked_frames = sorted({0, reader.n_frames-1})
        endpoints = []
        for frame in checked_frames:
            xyz = reader.read_frame(frame)  # Shared reader checks all coordinates for finiteness.
            if not np.isfinite(xyz[selected.ca_indices]).all():
                raise ValueError("Selected CA coordinates are nonfinite")
            endpoints.append({"full_frame": frame, "time_ns": time_origin_ns+frame*dt_ns,
                              "coordinate_shape": list(xyz.shape), "all_coordinates_finite": True,
                              "ca_coordinate_shape": [len(selected.ca_indices), 3],
                              "ca_coordinates_sha256": hashlib.sha256(np.ascontiguousarray(xyz[selected.ca_indices]).tobytes()).hexdigest()})
        header = reader.header.to_dict()
        spec = {"expected_atom_count": reader.atom_count, "expected_frame_count": reader.n_frames,
                "dt_ns": dt_ns, "time_origin_ns": time_origin_ns}
    validate_ms = (time.perf_counter()-t)*1000
    for path, stamp in stamps.items():
        if file_stamp(path) != stamp:
            raise ValueError(f"Source changed during topology preparation: {path}")
    definition = {"representation": "physical_copy_aware", "node_identity": ["subunit_id", "residue_id"],
                  "distance": "Euclidean float64, unwrapped fitted coordinates, no minimum-image transform",
                  "cutoff_angstrom_inclusive": CA_CUTOFF_ANGSTROM,
                  "exclude_same_subunit_sequence_gap_le": SEQUENCE_EXCLUSION}
    array_hashes = {f.name: {"dtype": a.dtype.str, "shape": list(a.shape),
                           "sha256": hashlib.sha256(a.tobytes()).hexdigest()}
                    for f in fields(selected) if isinstance(a := getattr(selected, f.name), np.ndarray)}
    invariant = {"input_sha256": {k: v["digest"] for k, v in inputs.items()}, "branch": branch,
                 "trajectory": spec, "topology_summary": summary, "arrays": array_hashes, "contact_definition": definition}
    # No timestamps, output paths or timings in embedded metadata: repeated caches are byte-identical.
    stable = {"schema_version": 1, "analysis_scope": "gro_topology_preparation", "branch": branch, "passed": True,
              "inputs": inputs, "trajectory": spec, "topology_summary": summary, "contact_definition": definition,
              "source_time_ns": [time_origin_ns, time_origin_ns+(spec["expected_frame_count"]-1)*dt_ns],
              "topology_array_sha256": array_hashes, "reproducibility_signature": signature(invariant)}
    metadata = {**stable, "state": "running", "passed": False, "stage": "preparation", "package_version": __version__,
                "profile": {"name": profile,
                            "topology_expectations": AAV8_TOPOLOGY if profile == "aav8_960ns" else None,
                            "source_frames": spec["expected_frame_count"], "branch_range": list(bounds),
                            "selection": "inclusive residue IDs in every identical protein subunit"},
                "storage": {"format": "npz", "compression": compression, "lossless": True},
                "topology_observed": observed, "dcd_header": header, "full_frames": [],
                "read_frames_for_finiteness": checked_frames, "coordinate_checks": endpoints,
                "coordinate_shape_per_frame": [summary["ca_atoms"], 3],
                "seed": None, "random_seed": None, "command": command,
                "created_utc": datetime.now(timezone.utc).isoformat(), "python_executable": sys.executable,
                "versions": {"python": platform.python_version(), "numpy": np.__version__},
                "code_sha256": {str(p.relative_to(Path(__file__).resolve().parents[1])): sha256_file(p)
                                for p in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))},
                "input_stamps_unchanged": True, "input_check": {"mode": "full", "content_sha256_recomputed": True},
                "timings_ms": {"full_source_sha256_ms": hash_ms, "gro_parse_and_selection_ms": parse_ms,
                               "dcd_scan_and_endpoint_validation_ms": validate_ms}}
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        _write_json(output_dir/"metadata.json", metadata)
        t = time.perf_counter()
        write_branch_cache(selected, output_dir/"topology.npz", stable, compression)
        metadata["artifact_sha256"] = {"topology.npz": sha256_file(output_dir/"topology.npz")}
        restored, embedded = load_branch_cache(output_dir/"topology.npz")
        if embedded != stable:
            raise ValueError("Cache readback changed embedded metadata")
        for field in fields(selected):
            original, saved = getattr(selected, field.name), getattr(restored, field.name)
            if not np.array_equal(original, saved) or (isinstance(original, np.ndarray) and original.dtype != saved.dtype):
                raise ValueError(f"Cache readback changed {field.name}")
        for path, stamp in stamps.items():
            if file_stamp(path) != stamp:
                raise ValueError(f"Source changed while writing topology cache: {path}")
        metadata["timings_ms"]["cache_write_hash_readback_ms"] = (time.perf_counter()-t)*1000
        metadata["timings_ms"]["elapsed_before_final_metadata_write_ms"] = (time.perf_counter()-started)*1000
        metadata.update(state="complete", passed=True, cache_readback_verified=True)
        _write_json(output_dir/"metadata.json", metadata)
        # Confirm the public downstream contract after all arrays and source stamps passed.
        load_ca_topology(output_dir/"topology.npz", output_dir/"metadata.json", branch)
    except BaseException as error:
        metadata.update(state="incomplete", passed=False, error=f"{type(error).__name__}: {error}")
        _write_json(output_dir/"metadata.json", metadata)
        raise
    return metadata


def main(argv=None):
    p = argparse.ArgumentParser(description="Prepare a validated residue-range topology directly from GRO/DCD.")
    p.add_argument("--topology-gro", type=Path, required=True)
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--profile", choices=PROFILE_CHOICES, default="aav8_960ns",
                   help="Strict current AAV8 source (default), or explicit generic GRO homomer")
    p.add_argument("--branch", type=validate_branch,
                   help="Selection name; defaults to full_vp3 for the current full range, otherwise resid_START_END")
    p.add_argument("--residue-range", type=int, nargs=2, metavar=("START", "END"),
                   help="Inclusive residue IDs in every subunit; required for gro_homomer")
    p.add_argument("--dt-ns", type=float, required=True, help="Explicit spacing of source frames in ns; never inferred from DCD")
    p.add_argument("--time-origin-ns", type=float, default=0.)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--compression", choices=COMPRESSION_CHOICES, default=DEFAULT_COMPRESSION)
    args = p.parse_args(argv)
    command = shlex.join(sys.orig_argv) if argv is None else shlex.join([sys.executable, "prepare_topology.py", *argv])
    try:
        result = prepare_topology(topology_gro=args.topology_gro, trajectory_path=args.trajectory, branch=args.branch,
                                  dt_ns=args.dt_ns, time_origin_ns=args.time_origin_ns, output_dir=args.output_dir,
                                  compression=args.compression, command=command,
                                  profile=args.profile, residue_range=args.residue_range)
    except (ValueError, TypeError, KeyError, OSError) as error:
        p.exit(2, f"Topology preparation failed: {error}\n")
    print(json.dumps({k: result[k] for k in ("state", "branch", "topology_summary", "read_frames_for_finiteness", "timings_ms")}))
    return 0
