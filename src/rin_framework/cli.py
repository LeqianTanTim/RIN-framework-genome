"""CLI for one source-trajectory frame from a validated CA coordinate cache."""
from __future__ import annotations

import argparse
import hashlib
import json
import operator
import os
import platform
import shlex
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__
from .profiles import validate_branch
from .contacts import CA_CUTOFF_ANGSTROM, SEQUENCE_EXCLUSION, _validate_nodes, compute_ca_contacts
from .provenance import sha256_file as _sha256
from .storage import COMPRESSION_CHOICES, DEFAULT_COMPRESSION, npz_writer


def load_frame(coordinates_path, metadata_path, branch, frame):
    """Validate the cache fingerprint, branch, frame mapping and node manifest."""
    validate_branch(branch)
    if isinstance(frame, (bool, np.bool_)):
        raise TypeError("frame must be an integer source-trajectory index")
    frame = operator.index(frame)
    source = json.loads(Path(metadata_path).read_text())
    if source.get("branch") != branch or source.get("passed") is not True:
        raise ValueError("Input metadata must be validated and match --branch")
    summary, trajectory = source["topology_summary"], source["trajectory"]
    if summary["branch"] != branch:
        raise ValueError("Topology branch disagrees with metadata branch")
    definition = source["contact_definition"]
    if (definition["representation"] != "physical_copy_aware"
            or definition["cutoff_angstrom_inclusive"] != CA_CUTOFF_ANGSTROM
            or definition["exclude_same_subunit_sequence_gap_le"] != SEQUENCE_EXCLUSION
            or definition["node_identity"] != ["subunit_id", "residue_id"]):
        raise ValueError("Input contact definition disagrees with this CA implementation")
    dt, origin = trajectory["dt_ns"], trajectory["time_origin_ns"]
    if not np.isfinite([dt, origin]).all() or dt <= 0:
        raise ValueError("Explicit dt_ns must be positive and timing metadata finite")
    n_frames, n_atoms = trajectory["expected_frame_count"], trajectory["expected_atom_count"]
    if (type(n_frames) is not int or n_frames <= 0
            or type(n_atoms) is not int or n_atoms <= 0):
        raise ValueError("Source atom/frame counts must be positive integers")
    if not 0 <= frame < n_frames:
        raise ValueError(f"Frame {frame} is outside source trajectory bounds")
    path = Path(coordinates_path)
    fingerprint = _sha256(path)
    if source.get("artifact_sha256", {}).get(path.name) != fingerprint:
        raise ValueError("Coordinate archive SHA256 does not match input metadata")
    with np.load(path, allow_pickle=False) as archive:
        frames = archive["full_frames"]
        resids, copies, atom_indices = (archive[k] for k in ("resids", "subunits", "atom_indices"))
        if (frames.ndim != 1 or frames.dtype.kind not in "iu" or len(frames) == 0
                or np.any(frames >= n_frames) or np.any(frames < 0)
                or np.any(frames[1:] <= frames[:-1])
                or frames.tolist() != source["full_frames"]):
            raise ValueError("Cache frame indices must be distinct, ordered, in bounds and match metadata")
        positions = np.flatnonzero(frames == frame)
        if len(positions) != 1:
            raise ValueError(f"Source frame {frame} is not present in this coordinate cache")
        xyz = archive["xyz"]
        expected_shape = (len(frames), summary["ca_atoms"], 3)
        if xyz.shape != expected_shape or list(xyz.shape) != source["coordinate_shape"]:
            raise ValueError("Cache coordinate shape disagrees with topology or metadata")
        if str(xyz.dtype) != source["coordinate_dtype"]:
            raise ValueError("Cache coordinate dtype disagrees with metadata")
        xyz, resids, copies = _validate_nodes(xyz[int(positions[0])], resids, copies)
    if (atom_indices.shape != (len(xyz),) or atom_indices.dtype.kind not in "iu"
            or np.any(atom_indices < 0) or np.any(atom_indices >= n_atoms)
            or len(np.unique(atom_indices)) != len(atom_indices)):
        raise ValueError("Invalid source atom indices in coordinate cache")
    unique_copies, counts = np.unique(copies, return_counts=True)
    lo, hi = summary["residue_range"]
    if (len(unique_copies) != summary["n_subunits"]
            or summary["ca_per_subunit"] != summary["residues_per_subunit"]
            or np.any(counts != summary["ca_per_subunit"])):
        raise ValueError("CA counts per subunit disagree with topology")
    expected_residues = np.arange(lo, hi+1)
    for copy in unique_copies:
        if not np.array_equal(np.sort(resids[copies == copy]), expected_residues):
            raise ValueError("Residue IDs disagree with the selected topology branch")
    # Source provenance is carried forward, not silently replaced by cache paths.
    for key in ("topology", "trajectory"):
        if not all(k in source["inputs"][key] for k in ("path", "algorithm", "digest", "size_bytes")):
            raise ValueError("Source topology/trajectory fingerprints are required")
    return xyz, resids, copies, atom_indices, source, fingerprint


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compute copy-aware CA contacts for one cached source frame.")
    parser.add_argument("--coordinates", type=Path, required=True, help="CA samples.npz")
    parser.add_argument("--metadata", type=Path, help="Input metadata; defaults to metadata.json beside coordinates")
    parser.add_argument("--frame", type=int, required=True, help="Zero-based full-trajectory frame, not cache position")
    parser.add_argument("--branch", type=validate_branch, required=True, help="Selection name recorded in the coordinate metadata")
    parser.add_argument("--backend", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--compression", choices=COMPRESSION_CHOICES, default=DEFAULT_COMPRESSION,
                        help="NPZ storage; default uncompressed, compressed is lossless")
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory; never overwritten")
    parser.add_argument("--cuda-cache-dir", type=Path, help="Optional local NVRTC cache location")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    try:
        if args.output_dir.exists():
            raise FileExistsError(f"Output directory already exists: {args.output_dir}")
        input_metadata = args.metadata or args.coordinates.with_name("metadata.json")
        xyz, resids, copies, atom_indices, source, fingerprint = load_frame(
            args.coordinates, input_metadata, args.branch, args.frame)
        if args.backend == "cuda":
            cache = args.cuda_cache_dir or args.output_dir.parent/"cache"/"cuda"
            os.environ["CUPY_CACHE_DIR"] = str(cache.resolve())
        call_start = time.perf_counter()
        result = compute_ca_contacts(xyz, resids, copies, backend=args.backend)
        call_ms = (time.perf_counter()-call_start)*1000
        versions = {"python": platform.python_version(), "numpy": np.__version__}
        if args.backend == "cpu":
            import scipy
            versions["scipy"] = scipy.__version__
        else:
            import cupy as cp
            versions.update(cupy=cp.__version__, cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                            cuda_driver_api=cp.cuda.runtime.driverGetVersion(),
                            gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode())
        dt, origin = source["trajectory"]["dt_ns"], source["trajectory"]["time_origin_ns"]
        source_dir = Path(__file__).resolve().parent
        code = {p.name: _sha256(p) for p in sorted(source_dir.glob("*.py"))}
        code["../ca_contacts.py"] = _sha256(source_dir.parent/"ca_contacts.py")
        invariant = {"coordinate_sha256": fingerprint, "branch": args.branch,
                     "frame": args.frame, "contact_definition": source["contact_definition"],
                     "dt_ns": dt, "time_origin_ns": origin}
        metadata = {
            "schema_version": 1, "package_version": __version__, "branch": args.branch,
            "analysis_scope": "single_frame_ca_contacts", "stage": source["stage"],
            "backend": args.backend, "contact_definition": source["contact_definition"],
            "storage": {"format": "npz", "compression": args.compression, "lossless": True},
            "precision": "float64; CUDA fmad=false; no fast math",
            "input_coordinates": {"path": str(args.coordinates.resolve()), "sha256": fingerprint,
                                  "size_bytes": args.coordinates.stat().st_size},
            "input_metadata": {"path": str(input_metadata.resolve()), "sha256": _sha256(input_metadata)},
            "inputs": source["inputs"], "trajectory": source["trajectory"],
            "topology_summary": source["topology_summary"],
            "source_time_ns": source["source_time_ns"], "full_frames": [args.frame],
            "time_ns": [origin+args.frame*dt], "coordinate_shape": list(xyz.shape),
            "contact_array_shape": [len(result)],
            "edges": len(result), "intra_edges": int(result.is_intra.sum()),
            "inter_edges": int((~result.is_intra).sum()), "versions": versions,
            "source_random_seed": source.get("seed"), "random_seed": None,
            "code_sha256": code, "python_executable": sys.executable,
            "command": shlex.join([sys.executable, *sys.argv]) if argv is None else shlex.join([sys.executable, "ca_contacts.py", *argv]),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "reproducibility_signature": hashlib.sha256(json.dumps(invariant, sort_keys=True).encode()).hexdigest(),
            "compute_first_call_ms": call_ms,
            "compute_time_scope": "Includes first backend import/initialization/compilation; not a warm benchmark",
        }
        args.output_dir.mkdir(parents=True, exist_ok=False)
        contact_path = args.output_dir/"contacts.npz"
        npz_writer(args.compression)(contact_path, **result.as_arrays(), resids=resids, subunits=copies,
                            atom_indices=atom_indices, full_frames=np.array([args.frame], dtype=np.int32))
        metadata["contacts_sha256"] = _sha256(contact_path)
        metadata["elapsed_before_metadata_write_ms"] = (time.perf_counter()-started)*1000
        (args.output_dir/"metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False)+"\n")
    except (ValueError, TypeError, KeyError, ImportError, OSError, RuntimeError) as error:
        parser.exit(2, f"CA contacts failed: {error}\n")
    print(json.dumps({"branch": args.branch, "backend": args.backend, "full_frame": args.frame,
                      "edges": len(result), "intra_edges": metadata["intra_edges"],
                      "inter_edges": metadata["inter_edges"], "output": str(args.output_dir.resolve())}))
    return 0
