#!/usr/bin/env python3
"""Parse fixed-width GRO atom order and build branch-isolated topology caches.

Coordinates use standard 8.3 fields, optionally followed by 8.4 velocities.
Atom serials are validated but never used as indices: GRO serials can wrap.
Subunits are identified by residue-number resets and must have identical
ordered residue/atom-name signatures, with exactly one CA per residue.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .profiles import AAV8_TOPOLOGY
from .storage import DEFAULT_COMPRESSION, npz_writer


class GROFormatError(ValueError):
    """Raised when GRO topology structure or coordinates are inconsistent."""


NON_PROTEIN_RESNAMES = {
    "NA",
    "CL",
    "SOL",
    "HOH",
    "WAT",
    "TIP3",
    "TIP3P",
}


@dataclass(frozen=True)
class ParsedGRO:
    path: Path
    title: str
    declared_atom_count: int
    box_nm: tuple[float, ...]
    coordinates_angstrom: np.ndarray
    protein_atom_indices: np.ndarray
    protein_resids: np.ndarray
    protein_resnames: np.ndarray
    protein_atom_names: np.ndarray
    protein_subunits: np.ndarray
    ca_mask: np.ndarray
    residue_ids: np.ndarray
    residue_names: np.ndarray
    subunit_atom_counts: np.ndarray
    subunit_residue_counts: np.ndarray
    subunit_ca_counts: np.ndarray
    non_protein_counts: dict[str, int]

    @property
    def n_subunits(self) -> int:
        return int(self.subunit_atom_counts.size)


@dataclass(frozen=True)
class BranchTopology:
    name: str
    residue_min: int
    residue_max: int
    protein_atom_indices: np.ndarray
    protein_resids: np.ndarray
    protein_resnames: np.ndarray
    protein_atom_names: np.ndarray
    protein_subunits: np.ndarray
    ca_indices: np.ndarray
    ca_resids: np.ndarray
    ca_resnames: np.ndarray
    ca_subunits: np.ndarray
    residue_ids: np.ndarray
    residue_names: np.ndarray


def parse_gro(path: str | Path) -> ParsedGRO:
    source = Path(path).resolve()
    with source.open("r", encoding="utf-8") as handle:
        title = handle.readline().rstrip("\n")
        count_line = handle.readline()
        try:
            declared_atom_count = int(count_line.strip())
        except ValueError as error:
            raise GROFormatError(f"Invalid GRO atom-count line: {count_line!r}") from error
        if declared_atom_count <= 0 or declared_atom_count > np.iinfo(np.int32).max:
            raise GROFormatError(
                f"GRO must declare a positive atom count, got {declared_atom_count}"
            )

        if declared_atom_count > source.stat().st_size // 44:
            raise GROFormatError("GRO atom count cannot fit in file length")

        atom_indices: list[int] = []
        coordinates_angstrom = np.empty((declared_atom_count, 3), dtype=np.float64)
        resids: list[int] = []
        resnames: list[str] = []
        atom_names: list[str] = []
        subunits: list[int] = []
        ca_flags: list[bool] = []
        non_protein_counts: dict[str, int] = {}

        current_subunit = -1
        previous_protein_resid: int | None = None
        protein_closed = False
        reference_atom_signature: list[tuple[int, str, str]] | None = None
        reference_residue_signature: list[tuple[int, str]] | None = None
        current_atom_signature: list[tuple[int, str, str]] = []
        current_residue_signature: list[tuple[int, str]] = []
        current_ca_per_residue: list[int] = []
        current_atom_names: set[str] = set()
        subunit_atom_counts: list[int] = []
        subunit_residue_counts: list[int] = []
        subunit_ca_counts: list[int] = []

        def finish_subunit() -> None:
            nonlocal reference_atom_signature, reference_residue_signature
            if not current_atom_signature:
                return
            if any(count != 1 for count in current_ca_per_residue):
                bad = [
                    current_residue_signature[index]
                    for index, count in enumerate(current_ca_per_residue)
                    if count != 1
                ]
                raise GROFormatError(
                    f"Subunit {current_subunit} does not contain exactly one CA per residue: "
                    f"{bad[:5]}"
                )
            if reference_atom_signature is None:
                reference_atom_signature = list(current_atom_signature)
                reference_residue_signature = list(current_residue_signature)
            else:
                if current_atom_signature != reference_atom_signature:
                    mismatch = next(
                        (
                            index
                            for index, (observed, expected) in enumerate(
                                zip(current_atom_signature, reference_atom_signature)
                            )
                            if observed != expected
                        ),
                        min(len(current_atom_signature), len(reference_atom_signature)),
                    )
                    raise GROFormatError(
                        f"Subunit {current_subunit} atom signature differs from subunit 0 "
                        f"at position {mismatch}"
                    )
                if current_residue_signature != reference_residue_signature:
                    raise GROFormatError(
                        f"Subunit {current_subunit} residue signature differs from subunit 0"
                    )
            subunit_atom_counts.append(len(current_atom_signature))
            subunit_residue_counts.append(len(current_residue_signature))
            subunit_ca_counts.append(sum(current_ca_per_residue))

        for atom_index in range(declared_atom_count):
            line = handle.readline()
            if not line:
                raise GROFormatError(
                    f"GRO ended after {atom_index} atoms; declared {declared_atom_count}"
                )
            body = line.rstrip()
            if len(body) not in (44, 68):
                raise GROFormatError(f"Unsupported GRO atom line width at line {atom_index + 3}; require 8.3 coordinates")
            try:
                resid = int(line[0:5])
                resname = line[5:10].strip().upper()
                atom_name = line[10:15].strip().upper()
                serial = int(line[15:20])
                if resid < 0 or serial < 0 or not resname or not atom_name:
                    raise ValueError("Missing name or negative atom/residue label")
                coordinates_angstrom[atom_index] = (float(line[20:28]), float(line[28:36]), float(line[36:44]))
                if len(body) == 68 and not all(np.isfinite(float(line[i:i+8])) for i in (44, 52, 60)):
                    raise ValueError("Nonfinite GRO velocity")
            except ValueError as error:
                raise GROFormatError(f"Could not parse GRO atom line {atom_index + 3}") from error

            is_protein = resname not in NON_PROTEIN_RESNAMES
            if not is_protein:
                if not protein_closed and current_atom_signature:
                    finish_subunit()
                    current_atom_signature.clear()
                    current_residue_signature.clear()
                    current_ca_per_residue.clear()
                    protein_closed = True
                non_protein_counts[resname] = non_protein_counts.get(resname, 0) + 1
                continue
            if protein_closed:
                raise GROFormatError(
                    f"Protein atom found after non-protein atoms at atom index {atom_index}"
                )

            if current_subunit < 0:
                current_subunit = 0
            elif previous_protein_resid is not None and resid < previous_protein_resid:
                finish_subunit()
                current_atom_signature.clear()
                current_residue_signature.clear()
                current_ca_per_residue.clear()
                current_subunit += 1
                if current_subunit > np.iinfo(np.uint8).max:
                    raise GROFormatError("Cache uint8 copy IDs support at most 256 subunits")

            residue_key = (resid, resname)
            if not current_residue_signature or residue_key != current_residue_signature[-1]:
                if current_residue_signature and resid <= current_residue_signature[-1][0]:
                    raise GROFormatError(
                        f"Non-increasing residue order inside subunit {current_subunit}: "
                        f"{current_residue_signature[-1]} -> {residue_key}"
                    )
                current_residue_signature.append(residue_key)
                current_ca_per_residue.append(0)
                current_atom_names.clear()
            if atom_name in current_atom_names:
                raise GROFormatError(f"Duplicate atom name {atom_name} in subunit {current_subunit} residue {resid}")
            current_atom_names.add(atom_name)
            if atom_name == "CA":
                current_ca_per_residue[-1] += 1

            current_atom_signature.append((resid, resname, atom_name))
            atom_indices.append(atom_index)
            resids.append(resid)
            resnames.append(resname)
            atom_names.append(atom_name)
            subunits.append(current_subunit)
            ca_flags.append(atom_name == "CA")
            previous_protein_resid = resid

        if current_atom_signature:
            finish_subunit()

        box_line = handle.readline()
        if not box_line:
            raise GROFormatError("GRO is missing the final box line")
        try:
            box_nm = tuple(float(value) for value in box_line.split())
        except ValueError as error:
            raise GROFormatError(f"Invalid GRO box line: {box_line!r}") from error
        if len(box_nm) not in {3, 9} or not np.isfinite(box_nm).all():
            raise GROFormatError(
                f"GRO box must contain 3 or 9 finite values, got {box_nm}"
            )
        if handle.read().strip():
            raise GROFormatError("Unexpected non-whitespace data after GRO box line")

    if not np.isfinite(coordinates_angstrom).all():
        raise GROFormatError("GRO contains non-finite coordinates")
    coordinates_angstrom *= 10.0
    if not np.isfinite(coordinates_angstrom).all():
        raise GROFormatError("GRO coordinate conversion overflow")

    if reference_residue_signature is None:
        raise GROFormatError("No protein residues were found in the GRO")

    return ParsedGRO(
        path=source,
        title=title,
        declared_atom_count=declared_atom_count,
        box_nm=box_nm,
        coordinates_angstrom=np.asarray(coordinates_angstrom, dtype=np.float64),
        protein_atom_indices=np.asarray(atom_indices, dtype=np.int32),
        protein_resids=np.asarray(resids, dtype=np.int32),
        protein_resnames=np.asarray(resnames, dtype="U5"),
        protein_atom_names=np.asarray(atom_names, dtype="U5"),
        protein_subunits=np.asarray(subunits, dtype=np.uint8),
        ca_mask=np.asarray(ca_flags, dtype=bool),
        residue_ids=np.asarray(
            [resid for resid, _ in reference_residue_signature], dtype=np.int32
        ),
        residue_names=np.asarray(
            [resname for _, resname in reference_residue_signature], dtype="U5"
        ),
        subunit_atom_counts=np.asarray(subunit_atom_counts, dtype=np.int32),
        subunit_residue_counts=np.asarray(subunit_residue_counts, dtype=np.int32),
        subunit_ca_counts=np.asarray(subunit_ca_counts, dtype=np.int32),
        non_protein_counts=non_protein_counts,
    )


def summarize_gro(parsed: ParsedGRO) -> dict[str, object]:
    """Describe the source after parse_gro has checked complete copy signatures."""
    return {
        "declared_atom_count": parsed.declared_atom_count,
        "n_subunits": parsed.n_subunits,
        "protein_atoms_per_subunit": sorted(
            set(int(value) for value in parsed.subunit_atom_counts)
        ),
        "residues_per_subunit": sorted(
            set(int(value) for value in parsed.subunit_residue_counts)
        ),
        "ca_per_subunit": sorted(set(int(value) for value in parsed.subunit_ca_counts)),
        "residue_min": int(parsed.residue_ids.min()),
        "residue_max": int(parsed.residue_ids.max()),
        "total_ca": int(parsed.ca_mask.sum()),
        "non_protein_counts": dict(sorted(parsed.non_protein_counts.items())),
    }

def validate_primary_gro(parsed: ParsedGRO) -> dict[str, object]:
    expected = AAV8_TOPOLOGY
    observed = summarize_gro(parsed)
    checks = [
        observed["declared_atom_count"] == expected["declared_atom_count"],
        observed["n_subunits"] == expected["n_subunits"],
        observed["protein_atoms_per_subunit"]
        == [expected["protein_atoms_per_subunit"]],
        observed["residues_per_subunit"] == [expected["residues_per_subunit"]],
        observed["ca_per_subunit"] == [expected["ca_per_subunit"]],
        observed["residue_min"] == expected["residue_min"],
        observed["residue_max"] == expected["residue_max"],
        observed["total_ca"] == expected["total_ca"],
        parsed.non_protein_counts == expected["non_protein_counts"],
    ]
    if not all(checks):
        raise GROFormatError(
            "Primary GRO validation failed: "
            f"expected={expected}, observed={observed}"
        )
    return observed


def build_branch_topology(
    parsed: ParsedGRO,
    name: str,
    residue_min: int,
    residue_max: int,
) -> BranchTopology:
    if (type(residue_min) is not int or type(residue_max) is not int
            or residue_min < 0 or residue_max < residue_min):
        raise GROFormatError("Residue bounds must be increasing nonnegative integers")
    selection = (parsed.protein_resids >= residue_min) & (
        parsed.protein_resids <= residue_max
    )
    ca_selection = selection & parsed.ca_mask
    residue_selection = (parsed.residue_ids >= residue_min) & (
        parsed.residue_ids <= residue_max
    )

    branch = BranchTopology(
        name=name,
        residue_min=residue_min,
        residue_max=residue_max,
        protein_atom_indices=parsed.protein_atom_indices[selection],
        protein_resids=parsed.protein_resids[selection],
        protein_resnames=parsed.protein_resnames[selection],
        protein_atom_names=parsed.protein_atom_names[selection],
        protein_subunits=parsed.protein_subunits[selection],
        ca_indices=parsed.protein_atom_indices[ca_selection],
        ca_resids=parsed.protein_resids[ca_selection],
        ca_resnames=parsed.protein_resnames[ca_selection],
        ca_subunits=parsed.protein_subunits[ca_selection],
        residue_ids=parsed.residue_ids[residue_selection],
        residue_names=parsed.residue_names[residue_selection],
    )
    counts = np.bincount(branch.ca_subunits.astype(np.int64), minlength=parsed.n_subunits)
    expected_residues = residue_max - residue_min + 1
    if counts.size != parsed.n_subunits or not np.all(counts == expected_residues):
        raise GROFormatError(
            f"Branch {name} expected {expected_residues} CA/subunit; "
            f"found {sorted(set(int(value) for value in counts))}"
        )
    if branch.residue_ids.size != expected_residues:
        raise GROFormatError(
            f"Branch {name} expected {expected_residues} residue IDs, "
            f"found {branch.residue_ids.size}"
        )
    return branch


def branch_summary(branch: BranchTopology, n_subunits: int) -> dict[str, object]:
    return {
        "branch": branch.name,
        "residue_range": [branch.residue_min, branch.residue_max],
        "n_subunits": int(n_subunits),
        "residues_per_subunit": int(branch.residue_ids.size),
        "protein_atoms": int(branch.protein_atom_indices.size),
        "ca_atoms": int(branch.ca_indices.size),
        "ca_per_subunit": int(branch.ca_indices.size // n_subunits),
        "max_atom_index": int(branch.protein_atom_indices.max()),
    }


def load_branch_cache(cache_path: str | Path) -> tuple[BranchTopology, dict[str, object]]:
    """Load a cache written by :func:`write_branch_cache`.

    Returns ``(branch, metadata)`` where metadata is the embedded
    reproducibility record stored with the cache.
    """
    source = Path(cache_path)
    if not source.is_file():
        raise GROFormatError(f"Topology cache not found: {source}")
    with np.load(source, allow_pickle=False) as archive:
        metadata_json = archive["metadata_json"]
        if metadata_json.ndim == 0:
            raw_metadata = metadata_json.item()
        elif metadata_json.size == 1:
            raw_metadata = metadata_json[0]
        else:
            raise GROFormatError(
                f"Topology cache {source.name} has malformed metadata record"
            )
        try:
            metadata = json.loads(str(raw_metadata))
        except (ValueError, TypeError) as error:
            raise GROFormatError(
                f"Topology cache {source.name} contains invalid JSON metadata"
            ) from error
        branch = BranchTopology(
            name=str(np.asarray(archive["branch"]).item()),
            residue_min=int(np.asarray(archive["residue_min"]).item()),
            residue_max=int(np.asarray(archive["residue_max"]).item()),
            protein_atom_indices=np.asarray(archive["protein_atom_indices"]),
            protein_resids=np.asarray(archive["protein_resids"]),
            protein_resnames=np.asarray(archive["protein_resnames"]),
            protein_atom_names=np.asarray(archive["protein_atom_names"]),
            protein_subunits=np.asarray(archive["protein_subunits"]),
            ca_indices=np.asarray(archive["ca_indices"]),
            ca_resids=np.asarray(archive["ca_resids"]),
            ca_resnames=np.asarray(archive["ca_resnames"]),
            ca_subunits=np.asarray(archive["ca_subunits"]),
            residue_ids=np.asarray(archive["residue_ids"]),
            residue_names=np.asarray(archive["residue_names"]),
        )
    return branch, metadata


def write_branch_cache(branch: BranchTopology, cache_path: str | Path,
                       metadata: dict[str, object], compression=DEFAULT_COMPRESSION) -> None:
    """Save a new cache, never overwrite an existing file."""
    from dataclasses import fields
    save = npz_writer(compression)
    arrays = {f.name: getattr(branch, f.name) for f in fields(branch) if f.name not in {"name", "residue_min", "residue_max"}}
    arrays.update(branch=np.asarray(branch.name), residue_min=np.int32(branch.residue_min),
                  residue_max=np.int32(branch.residue_max),
                  metadata_json=np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False)))
    destination = Path(cache_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as handle:
        save(handle, **arrays)
