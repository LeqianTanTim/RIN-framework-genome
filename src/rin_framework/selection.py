"""Fixed VP/residue subsets of an already validated homomer topology.

Physical IDs are never renumbered. Only compact node rows change; their source
rows are saved alongside the selected nodes. No outside VP is added implicitly.
"""
from dataclasses import dataclass, replace
import operator

import numpy as np



def _ids(values, label):
    result = []
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{label} must be integers, not booleans")
        try:
            value = operator.index(value)
        except TypeError as error:
            raise ValueError(f"{label} must be integers") from error
        if value < 0 or value > np.iinfo(np.int32).max:
            raise ValueError(f"{label} must fit nonnegative int32")
        result.append(value)
    if not result or len(set(result)) != len(result):
        raise ValueError(f"{label} must be nonempty and unique")
    return sorted(result)


def parse_vp_residues(items):
    """Parse repeated CLI VP:RESID,RESID entries without evaluating expressions."""
    if items is None:
        return None
    result = {}
    for item in items:
        try:
            vp, residues = item.split(":")
            vp = int(vp)
            values = [int(value) for value in residues.split(",")]
        except ValueError as error:
            raise ValueError("Use --vp-residues VP:RESID,RESID (integer IDs)") from error
        if vp in result:
            raise ValueError(f"Duplicate --vp-residues entry for VP {vp}")
        result[vp] = values
    return result


@dataclass(frozen=True)
class NodeSelection:
    source_node_indices: np.ndarray
    metadata: dict


def select_node_rows(residue_ids, subunit_ids, *, subunits=None, residues=None,
                     residue_range=None, vp_residues=None):
    """Select rows from validated node identities, preserving their source order."""
    if sum(value is not None for value in (residues, residue_range, vp_residues)) > 1:
        raise ValueError("Choose only one of residues, residue_range or vp_residues")
    available = np.unique(subunit_ids).tolist()
    copies = available if subunits is None else _ids(subunits, "VP IDs")
    if not set(copies) <= set(available):
        raise ValueError(f"VP IDs are outside this cache; available IDs: {available}")
    common = None
    if residues is not None:
        common = _ids(residues, "Residue IDs")
    if residue_range is not None:
        bounds = list(residue_range)
        if len(bounds) != 2:
            raise ValueError("Residue range needs START END")
        # A one-residue interval is allowed; validate bounds independently.
        lo, hi = (_ids([value], "Residue range")[0] for value in bounds)
        if hi < lo or lo < int(residue_ids.min()) or hi > int(residue_ids.max()):
            raise ValueError("Residue range reversed or outside this cache")
        common = list(range(lo, hi+1))
    per_copy = {}
    if vp_residues is not None:
        if subunits is None or not isinstance(vp_residues, dict) or not vp_residues:
            raise ValueError("Per-VP residues require explicit subunits and a nonempty mapping")
        keys = _ids(vp_residues.keys(), "Per-VP IDs")
        if not set(keys) <= set(copies):
            raise ValueError("Per-VP residue list refers to an unselected VP")
        per_copy = {vp: _ids(vp_residues[vp], "Residue IDs") for vp in keys}
    mask = np.zeros(len(residue_ids), dtype=bool)
    selections = {}
    for vp in copies:
        vp_mask = subunit_ids == vp
        present = residue_ids[vp_mask].tolist()
        selected = per_copy.get(vp, present if common is None else common)
        if not set(selected) <= set(present):
            raise ValueError(f"Residue IDs missing from VP {vp}: {sorted(set(selected)-set(present))}")
        mask |= vp_mask & np.isin(residue_ids, selected)
        selections[str(vp)] = selected
    rows = np.flatnonzero(mask).astype(np.int32)
    record = {"schema_version": 1, "scope": "within_selected_nodes",
              "vp_numbering": "zero_based_source_subunit_id", "subunits": copies,
              "residues_by_subunit": selections, "source_node_count": len(mask), "node_count": len(rows)}
    return NodeSelection(rows, record)


def select_topology(topology, *, subunits=None, residues=None,
                    residue_range=None, vp_residues=None):
    """Select complete residues and all their distance atoms from the cache.

    Original VP IDs and residue IDs are preserved. Per-VP lists require explicit
    subunits; unspecified selected copies retain all cached residues.
    """
    if all(value is None for value in (subunits, residues, residue_range, vp_residues)):
        return topology, None
    selection = select_node_rows(topology.residue_ids, topology.subunit_ids, subunits=subunits,
                                  residues=residues, residue_range=residue_range, vp_residues=vp_residues)
    rows = selection.source_node_indices
    nodes = replace(topology, atom_indices=topology.atom_indices[rows],
                    residue_ids=topology.residue_ids[rows], residue_names=topology.residue_names[rows],
                    subunit_ids=topology.subunit_ids[rows])
    record = {**selection.metadata, "distance_atom_count": len(rows)}
    return nodes, NodeSelection(rows, record)


def subunit_contact_summary(node_i, node_j, counts, subunits, frame_count, contact_mode):
    """One record per selected VP/VP pair, including groups with zero edges."""
    copies = np.unique(subunits)
    a = np.searchsorted(copies, subunits[node_i])
    b = np.searchsorted(copies, subunits[node_j])
    keys = np.minimum(a, b)*len(copies)+np.maximum(a, b)
    union = np.bincount(keys, minlength=len(copies)**2)
    appearances = np.zeros(len(copies)**2, dtype=np.int64)
    np.add.at(appearances, keys, counts)
    result = []
    for i, vp in enumerate(copies):
        for j in range(i, len(copies)):
            if (contact_mode == "intra" and i != j) or (contact_mode == "inter" and i == j):
                continue
            key = i*len(copies)+j
            result.append({"subunit_i": int(vp), "subunit_j": int(copies[j]),
                           "contact_type": "intra" if i == j else "inter",
                           "union_edges": int(union[key]), "edge_appearances": int(appearances[key]),
                           "mean_contacts_per_frame": int(appearances[key])/frame_count})
    return result
