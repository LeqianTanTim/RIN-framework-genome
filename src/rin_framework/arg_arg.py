"""Copy-aware ARG CZ geometry using the frozen CZ-distance definition."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .chemical import protein_atom_lookup, STANDARD
from .contacts import validate_contact_mode
from .layers import distance_limit, sequence_exclusion


@dataclass(frozen=True)
class ArgArgTemplates:
    arrays: dict
    resids: np.ndarray
    subunits: np.ndarray

    @property
    def atom_indices(self):
        return self.arrays['arg_cz_atom']

    def summary(self):
        return dict(node_count=len(self.resids), chemical_atom_count=len(self.atom_indices),
                    arg_cz_centers=len(self.atom_indices))


def build_arg_arg_templates(protein, topology):
    """Map CZ atoms to selected residue-node rows, preserving other nodes."""
    lookup = protein_atom_lookup(protein, topology)
    atoms, nodes = [], []
    for node, (names, residue) in enumerate(zip(lookup, topology.residue_names, strict=True)):
        if residue not in STANDARD:
            raise ValueError(f'Unsupported Arg-Arg residue naming: {residue}')
        if residue != 'ARG':
            continue
        if 'CZ' not in names:
            raise ValueError(f'Missing ARG:CZ at VP{topology.subunit_ids[node]}:{topology.residue_ids[node]}')
        atoms.append(names['CZ'])
        nodes.append(node)
    indices = np.asarray(atoms, dtype=np.int64)
    if np.any(indices < 0) or np.any(indices > np.iinfo(np.int32).max) or len(np.unique(indices)) != len(indices):
        raise ValueError('ARG CZ atom indices must be distinct, nonnegative int32 indices')
    arrays = dict(arg_cz_atom=indices.astype(np.int32), arg_node=np.asarray(nodes, dtype=np.int32))
    return ArgArgTemplates(arrays, topology.residue_ids, topology.subunit_ids)


def compute_arg_arg_contacts(coordinates, templates, *, contact_mode='both'):
    """Return sorted, unique residue edges; one CZ pair per edge per frame.

    The spatial query only generates candidates. Distances and the same-VP
    sequence exclusion are then checked explicitly in float64.
    """
    validate_contact_mode(contact_mode)
    xyz = np.asarray(coordinates)
    atoms = templates.atom_indices
    if xyz.ndim != 2 or xyz.shape[1] != 3 or np.any((atoms < 0) | (atoms >= len(xyz))):
        raise ValueError('ARG CZ atom indices exceed coordinate dimensions')
    selected = np.asarray(xyz[atoms], dtype=np.float64)
    if not np.isfinite(selected).all():
        raise ValueError('Nonfinite ARG CZ coordinates')
    cutoff = distance_limit('arg_arg')
    pairs = cKDTree(selected).query_pairs(cutoff, output_type='ndarray')
    left, right = pairs[:, 0], pairs[:, 1]
    i, j = templates.arrays['arg_node'][left], templates.arrays['arg_node'][right]
    intra = templates.subunits[i] == templates.subunits[j]
    gap = np.abs(templates.resids[i].astype(np.int64)-templates.resids[j])
    keep = (i != j) & ~(intra & (gap <= sequence_exclusion('arg_arg')))
    if contact_mode != 'both':
        keep &= intra == (contact_mode == 'intra')
    i, j, intra, left, right = i[keep], j[keep], intra[keep], left[keep], right[keep]
    distance = np.linalg.norm(selected[right]-selected[left], axis=1)
    keep = distance <= cutoff
    i, j, intra, distance = i[keep], j[keep], intra[keep], distance[keep]
    low, high = np.minimum(i, j), np.maximum(i, j)
    order = np.lexsort((high, low))
    return dict(node_i=low[order].astype(np.int32), node_j=high[order].astype(np.int32),
                distance=distance[order], is_intra=intra[order],
                event_count=np.ones(len(order), dtype=np.int64))
