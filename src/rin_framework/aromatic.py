"""Curated-v2 fused aromatic geometry with batched SVD and spatial queries.

One aromatic system per residue; orientation is descriptive for pi-pi.
Distance/angle tolerances and the self-only exclusion reproduce the legacy
curated-v2 method, independently of the CA/explicit-H sequence policy.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .chemical import protein_atom_lookup, STANDARD
from .contacts import validate_contact_mode
from .layers import AROMATIC_LAYERS, AROMATIC_EPS

# Atom order matches the frozen legacy templates, including fused indole.
RINGS = {
    'PHE': ('CG', 'CD1', 'CE1', 'CZ', 'CE2', 'CD2'),
    'TYR': ('CG', 'CD1', 'CE1', 'CZ', 'CE2', 'CD2'),
    'HIS': ('CG', 'ND1', 'CE1', 'NE2', 'CD2'),
    'TRP': ('CG', 'CD1', 'NE1', 'CE2', 'CD2', 'CZ2', 'CH2', 'CZ3', 'CE3'),
}
RING_NAMES = {'PHE': 'phenyl', 'TYR': 'phenol', 'HIS': 'imidazole', 'TRP': 'indole_fused'}


@dataclass(frozen=True)
class AromaticTemplates:
    arrays: dict
    resids: np.ndarray
    subunits: np.ndarray

    @property
    def atom_indices(self):
        a = self.arrays
        rings = a['ring_atom_indices']
        return np.unique(np.concatenate((rings[rings >= 0], a['cation_atom'])))

    def summary(self):
        return dict(node_count=len(self.resids), chemical_atom_count=len(self.atom_indices),
                    aromatic_systems=len(self.arrays['ring_node']),
                    aromatic_ring_atoms=int(self.arrays['ring_size'].sum()),
                    cation_centers=len(self.arrays['cation_node']), trp_representation='fused')


def build_aromatic_templates(protein, topology):
    lookup = protein_atom_lookup(protein, topology)
    rows, nodes, names, cations, cnodes = [], [], [], [], []
    width = max(map(len, RINGS.values()))
    for node, (atoms, residue) in enumerate(zip(lookup, topology.residue_names, strict=True)):
        if residue not in STANDARD:
            raise ValueError(f'Unsupported aromatic residue/protonation: {residue}')
        def atom(name):
            if name not in atoms:
                raise ValueError(f'Missing {residue}:{name} at VP{topology.subunit_ids[node]}:{topology.residue_ids[node]}')
            return atoms[name]
        if residue in RINGS:
            if residue == 'HIS' and (('HD1' in atoms) == ('HE2' in atoms)):
                raise ValueError('Aromatic HIS requires a resolved neutral HD1/HE2 tautomer')
            rows.append([atom(k) for k in RINGS[residue]])
            nodes.append(node)
            names.append(RING_NAMES[residue])
        if residue in ('ARG', 'LYS'):
            cations.append(atom('CZ' if residue == 'ARG' else 'NZ'))
            cnodes.append(node)
    indices = np.full((len(rows), width), -1, dtype=np.int32)
    for i, row in enumerate(rows):
        indices[i, :len(row)] = row
    arrays = dict(ring_atom_indices=indices, ring_size=np.array([len(x) for x in rows], dtype=np.int32),
        ring_node=np.array(nodes, dtype=np.int32), ring_name=np.array(names, dtype='U12'),
        cation_atom=np.array(cations, dtype=np.int32), cation_node=np.array(cnodes, dtype=np.int32))
    return AromaticTemplates(arrays, topology.residue_ids, topology.subunit_ids)


def ring_geometry(coordinates, templates):
    """Batch only equally sized rings; no padded atoms enter means or SVD."""
    a = templates.arrays
    centers = np.empty((len(a['ring_node']), 3), dtype=np.float64)
    normals = np.empty_like(centers)
    for size in np.unique(a['ring_size']):
        rows = np.flatnonzero(a['ring_size'] == size)
        points = np.asarray(coordinates[a['ring_atom_indices'][rows, :size]], dtype=np.float64)
        centroid = points.mean(axis=1)
        _, singular, vh = np.linalg.svd(points-centroid[:, None, :], full_matrices=False)
        if np.any(singular[:, 1] <= 0):
            raise ValueError('Degenerate aromatic ring geometry')
        normal = vh[:, -1, :]
        centers[rows] = centroid
        normals[rows] = normal/np.linalg.norm(normal, axis=1)[:, None]
    return centers, normals


def acute_angles(left, right):
    ln, rn = np.linalg.norm(left, axis=1), np.linalg.norm(right, axis=1)
    if np.any(ln <= 0) or np.any(rn <= 0):
        raise ValueError('Angle vectors must be nonzero')
    cosine = np.abs(np.einsum('ij,ij->i', left/ln[:, None], right/rn[:, None]))
    return np.degrees(np.arccos(np.clip(cosine, 0., 1.)))


def orientation_codes(normal, approach_i, approach_j):
    codes = np.full(len(normal), 3, dtype=np.int8)
    codes[(normal >= 60) & (approach_i <= 30) & (approach_j >= 60)] = 1
    codes[(normal >= 60) & (approach_j <= 30) & (approach_i >= 60)] = 2
    codes[normal <= 30] = 0
    return codes


def _scope(i, j, templates, mode):
    intra = templates.subunits[i] == templates.subunits[j]
    keep = i != j  # Physical node IDs, never residue IDs alone across VPs.
    if mode != 'both':
        keep &= intra == (mode == 'intra')
    return keep


def _edges(i, j, distances, templates, **geometry):
    low, high = np.minimum(i, j), np.maximum(i, j)
    order = np.lexsort((high, low))
    return dict(node_i=low[order].astype(np.int32), node_j=high[order].astype(np.int32),
        distance=distances[order], is_intra=templates.subunits[low[order]] == templates.subunits[high[order]],
        event_count=np.ones(len(order), dtype=np.int64), **{k: v[order] for k, v in geometry.items()})


def compute_aromatic_contacts(coordinates, templates, *, contact_mode='both', layers=AROMATIC_LAYERS):
    validate_contact_mode(contact_mode)
    if not layers or len(set(layers)) != len(layers) or any(k not in AROMATIC_LAYERS for k in layers):
        raise ValueError('Choose distinct known aromatic layers')
    xyz = np.asarray(coordinates)
    atoms = templates.atom_indices
    if xyz.ndim != 2 or xyz.shape[1] != 3 or (len(atoms) and (atoms[0] < 0 or atoms[-1] >= len(xyz))):
        raise ValueError('Aromatic atom indices exceed coordinate dimensions')
    if not np.isfinite(xyz[atoms]).all():
        raise ValueError('Nonfinite aromatic coordinates')
    a, result = templates.arrays, {}
    centers, normals = ring_geometry(xyz, templates)
    ring_tree = cKDTree(centers)
    if 'pi_pi' in layers:
        pairs = ring_tree.query_pairs(6.0+AROMATIC_EPS, output_type='ndarray')
        left, right = pairs[:, 0], pairs[:, 1]
        keep = _scope(a['ring_node'][left], a['ring_node'][right], templates, contact_mode)
        left, right = left[keep], right[keep]
        delta = centers[right]-centers[left]
        distance = np.linalg.norm(delta, axis=1)
        keep = (distance > 0) & (distance <= 6.0+AROMATIC_EPS)
        left, right, delta, distance = left[keep], right[keep], delta[keep], distance[keep]
        direction = delta/distance[:, None]
        normal = acute_angles(normals[left], normals[right])
        ai, aj = acute_angles(normals[left], direction), acute_angles(normals[right], direction)
        result['pi_pi'] = _edges(a['ring_node'][left], a['ring_node'][right], distance, templates,
            normal_angle=normal, approach_i=ai, approach_j=aj,
            orientation=orientation_codes(normal, ai, aj))
    if 'cation_pi' in layers:
        cations = xyz[a['cation_atom']].astype(np.float64)
        neighbors = ring_tree.query_ball_point(cations, 7.0+AROMATIC_EPS)
        counts = np.fromiter((len(x) for x in neighbors), dtype=np.int64, count=len(cations))
        ci = np.repeat(np.arange(len(cations)), counts)
        ri = np.fromiter((i for row in neighbors for i in row), dtype=np.int64, count=int(counts.sum()))
        keep = _scope(a['cation_node'][ci], a['ring_node'][ri], templates, contact_mode)
        ci, ri = ci[keep], ri[keep]
        delta = cations[ci]-centers[ri]
        distance = np.linalg.norm(delta, axis=1)
        keep = (distance > 0) & (distance <= 7.0+AROMATIC_EPS)
        ci, ri, delta, distance = ci[keep], ri[keep], delta[keep], distance[keep]
        angle = acute_angles(normals[ri], delta)
        keep = angle <= 60.0+AROMATIC_EPS
        ci, ri, delta, distance, angle = ci[keep], ri[keep], delta[keep], distance[keep], angle[keep]
        vertical = np.abs(np.einsum('ij,ij->i', delta, normals[ri]))
        lateral = np.sqrt(np.maximum(distance*distance-vertical*vertical, 0.0))
        result['cation_pi'] = _edges(a['cation_node'][ci], a['ring_node'][ri], distance, templates,
            cation_node=a['cation_node'][ci], ring_node=a['ring_node'][ri],
            approach_angle=angle, vertical_displacement=vertical, lateral_displacement=lateral)
    return result
