"""Explicit-H chemical templates and vectorized CPU geometry.

Port of the project's conservative chemical baseline. Protein identities come
from the validated GRO cache, never from CA contacts or selection boundaries.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .contacts import validate_contact_mode
from .layers import CHEMICAL_LAYERS

DONORS = {
    'GLUP': {'OE2': ('HE2',)},
    'ARG': {'NE': ('HE',), 'NH1': ('HH11', 'HH12'), 'NH2': ('HH21', 'HH22')},
    'ASN': {'ND2': ('HD21', 'HD22')}, 'CYS': {'SG': ('HG1',)},
    'GLN': {'NE2': ('HE21', 'HE22')}, 'LYS': {'NZ': ('HZ1', 'HZ2', 'HZ3')},
    'SER': {'OG': ('HG1',)}, 'THR': {'OG1': ('HG1',)},
    'TRP': {'NE1': ('HE1',)}, 'TYR': {'OH': ('HH',)},
}
ACCEPTORS = {'GLUP': ('OE1', 'OE2'), 'ASN': ('OD1',), 'ASP': ('OD1', 'OD2'), 'GLN': ('OE1',),
             'GLU': ('OE1', 'OE2'), 'SER': ('OG',), 'THR': ('OG1',), 'TYR': ('OH',)}
STANDARD = set('ALA ARG ASN ASP CYS GLN GLU GLUP GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split())


@dataclass(frozen=True)
class ChemicalTemplates:
    arrays: dict
    resids: np.ndarray
    subunits: np.ndarray

    @property
    def atom_indices(self):
        return np.unique(np.concatenate([self.arrays[k] for k in
            ('donor_atom', 'hydrogen_atom', 'acceptor_atom', 'negative_atom', 'positive_atom')]))

    def summary(self):
        a = self.arrays
        return dict(node_count=len(self.resids), chemical_atom_count=len(self.atom_indices),
            donor_hydrogen_pairs=len(a['donor_atom']), donor_groups=len(np.unique(a['donor_atom'])),
            acceptors=len(a['acceptor_atom']), negative_atoms=len(a['negative_atom']),
            positive_atoms=len(a['positive_atom']),
            terminal_geometry_atoms=int(a['negative_terminal'].sum()+a['positive_terminal'].sum()))


def protein_atom_lookup(protein, topology):
    """Map validated GRO protein atoms to selected physical residue nodes."""
    identities = {(int(v), int(r)): i for i, (v, r) in
                  enumerate(zip(topology.subunit_ids, topology.residue_ids, strict=True))}
    lookup = [{} for _ in identities]
    fields = ['protein_atom_indices', 'protein_subunits', 'protein_resids', 'protein_resnames', 'protein_atom_names']
    for atom, vp, resid, resname, name in zip(*(protein[k] for k in fields), strict=True):
        node = identities.get((int(vp), int(resid)))
        if node is None:
            continue
        if str(resname) != topology.residue_names[node] or str(name) in lookup[node]:
            raise ValueError('Inconsistent residue name or duplicate protein atom')
        lookup[node][str(name)] = int(atom)
    return lookup


def build_templates(protein, topology):
    """Build only selected nodes; complete atom names define true termini.

    `protein` is the full protein mapping from an already validated GRO cache.
    Unsupported names/protonation or incomplete templates fail explicitly.
    """
    lookup = protein_atom_lookup(protein, topology)
    rows = {k: [] for k in ('donor_atom', 'hydrogen_atom', 'donor_node', 'acceptor_atom',
        'acceptor_node', 'negative_atom', 'negative_node', 'negative_terminal',
        'positive_atom', 'positive_node', 'positive_terminal')}
    for node, (names, resname) in enumerate(zip(lookup, topology.residue_names, strict=True)):
        if resname not in STANDARD:
            raise ValueError(f'Unsupported chemical residue {resname} at node {node}')
        def require(name):
            if name not in names:
                raise ValueError(f'Missing {resname}:{name} at VP{topology.subunit_ids[node]}:{topology.residue_ids[node]}')
            return names[name]
        def charge(polarity, name, terminal=False):
            rows[polarity+'_atom'].append(require(name))
            rows[polarity+'_node'].append(node)
            rows[polarity+'_terminal'].append(terminal)
        nterm = bool(set(names) & {'H1', 'H2', 'H3'})
        cterm = bool(set(names) & {'OT1', 'OT2'})
        if nterm and (resname == 'PRO' or not {'H1', 'H2', 'H3'} <= names.keys() or 'HN' in names):
            raise ValueError('Unsupported or incomplete N-terminus naming')
        if cterm and (not {'OT1', 'OT2'} <= names.keys() or 'O' in names):
            raise ValueError('Unsupported or incomplete C-terminus naming')
        donors = dict(DONORS.get(str(resname), {}))
        if resname != 'PRO':
            donors['N'] = ('H1', 'H2', 'H3') if nterm else ('HN',)
        acceptors = list(('OT1', 'OT2') if cterm else ('O',)) + list(ACCEPTORS.get(str(resname), ()))
        if resname == 'HIS':
            hd, he = 'HD1' in names, 'HE2' in names
            if hd == he:
                raise ValueError('HIS requires exactly one explicit HD1/HE2 proton')
            donors['ND1' if hd else 'NE2'] = ('HD1' if hd else 'HE2',)
            acceptors.append('NE2' if hd else 'ND1')
        for donor, hydrogens in sorted(donors.items()):
            for hydrogen in sorted(hydrogens):
                rows['donor_atom'].append(require(donor))
                rows['hydrogen_atom'].append(require(hydrogen))
                rows['donor_node'].append(node)
        for acceptor in sorted(acceptors):
            rows['acceptor_atom'].append(require(acceptor))
            rows['acceptor_node'].append(node)
        for name in {'ASP': ('OD1', 'OD2'), 'GLU': ('OE1', 'OE2')}.get(str(resname), ()):
            charge('negative', name)
        for name in {'LYS': ('NZ',), 'ARG': ('NE', 'NH1', 'NH2')}.get(str(resname), ()):
            charge('positive', name)
        if nterm:
            charge('positive', 'N', True)
        if cterm:
            charge('negative', 'OT1', True)
            charge('negative', 'OT2', True)
    arrays = {k: np.asarray(v, dtype=bool if k.endswith('_terminal') else np.int32) for k, v in rows.items()}
    return ChemicalTemplates(arrays, topology.residue_ids, topology.subunit_ids)


def _neighbors(left, right, cutoff):
    if not len(left) or not len(right):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    neighbors = cKDTree(right).query_ball_point(left, cutoff)
    counts = np.fromiter((len(x) for x in neighbors), dtype=np.int64, count=len(left))
    i = np.repeat(np.arange(len(left)), counts)
    j = np.fromiter((v for row in neighbors for v in row), dtype=np.int64, count=int(counts.sum()))
    order = np.lexsort((j, i))
    i, j = i[order], j[order]
    return i, j, np.linalg.norm(left[i]-right[j], axis=1)


def _allowed(i, j, templates, mode):
    intra = templates.subunits[i] == templates.subunits[j]
    keep = ~(intra & (np.abs(templates.resids[i].astype(np.int64)-templates.resids[j]) <= 3))
    if mode != 'both':
        keep &= intra == (mode == 'intra')
    return keep


def _aggregate(i, j, distances, templates, angles=None):
    n = len(templates.resids)
    keys = np.minimum(i, j).astype(np.int64)*n + np.maximum(i, j)
    order = np.argsort(keys, kind='stable')
    keys = keys[order]
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1])+1] if len(keys) else np.empty(0, dtype=int)
    unique = keys[starts]
    a, b = (unique//n).astype(np.int32), (unique % n).astype(np.int32)
    result = dict(node_i=a, node_j=b, is_intra=templates.subunits[a] == templates.subunits[b],
        distance=np.minimum.reduceat(distances[order], starts) if len(starts) else np.empty(0, dtype=np.float64),
        event_count=np.diff(np.r_[starts, len(keys)]).astype(np.int64) if len(starts) else np.empty(0, dtype=np.int64))
    if angles is not None:
        forward = (i[order] < j[order]).astype(np.int64)
        result.update(max_angle=np.maximum.reduceat(angles[order], starts) if len(starts) else np.empty(0, dtype=np.float64),
            donor_i_events=np.add.reduceat(forward, starts) if len(starts) else np.empty(0, dtype=np.int64))
        result['donor_j_events'] = result['event_count']-result['donor_i_events']
    return result


def compute_chemical_contacts(coordinates, templates, *, contact_mode='both', layers=CHEMICAL_LAYERS):
    """Compute canonical undirected residue edges and atom-event multiplicity."""
    validate_contact_mode(contact_mode)
    if not layers or len(set(layers)) != len(layers) or any(k not in CHEMICAL_LAYERS for k in layers):
        raise ValueError('Choose distinct known chemical layers')
    xyz = np.asarray(coordinates)
    atoms = templates.atom_indices
    if xyz.ndim != 2 or xyz.shape[1] != 3 or (len(atoms) and (atoms[0] < 0 or atoms[-1] >= len(xyz))):
        raise ValueError('Chemical atom indices exceed coordinate dimensions')
    if not np.isfinite(xyz[atoms]).all():
        raise ValueError('Nonfinite chemical coordinates')
    a, result = templates.arrays, {}
    if 'hbond' in layers:
        donor, hydrogen, acceptor = (xyz[a[k]].astype(np.float64) for k in ('donor_atom', 'hydrogen_atom', 'acceptor_atom'))
        d, ac, distance = _neighbors(donor, acceptor, 3.0)
        keep = _allowed(a['donor_node'][d], a['acceptor_node'][ac], templates, contact_mode)
        d, ac, distance = d[keep], ac[keep], distance[keep]
        dh, ah = donor[d]-hydrogen[d], acceptor[ac]-hydrogen[d]
        denom = np.linalg.norm(dh, axis=1)*np.linalg.norm(ah, axis=1)
        if np.any(denom <= 0) or not np.isfinite(denom).all():
            raise ValueError('Invalid D-H-A angle denominator')
        angle = np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i', dh, ah)/denom, -1., 1.)))
        keep = angle >= 120.0
        result['hbond'] = _aggregate(a['donor_node'][d[keep]], a['acceptor_node'][ac[keep]], distance[keep], templates, angle[keep])
    if any(k.startswith('salt_') for k in layers):
        neg, pos = (xyz[a[k]].astype(np.float64) for k in ('negative_atom', 'positive_atom'))
        ni, pi, distance = _neighbors(neg, pos, 6.0)
        keep = _allowed(a['negative_node'][ni], a['positive_node'][pi], templates, contact_mode)
        ni, pi, distance = ni[keep], pi[keep], distance[keep]
        terminal = a['negative_terminal'][ni] | a['positive_terminal'][pi]
        for kind in ('salt_sidechain', 'salt_terminal'):
            if kind in layers:
                keep = terminal == (kind == 'salt_terminal')
                result[kind] = _aggregate(a['negative_node'][ni[keep]], a['positive_node'][pi[keep]], distance[keep], templates)
    return result
