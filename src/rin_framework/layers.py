"""Frozen layer definitions; geometry and display anchors are distinct."""
from copy import deepcopy

CHEMICAL_LAYERS = ('hbond', 'salt_sidechain', 'salt_terminal')
AROMATIC_LAYERS = ('pi_pi', 'cation_pi')
ALL_CHEMICAL_LAYERS = (*CHEMICAL_LAYERS, *AROMATIC_LAYERS, 'arg_arg')
AROMATIC_EPS = 1e-12
LABELS = {'ca': 'CA', 'hbond': '氢键', 'salt_sidechain': '侧链盐桥', 'salt_terminal': '末端盐桥', 'pi_pi': 'π–π', 'cation_pi': 'cation–π', 'arg_arg': 'Arg–Arg'}


def chemical_definition(kind):
    if kind == 'arg_arg':
        return arg_arg_definition()
    if kind in AROMATIC_LAYERS:
        return aromatic_definition(kind)
    if kind not in CHEMICAL_LAYERS:
        raise ValueError(f'Unknown chemical layer: {kind}')
    definition = dict(layer=kind, representation='physical_copy_aware',
        node_identity=['subunit_id', 'residue_id'], cutoff_angstrom_inclusive=3.0 if kind == 'hbond' else 6.0,
        exclude_same_subunit_sequence_gap_le=3, periodic_minimum_image=False,
        residue_edge='binary presence per frame; multiple atom events counted separately',
        template_version='explicit_H_standard_protein_v1', ca_prefilter=False,
        terminal_policy='original H1/H2/H3 and OT1/OT2 atom names; never selection boundaries')
    if kind == 'hbond':
        definition.update(distance='donor-heavy-atom to acceptor', dha_angle_degrees_min_inclusive=120.0,
            conditional_sulfur_acceptors=False, histidine='neutral tautomer resolved from HD1/HE2',
            graph_direction='undirected; accepted donor directions retained in frame arrays')
    else:
        definition.update(distance='acidic O to basic N',
            charged_groups='ASP/GLU carboxylate; LYS ammonium; ARG guanidinium; explicit termini',
            bridge_class='both atoms sidechain' if kind == 'salt_sidechain' else 'at least one atom terminal')
    return deepcopy(definition)


def validate_definition(definition, kind):
    if kind == 'ca':
        if not (definition['representation'] == 'physical_copy_aware'
                and definition['node_identity'] == ['subunit_id', 'residue_id']
                and definition['cutoff_angstrom_inclusive'] == 8.0
                and definition['exclude_same_subunit_sequence_gap_le'] == 3):
            raise ValueError('Unsupported CA contact definition')
    elif definition != chemical_definition(kind):
        raise ValueError('Unsupported chemical contact definition')


def layer_from_scope(metadata, suffix):
    scope = metadata['analysis_scope']
    for kind in ('ca', *ALL_CHEMICAL_LAYERS):
        expected = f'multi_frame_{kind}_contacts' if suffix == 'contacts' else f'{kind}_contact_occupancy'
        if scope == expected:
            if metadata.get('contact_kind', kind) != kind:
                raise ValueError('Layer label and scope disagree')
            validate_definition(metadata['contact_definition'], kind)
            return kind
    raise ValueError(f'Unsupported contact layer/scope: {scope}')


def aromatic_definition(kind):
    if kind not in AROMATIC_LAYERS:
        raise ValueError(f'Unknown aromatic layer: {kind}')
    definition = dict(layer=kind, representation='physical_copy_aware',
        node_identity=['subunit_id', 'residue_id'],
        method='RIP-MD-derived-curated-geometry-v2',
        cutoff_angstrom_inclusive=6.0 if kind == 'pi_pi' else 7.0,
        exclude_same_subunit_sequence_gap_le=0, periodic_minimum_image=False,
        residue_edge='binary presence per frame; one fused ring per aromatic residue',
        template_version='standard_protein_aromatic_fused_v1', ca_prefilter=False,
        aromatic_residues=['PHE', 'TYR', 'HIS', 'TRP'], trp_representation='fused',
        plane='SVD best-fit plane through all ring atoms; sign-invariant acute angles',
        distance_positive=True, geometry_comparison_epsilon=AROMATIC_EPS,
        event_count_unit='ring pair' if kind == 'pi_pi' else 'cation-ring pair')
    if kind == 'pi_pi':
        definition.update(distance='ring centroid to ring centroid', orientation_gate=False,
            orientation_codes={'0': 'parallel', '1': 't_face_i_edge_j',
                               '2': 't_edge_i_face_j', '3': 'l_or_oblique'})
    else:
        definition.update(distance='cation reference atom to ring centroid',
            cation_centers={'ARG': 'CZ', 'LYS': 'NZ'}, terminal_cations_included=False,
            acute_approach_angle_degrees_max_inclusive=60.0)
    return definition


def arg_arg_definition():
    return dict(layer='arg_arg', representation='physical_copy_aware',
        node_identity=['subunit_id', 'residue_id'],
        method='RIP-MD-derived-Arg-Arg-CZ-distance-v1',
        cutoff_angstrom_inclusive=5.0, geometry_comparison_epsilon=1e-12,
        exclude_same_subunit_sequence_gap_le=3, periodic_minimum_image=False,
        residue_edge='binary presence per frame; one CZ pair per residue pair',
        template_version='standard_protein_arg_cz_v1', ca_prefilter=False,
        distance='ARG CZ to ARG CZ', center_atom='CZ', orientation_gate=False,
        event_count_unit='CZ pair', energy_calculation=False)


def sequence_exclusion(kind):
    if kind == 'ca':
        return 3
    return chemical_definition(kind)['exclude_same_subunit_sequence_gap_le']


def distance_limit(kind):
    if kind == 'ca':
        return 8.0
    d = chemical_definition(kind)
    return d['cutoff_angstrom_inclusive'] + d.get('geometry_comparison_epsilon', 0.0)


def event_total_key(kind):
    return 'geometry_events' if kind in (*AROMATIC_LAYERS, 'arg_arg') else 'atom_events'
