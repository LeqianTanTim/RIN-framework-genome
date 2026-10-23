"""Stream a frozen trajectory window through independent chemical layers."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import shlex
import sys
import time

import numpy as np
import scipy

from . import __version__
from .chemical import build_templates, compute_chemical_contacts
from .contacts import validate_contact_mode
from .dcd import DCDReader
from .layers import CHEMICAL_LAYERS, AROMATIC_LAYERS, ALL_CHEMICAL_LAYERS, chemical_definition, event_total_key
from .profiles import validate_branch
from .provenance import file_stamp, sha256_file, signature, verify_source
from .selection import parse_vp_residues, select_topology
from .topology import load_ca_topology
from .trajectory import _requested_frames, _write_json


def run_chemical_trajectory(*, trajectory_path, topology_cache, branch, frames, output_dir,
        topology_metadata=None, topology_gro=None, input_check='full', stage='smoke',
        layers=CHEMICAL_LAYERS, subunits=None, residues=None, residue_range=None,
        vp_residues=None, contact_mode=None, command=None):
    """One DCD pass for all chosen layers; uncompressed, lossless NPZ output.

    Geometry templates and event multiplicities are retained. Occupancy remains
    binary per residue pair/frame, separately for each layer.
    """
    started = time.perf_counter()
    out, cache, trajectory = (Path(p).resolve() for p in (output_dir, topology_cache, trajectory_path))
    if out.exists():
        raise FileExistsError(f'Output directory already exists: {out}')
    if stage not in ('smoke', 'exploration', 'production') or input_check not in ('full', 'stat'):
        raise ValueError('Invalid stage or input check')
    if not layers or len(set(layers)) != len(layers) or any(k not in ALL_CHEMICAL_LAYERS for k in layers):
        raise ValueError('Choose distinct known chemical layers')
    validate_branch(branch)
    meta_path = Path(topology_metadata).resolve() if topology_metadata else cache.with_name('metadata.json')
    stamps = {p: file_stamp(p) for p in (cache, meta_path, trajectory)}
    topology = load_ca_topology(cache, meta_path, branch)
    source = topology.source_metadata
    topology, selection = select_topology(topology, subunits=subunits, residues=residues,
        residue_range=residue_range, vp_residues=vp_residues)
    mode = validate_contact_mode(contact_mode or ('intra' if len(np.unique(topology.subunit_ids)) == 1 else 'both'))
    if mode == 'inter' and len(np.unique(topology.subunit_ids)) < 2:
        raise ValueError('Inter-subunit contacts require at least two selected VPs')
    with np.load(cache, allow_pickle=False) as data:
        required = ('protein_atom_indices', 'protein_subunits', 'protein_resids', 'protein_resnames', 'protein_atom_names')
        if not set(required) <= set(data.files):
            raise ValueError('Chemical layers require the GRO protein atom mapping in the validated cache')
        protein = {k: data[k] for k in required}
        templates = {}
        if any(k in CHEMICAL_LAYERS for k in layers):
            templates['explicit_h'] = build_templates(protein, topology)
        if any(k in AROMATIC_LAYERS for k in layers):
            from .aromatic import build_aromatic_templates
            templates['aromatic'] = build_aromatic_templates(protein, topology)
        if 'arg_arg' in layers:
            from .arg_arg import build_arg_arg_templates
            templates['arg_arg'] = build_arg_arg_templates(protein, topology)
    template_arrays = {k: v for item in templates.values() for k, v in item.arrays.items()}
    atom_indices = np.unique(np.concatenate([item.atom_indices for item in templates.values()]))
    template_summary = {k: v for item in templates.values() for k, v in item.summary().items()
                        if k not in ('node_count', 'chemical_atom_count')}
    template_summary.update(node_count=len(topology.residue_ids), chemical_atom_count=len(atom_indices))
    spec = source['trajectory']
    frames = _requested_frames(frames, spec['expected_frame_count'])
    dt, origin = spec['dt_ns'], spec['time_origin_ns']
    gro = Path(topology_gro or source['inputs']['topology']['path']).resolve()
    stamps[gro] = file_stamp(gro)
    validation = {k: verify_source(p, source['inputs'][k], input_check) for k, p in
                  (('topology', gro), ('trajectory', trajectory))}
    now = datetime.now(timezone.utc).isoformat()
    shared = dict(schema_version=1, package_version=__version__, state='running', stage=stage,
        branch=branch, backend='cpu', storage=dict(format='npz', compression='uncompressed', lossless=True),
        input_check=validation, inputs={k: v['observed'] for k, v in validation.items()},
        topology_cache=topology.cache_fingerprint, topology_metadata=topology.metadata_fingerprint,
        topology_summary=source['topology_summary'], trajectory=spec,
        source_time_ns=[origin, origin+(spec['expected_frame_count']-1)*dt], full_frames=frames,
        time_ns=[origin+f*dt for f in frames], contact_mode=mode,
        # Existing node schema uses one CA identity/anchor per node. Chemistry's
        # coordinate scope is explicitly separate and never uses this to search.
        coordinate_shape_per_frame=[len(topology.atom_indices), 3],
        node_coordinate_role='CA display anchors only; not chemical distance atoms',
        chemical_templates=template_summary, chemical_coordinate_shape_per_frame=[len(atom_indices), 3],
        precision='float64 geometry; scipy cKDTree; no periodic minimum-image transform',
        random_seed=None, source_random_seed=source.get('seed'), command=command,
        python_executable=sys.executable, created_utc=now,
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        code_sha256={str(p.relative_to(Path(__file__).resolve().parents[1])): sha256_file(p)
                     for p in sorted(Path(__file__).resolve().parents[1].rglob('*.py'))})
    if selection is not None:
        selection_metadata = dict(selection.metadata)
        selection_metadata['ca_anchor_atom_count'] = selection_metadata.pop('distance_atom_count')
        shared['node_selection'] = selection_metadata
    suite = dict(shared, analysis_scope='chemical_layer_suite', layers=list(layers), timings_ms={})
    metadata = {}
    with DCDReader(trajectory) as reader:
        if reader.header.magic != 'CORD' or reader.atom_count != spec['expected_atom_count'] or reader.n_frames != spec['expected_frame_count']:
            raise ValueError('DCD coordinate/atom/frame counts disagree with topology metadata')
        shared.update(actual_atom_count=reader.atom_count, actual_frame_count=reader.n_frames, dcd_header=reader.header.to_dict())
        for p, stamp in stamps.items():
            if file_stamp(p) != stamp:
                raise ValueError(f'Input changed during preparation: {p}')
        out.mkdir(parents=True, exist_ok=False)
        try:
            np.savez(out/'chemical_templates.npz', **template_arrays,
                node_resids=topology.residue_ids, node_subunits=topology.subunit_ids,
                source_atom_indices=atom_indices, branch=np.asarray(branch))
            template_hash = sha256_file(out/'chemical_templates.npz')
            suite['templates_sha256'] = template_hash
            for kind in layers:
                directory = out/kind/'contacts'
                (directory/'frames').mkdir(parents=True)
                definition = chemical_definition(kind)
                m = dict(shared, analysis_scope=f'multi_frame_{kind}_contacts', contact_kind=kind,
                    contact_definition=definition, frames=[], chemical_templates_sha256=template_hash,
                    timings_ms=dict(contact_compute_ms=0., output_write_ms=0.))
                invariant = dict(inputs_sha256={k: v['observed']['digest'] for k, v in validation.items()},
                    topology_cache_sha256=topology.cache_fingerprint['sha256'], branch=branch,
                    full_frames=frames, dt_ns=dt, time_origin_ns=origin,
                    contact_definition=definition, contact_mode=mode)
                if selection is not None:
                    invariant['node_selection'] = selection_metadata
                m['reproducibility_signature'] = signature(invariant)
                np.savez(directory/'nodes.npz', atom_indices=topology.atom_indices, resids=topology.residue_ids,
                    resnames=topology.residue_names, subunits=topology.subunit_ids, branch=np.asarray(branch),
                    **({} if selection is None else dict(source_node_indices=selection.source_node_indices)))
                m['nodes_sha256'] = sha256_file(directory/'nodes.npz')
                metadata[kind] = m
                _write_json(directory/'metadata.json', m)
            _write_json(out/'metadata.json', suite)
            read_ms, compute_ms, write_ms = 0., 0., 0.
            for frame in frames:
                t = time.perf_counter()
                xyz = reader.read_frame(frame)
                read_ms += (time.perf_counter()-t)*1000
                t = time.perf_counter()
                edges = {}
                if 'explicit_h' in templates:
                    edges.update(compute_chemical_contacts(xyz, templates['explicit_h'], contact_mode=mode,
                        layers=[k for k in layers if k in CHEMICAL_LAYERS]))
                if 'aromatic' in templates:
                    from .aromatic import compute_aromatic_contacts
                    edges.update(compute_aromatic_contacts(xyz, templates['aromatic'], contact_mode=mode,
                        layers=[k for k in layers if k in AROMATIC_LAYERS]))
                if 'arg_arg' in templates:
                    from .arg_arg import compute_arg_arg_contacts
                    edges['arg_arg'] = compute_arg_arg_contacts(xyz, templates['arg_arg'], contact_mode=mode)
                compute_ms += (time.perf_counter()-t)*1000
                del xyz
                t = time.perf_counter()
                for kind, arrays in edges.items():
                    directory, m = out/kind/'contacts', metadata[kind]
                    relative = f'frames/frame_{frame:06d}.npz'
                    np.savez(directory/relative, **arrays, full_frame=np.int64(frame), time_ns=np.float64(origin+frame*dt), branch=np.asarray(branch))
                    m['frames'].append(dict(full_frame=frame, time_ns=origin+frame*dt,
                        edges=len(arrays['node_i']), intra_edges=int(arrays['is_intra'].sum()),
                        inter_edges=int((~arrays['is_intra']).sum()),
                        **{event_total_key(kind): int(arrays['event_count'].sum())},
                        contact_array_shape=[len(arrays['node_i'])], output=relative, sha256=sha256_file(directory/relative)))
                write_ms += (time.perf_counter()-t)*1000
                if len(metadata[layers[0]]['frames']) % 25 == 0:
                    for kind, m in metadata.items():
                        _write_json(out/kind/'contacts/metadata.json', m)
            for p, stamp in stamps.items():
                if file_stamp(p) != stamp:
                    raise ValueError(f'Input changed during computation: {p}')
            suite.update(state='complete', input_stamps_unchanged=True,
                actual_atom_count=reader.atom_count, actual_frame_count=reader.n_frames,
                timings_ms=dict(read_validate_ms=read_ms, chemical_compute_ms=compute_ms, output_write_hash_ms=write_ms,
                    elapsed_before_final_metadata_write_ms=(time.perf_counter()-started)*1000))
            suite['layer_totals'] = {}
            for kind, m in metadata.items():
                m.update(state='complete', input_stamps_unchanged=True,
                    timing_scope='Suite timing includes all layers; see ../../metadata.json', timings_ms=suite['timings_ms'])
                suite['layer_totals'][kind] = {key: sum(r[key] for r in m['frames']) for key in ('edges', 'intra_edges', 'inter_edges', event_total_key(kind))}
                _write_json(out/kind/'contacts/metadata.json', m)
            _write_json(out/'metadata.json', suite)
        except BaseException as error:
            suite.update(state='incomplete', error=f'{type(error).__name__}: {error}')
            _write_json(out/'metadata.json', suite)
            for kind, m in metadata.items():
                m.update(state='incomplete', error=suite['error'])
                _write_json(out/kind/'contacts/metadata.json', m)
            raise
    return suite


def main(argv=None, *, default_layers=CHEMICAL_LAYERS):
    p = argparse.ArgumentParser(description='Compute independent explicit-H, salt, aromatic and/or Arg-Arg RIN layers (CPU).')
    p.add_argument('--trajectory', type=Path, required=True)
    p.add_argument('--topology-cache', type=Path, required=True)
    p.add_argument('--topology-metadata', type=Path)
    p.add_argument('--topology-gro', type=Path)
    p.add_argument('--branch', type=validate_branch, required=True)
    p.add_argument('--frames', type=int, nargs='+', required=True, help='Increasing full-trajectory frame indices')
    p.add_argument('--layers', nargs='+', choices=ALL_CHEMICAL_LAYERS, default=list(default_layers))
    p.add_argument('--subunits', type=int, nargs='+')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--residues', type=int, nargs='+')
    group.add_argument('--residue-range', type=int, nargs=2)
    group.add_argument('--vp-residues', action='append', metavar='VP:RESID,RESID')
    p.add_argument('--contact-mode', choices=('intra', 'inter', 'both'))
    p.add_argument('--input-check', choices=('full', 'stat'), default='full')
    p.add_argument('--stage', choices=('smoke', 'exploration', 'production'), default='smoke')
    p.add_argument('--output-dir', type=Path, required=True)
    args = vars(p.parse_args(argv))
    args['trajectory_path'] = args.pop('trajectory')
    args['vp_residues'] = parse_vp_residues(args['vp_residues'])
    args['command'] = shlex.join(sys.orig_argv) if argv is None else shlex.join([sys.executable, 'chemical_trajectory.py', *argv])
    try:
        m = run_chemical_trajectory(**args)
    except (ValueError, TypeError, KeyError, IndexError, ImportError, OSError) as error:
        p.exit(2, f'Chemical trajectory failed: {error}\n')
    import json
    print(json.dumps({k: m[k] for k in ('state', 'branch', 'chemical_templates', 'layer_totals', 'timings_ms')}))
    return 0
