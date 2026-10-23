"""Portable PyMOL scene. Run the exported copy: run /path/to/load_rin.py

Uses only PyMOL and Python's standard library. Importing it creates no scene.
"""
import colorsys
import hashlib
import json
import math
from pathlib import Path
import re


def read_bundle(directory):
    directory = Path(directory)
    metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
    if metadata.get('state') != 'complete' or metadata.get('renderer') != 'pymol':
        raise ValueError('Require a completed PyMOL export')
    raw = (directory / 'rin_graph.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != metadata['artifact_sha256']['rin_graph.json']:
        raise ValueError('PyMOL graph SHA256 mismatch')
    data = json.loads(raw)
    if data.get('schema_version') != 1:
        raise ValueError('Unsupported PyMOL graph schema')
    return data


def number_set(value, available, label):
    """Space/plus separated integers or inclusive ranges; no eval or selections."""
    text = str(value).strip()
    if text.lower() in ('', 'all'):
        return set(available)
    selected = set()
    for token in re.split(r'[+\s]+', text):
        match = re.fullmatch(r'(\d+)(?:-(\d+))?', token)
        if not match:
            raise ValueError(f'{label}: use numbers/ranges separated by +, for example 0+2 or 204-250')
        start = int(match[1]); end = int(match[2] or match[1])
        if start > end:
            raise ValueError(f'{label}: reversed range')
        # Check endpoints before expanding a user-supplied range.
        if start not in available or end not in available or end - start + 1 > len(available):
            raise ValueError(f'{label}: selection outside exported data')
        selected.update(range(start, end + 1))
    if not selected <= set(available):
        raise ValueError(f'{label}: missing values in exported data')
    return selected


def select_graph(data, vps='all', residues='all', mode='auto', min_occ=0):
    vps = number_set(vps, set(data['subunits']), 'VP')
    rows = [i for i, vp in enumerate(data['subunits']) if vp in vps]
    if str(residues).strip().lower() not in ('', 'all'):
        wanted = number_set(residues, {data['resids'][i] for i in rows}, 'Residues')
        for vp in vps:
            have = {data['resids'][i] for i in rows if data['subunits'][i] == vp}
            if not wanted <= have:
                raise ValueError(f'Residues missing from exported VP{vp}')
        rows = [i for i in rows if data['resids'][i] in wanted]
    mode = str(mode).strip().lower()
    if mode == 'auto':
        mode = 'intra' if len(vps) == 1 else data['contact_mode']
    if mode not in ('intra', 'inter', 'both'):
        raise ValueError('Mode must be auto, intra, inter or both')
    if len(vps) == 1 and mode != 'intra':
        raise ValueError('One VP supports intra only; select two or more VPs for inter contacts')
    if data['contact_mode'] != 'both' and mode != data['contact_mode']:
        raise ValueError('Cannot restore a contact category absent from this export')
    cutoff = float(min_occ)
    if not math.isfinite(cutoff) or not 0 <= cutoff <= 1:
        raise ValueError('min_occ must be finite and between 0 and 1')
    chosen = set(rows)
    edges = [k for k, (i, j, intra, occ) in enumerate(zip(
        data['node_i'], data['node_j'], data['is_intra'], data['occupancy']))
        if i in chosen and j in chosen and occ >= cutoff
        and (mode == 'both' or intra == (mode == 'intra'))]
    traces = [(i, j) for i, j in zip(data['trace_i'], data['trace_j']) if i in chosen and j in chosen]
    return dict(rows=rows, edges=edges, traces=traces, mode=mode, min_occ=cutoff)


def vp_color(vp):
    return colorsys.hsv_to_rgb((int(vp) * 0.618033988749895) % 1, 0.60, 0.80)


class RINScene:
    """Own only explicitly created objects; do not clear the user's session."""
    def __init__(self, data, cmd, prefix='rin'):
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', prefix):
            raise ValueError('Invalid object prefix')
        self.data, self.cmd, self.prefix = data, cmd, prefix
        self.objects = []
        self.last_selection = None
        self.names = {k: f'{prefix}_{k}' for k in ('nodes', 'intra', 'inter', 'trace')}

    def show(self, vps='all', residues='all', mode='auto', min_occ=0, trace=1, zoom=1):
        """rin_show vps=0+2, residues=204-300, mode=inter, min_occ=0.5

        Filters presentation only. Single VP auto mode means intra.
        """
        from chempy import Atom
        from chempy.models import Indexed
        from pymol.cgo import BEGIN, END, LINES, VERTEX, COLOR, CYLINDER
        selected = select_graph(self.data, vps, residues, mode, min_occ)
        trace, zoom = int(trace), int(zoom)
        if trace not in (0, 1) or zoom not in (0, 1):
            raise ValueError('trace and zoom must be 0 or 1')
        # Validate everything before replacing the previously displayed selection.
        collisions = set(self.names.values()) & (set(self.cmd.get_names('all')) - set(self.objects))
        if collisions:
            raise ValueError('Object name already in use: ' + ', '.join(sorted(collisions)))
        d = self.data
        model = Indexed()
        for i in selected['rows']:
            atom = Atom()
            atom.name, atom.symbol, atom.resn = 'CA', 'C', d['resnames'][i]
            atom.resi, atom.chain, atom.segi = str(d['resids'][i]), str(d['subunits'][i]), 'VP' + str(d['subunits'][i])
            atom.coord = d['xyz'][i]
            atom.id = d['source_node_indices'][i] + 1
            atom.vdw, atom.q, atom.b, atom.hetatm = 1.7, 1.0, 0.0, 0
            model.atom.append(atom)
        rgb = tuple(int(d['style']['foreground'][i:i+2], 16)/255 for i in (1, 3, 5))
        edge_cgo = {'intra': [], 'inter': []}
        for k in selected['edges']:
            kind = 'intra' if d['is_intra'][k] else 'inter'
            color = rgb if kind == 'intra' else (0.85, 0.33, 0.10)
            edge_cgo[kind].extend([CYLINDER, *d['xyz'][d['node_i'][k]], *d['xyz'][d['node_j'][k]],
                                   0.04 + 0.16*d['occupancy'][k], *color, *color])
        trace_cgo = [BEGIN, LINES, COLOR, 0.65, 0.65, 0.65]
        for i, j in selected['traces']:
            trace_cgo.extend([VERTEX, *d['xyz'][i], VERTEX, *d['xyz'][j]])
        trace_cgo.append(END)
        for name in self.objects:
            self.cmd.delete(name)
        self.objects = []
        # PyMOL can renumber ChemPy atom IDs or infer bonds according to global
        # settings. Temporarily freeze these two settings, then restore them.
        previous = {key: self.cmd.get_setting_int(key) for key in ('connect_mode', 'preserve_chempy_ids')}
        try:
            for key in previous:
                self.cmd.set(key, 1)
            self.cmd.load_model(model, self.names['nodes'], state=1, zoom=0)
        finally:
            for key, value in previous.items():
                self.cmd.set(key, value)
        self.objects.append(self.names['nodes'])
        self.cmd.hide('everything', self.names['nodes'])
        self.cmd.show('spheres', self.names['nodes'])
        self.cmd.set('sphere_scale', 0.16, self.names['nodes'])
        for vp in sorted({d['subunits'][i] for i in selected['rows']}):
            color_name = f'{self.prefix}_color_{vp}'
            self.cmd.set_color(color_name, vp_color(vp))
            self.cmd.color(color_name, f'{self.names["nodes"]} and segi VP{vp}')
        for kind, cgo in edge_cgo.items():
            if cgo:
                self.cmd.load_cgo(cgo, self.names[kind], state=1, zoom=0)
                self.objects.append(self.names[kind])
        if trace and selected['traces']:
            self.cmd.load_cgo(trace_cgo, self.names['trace'], state=1, zoom=0)
            self.cmd.set('cgo_line_width', 1, self.names['trace'])
            self.objects.append(self.names['trace'])
        if zoom:
            self.cmd.zoom(self.names['nodes'], buffer=4)
        self.last_selection = selected
        intra = sum(d['is_intra'][k] for k in selected['edges'])
        print(f"RIN: {len(selected['rows'])} CA residues; {len(selected['edges'])} displayed edges "
              f"(intra={intra}, inter={len(selected['edges'])-intra}); occupancy >= {selected['min_occ']:g}.")
        return selected

    def edge(self, vp_i, resid_i, vp_j, resid_j):
        """rin_edge vp_i, resid_i, vp_j, resid_j -- exact saved window count."""
        identity = {(int(vp_i), int(resid_i)), (int(vp_j), int(resid_j))}
        if len(identity) != 2:
            raise ValueError('Select two distinct physical residues')
        d = self.data
        nodes = {(v, r): i for i, (v, r) in enumerate(zip(d['subunits'], d['resids']))}
        if not identity <= nodes.keys():
            raise ValueError('Residue absent from this export')
        pair = sorted(nodes[x] for x in identity)
        for k, (i, j) in enumerate(zip(d['node_i'], d['node_j'])):
            if [i, j] == pair:
                info = dict(frames_present=d['frames_present'][k], frame_count=d['frame_count'],
                            occupancy=d['occupancy'][k], contact_type='intra' if d['is_intra'][k] else 'inter',
                            source_edge_index=d['source_edge_indices'][k])
                print(json.dumps(info, sort_keys=True)); return info
        print('No saved edge for this pair; no absent contact category is inferred.')
        return None


def load_scene(directory, cmd, prefix=None):
    data = read_bundle(directory)
    if prefix is None:
        kind = data.get('contact_kind', 'ca')
        if kind not in ('ca', 'hbond', 'salt_sidechain', 'salt_terminal', 'pi_pi', 'cation_pi'):
            raise ValueError('Unknown chemical layer')
        prefix = 'rin' if kind == 'ca' else 'rin_' + kind
    scene = RINScene(data, cmd, prefix)
    scene.show()
    background = scene.data['style']['background']
    cmd.set_color(prefix + '_background', [int(background[i:i+2], 16)/255 for i in (1, 3, 5)])
    cmd.bg_color(prefix + '_background')
    cmd.extend(prefix + '_show', scene.show)
    cmd.extend(prefix + '_edge', scene.edge)
    print(prefix + '_show vps=0 -- single VP internal contacts; use vps=0+1, mode=inter for a chosen pair.')
    print('Reference structure is one frame; edge occupancy covers the entire saved window.')
    return scene


# PyMOL run sets __script__, not necessarily __file__ (global namespace).
# Normal imports are side-effect free and need neither PyMOL nor NumPy.
if '__script__' in globals() or __name__ == '__main__':
    from pymol import cmd as _rin_cmd
    _rin_script_path = globals().get('__script__') or __file__
    _rin_scene = load_scene(Path(_rin_script_path).resolve().parent, _rin_cmd)
