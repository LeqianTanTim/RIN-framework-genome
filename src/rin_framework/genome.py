"""Genome interface orchestration around the original RIN geometry kernels.

Two passes: cross-species contacts determine the window protein node union;
protein graphs are then evaluated over every selected frame on that fixed union.
Input coordinates must represent the whole, correctly assembled complex.
"""

from pathlib import Path
from types import SimpleNamespace
import argparse, csv, hashlib, json, time
import numpy as np
import MDAnalysis as mda
from scipy.spatial import cKDTree
from MDAnalysis.coordinates.XTC import XTCReader


class ReadOnlyXTCReader(XTCReader):
    """Keep offsets in memory; never write a cache or lock beside input."""

    def _load_offsets(self):
        self._read_offsets(store=False)


from .chemical import build_templates, compute_chemical_contacts
from .aromatic import (
    AromaticTemplates,
    RINGS,
    build_aromatic_templates,
    ring_geometry,
    acute_angles,
    orientation_codes,
)
from .aromatic import compute_aromatic_contacts
from .contacts import compute_ca_contacts

CROSS_LAYERS = ("np_general", "np_hbond", "np_pi_pi", "np_cation_pi", "np_salt_bridge")
PROTEIN_LAYERS = ("pp_ca", "pp_hbond", "pp_salt_sidechain", "pp_pi_pi", "pp_cation_pi")
LAYERS = CROSS_LAYERS + PROTEIN_LAYERS
ROOT = Path(__file__).resolve().parents[2]
DEFS = ROOT / "genome/definitions"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def aggregate(i, j, d, n, **fields):
    """One edge per pair; min distance and optional maximum HB angle."""
    keys = np.asarray(i, dtype=np.int64) * n + np.asarray(j, dtype=np.int64)
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    starts = (
        np.r_[0, np.flatnonzero(np.diff(keys)) + 1]
        if len(keys)
        else np.array([], dtype=int)
    )
    unique = keys[starts]
    out = {
        "node_i": (unique // n).astype(np.int32),
        "node_j": (unique % n).astype(np.int32),
        "distance": (
            np.minimum.reduceat(np.asarray(d)[order], starts)
            if len(starts)
            else np.array([])
        ),
    }
    for name, values in fields.items():
        out[name] = (
            np.maximum.reduceat(np.asarray(values)[order], starts)
            if len(starts)
            else np.array([])
        )
    return out


def edge_keys(edges, n):
    return edges["node_i"].astype(np.int64) * n + edges["node_j"]


def save_edges(path, edges):
    # No atomic-event traces or donor-direction statistics in production outputs.
    keep = (
        "node_i",
        "node_j",
        "distance",
        "max_angle",
        "normal_angle",
        "approach_i",
        "approach_j",
        "orientation",
        "approach_angle",
        "vertical_displacement",
        "lateral_displacement",
    )
    arrays = {
        k: np.asarray(
            v,
            dtype=(
                np.float32
                if np.asarray(v).dtype.kind == "f"
                else np.int8 if k == "orientation" else np.int32
            ),
        )
        for k, v in edges.items()
        if k in keep
    }
    np.savez_compressed(path, **arrays)


def strict_runs(active):
    """Half-open runs of selected-frame ordinals. A zero always terminates a run."""
    active = np.asarray(active, dtype=bool)
    changes = np.diff(np.r_[False, active, False].astype(np.int8))
    return np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)


def classify_phosphate(
    lookup, atom_names, elements, types, charges, neighbors, template
):
    """Return eligible O indices or a verified skip; no residue-number rules."""
    required = {"P", "O1P", "O2P"}
    present = required & lookup.keys()
    if not present:
        # An unrecognized P atom name is an error, not a phosphate-free residue.
        if any(elements[i] == "P" for i in lookup.values()):
            raise ValueError("Unrecognized phosphate atom naming")
        if not {"O5'", "H5T", "C5'"} <= lookup.keys():
            raise ValueError(
                "Phosphate absent but supported hydroxyl terminus not identified"
            )
        o, h, c = (lookup[k] for k in ["O5'", "H5T", "C5'"])
        if neighbors.get(o, set()) != {h, c} or neighbors.get(h, set()) != {o}:
            raise ValueError("Invalid phosphate-free hydroxyl connectivity")
        if (
            types[o] != "ON5"
            or types[h] != "HN5"
            or not np.allclose(charges[[o, h]], [-0.66, 0.43], rtol=0, atol=1e-5)
        ):
            raise ValueError("Unsupported hydroxyl chemical state")
        return [], "verified_phosphate_free_5prime_hydroxyl"
    if present != required or "O5'" not in lookup:
        raise ValueError("Incomplete phosphate P/O1P/O2P/O5-prime template")
    if "H5T" in lookup:
        raise ValueError("Conflicting phosphate and hydroxyl terminal template")
    p, o1, o2, o5 = (lookup[k] for k in ["P", "O1P", "O2P", "O5'"])
    for name, expected in template.items():
        i = lookup[name]
        if types[i] != expected["type"] or not np.isclose(
            charges[i], expected["charge"], rtol=0, atol=1e-5
        ):
            raise ValueError(f"Unsupported phosphate chemical state at {name}")
    if elements[p] != "P" or any(elements[i] != "O" for i in [o1, o2, o5]):
        raise ValueError("Phosphate element mismatch")
    attached = neighbors.get(p, set())
    remaining = attached - {o1, o2, o5}
    if len(attached) != 4 or not {o1, o2, o5} <= attached or len(remaining) != 1:
        raise ValueError("Invalid phosphodiester P connectivity")
    other = next(iter(remaining))
    if atom_names[other] != "O3'" or elements[other] != "O" or other in lookup.values():
        raise ValueError("Expected inter-nucleotide phosphodiester O3-prime")
    if neighbors.get(o1, set()) != {p} or neighbors.get(o2, set()) != {p}:
        raise ValueError("Nonbridging oxygen is protonated or has unsupported bonds")
    if "C5'" not in lookup or neighbors.get(o5, set()) != {p, lookup["C5'"]}:
        raise ValueError("Invalid phosphate O5-prime connectivity")
    return [o1, o2], "eligible_phosphodiester"


def build_salt_templates(system, definition):
    targets = set()
    for node in system.dna_nodes:
        targets.update(system.lookups[node].values())
    # Store only DNA adjacency; do not duplicate a whole-system bond graph.
    neighbors = {}
    for i, j in system.bonds:
        i, j = int(i), int(j)
        if i in targets:
            neighbors.setdefault(i, set()).add(j)
        if j in targets:
            neighbors.setdefault(j, set()).add(i)
    names = system.bio.names
    elements = system.bio.elements
    types = system.bio.types
    charges = system.bio.charges
    oxygen = []
    audit = []
    dna_nodes = set(map(int, system.dna_nodes))
    for node in system.dna_nodes:
        node = int(node)
        lookup = system.lookups[node]
        name = str(system.resnames[node])
        if name not in definition["templates"]:
            raise ValueError("Unsupported DNA salt template " + name)
        try:
            atoms, status = classify_phosphate(
                lookup,
                names,
                elements,
                types,
                charges,
                neighbors,
                definition["templates"][name],
            )
            if atoms:
                p = lookup["P"]
                other = next(i for i in neighbors[p] if names[i] == "O3'")
                if (
                    int(system.atom_node[other]) not in dna_nodes
                    or system.molecule[system.atom_node[other]] != system.molecule[node]
                ):
                    raise ValueError("Phosphate linked outside selected DNA molecule")
        except ValueError as exc:
            raise ValueError(
                f"DNA salt template node {node} {name}{system.resid[node]}: {exc}"
            ) from exc
        oxygen.extend(atoms)
        audit.append(
            {
                "node_id": node,
                "resid": int(system.resid[node]),
                "resname": name,
                "status": status,
                "negative_atom_indices": atoms,
            }
        )
    a = system.chem.arrays
    positive = a["positive_atom"][~a["positive_terminal"]]
    expected = []
    for node in range(system.nprotein):
        expected.extend(
            system.lookups[node][name]
            for name in definition["positive_sidechain_atoms"].get(
                str(system.resnames[node]), []
            )
        )
    if set(map(int, positive)) != set(expected):
        raise ValueError(
            "Protein salt template differs from frozen LYS/ARG sidechain definition"
        )
    return np.array(oxygen, dtype=np.int32), positive, audit


def salt_contacts(xyz, negative, positive, atom_node, nnode, general_keys, cutoff=6.0):
    """Evaluate full O/N sets for candidate node pairs; no sequence exclusion."""
    if not len(negative) or not len(positive):
        return aggregate(
            np.array([], dtype=int), np.array([], dtype=int), np.array([]), nnode
        )
    lists = cKDTree(xyz[positive]).query_ball_point(xyz[negative], cutoff)
    oi = negative[np.repeat(np.arange(len(negative)), [len(x) for x in lists])]
    ni = positive[np.array([i for row in lists for i in row], dtype=int)]
    left, right = atom_node[oi], atom_node[ni]
    distance = np.linalg.norm(xyz[oi] - xyz[ni], axis=1)
    keep = distance <= cutoff
    if general_keys is not None:
        keep &= np.isin(left.astype(np.int64) * nnode + right, general_keys)
    return aggregate(left[keep], right[keep], distance[keep], nnode)


class System:
    def __init__(self, topology, structure, protein_selection, dna_selection):
        self.u = mda.Universe(str(topology), str(structure))
        self.protein = self.u.select_atoms(protein_selection)
        self.dna = self.u.select_atoms(dna_selection)
        if not len(self.protein) or not len(self.dna):
            raise ValueError("Empty protein or DNA selection")
        self.bio = self.protein + self.dna
        if not np.array_equal(self.bio.indices, np.arange(len(self.bio))):
            raise ValueError(
                "Current adapter requires ordered contiguous protein then DNA atoms at the start of the TPR"
            )
        self.res = self.bio.residues
        self.n = len(self.res)
        if not np.array_equal(self.res.resindices, np.arange(self.n)):
            raise ValueError("Noncontiguous residue indices")
        self.atom_node = self.bio.resindices.astype(np.int32)
        self.original_resid = np.empty(len(self.bio), dtype=np.int32)
        names = self.bio.names
        rn = self.bio.resnames
        with Path(structure).open() as f:
            f.readline()
            if int(f.readline()) != len(self.u.atoms):
                raise ValueError("GRO/TPR atom count mismatch")
            for i in range(len(self.bio)):
                line = f.readline()
                if line[5:10].strip() != rn[i] or line[10:15].strip() != names[i]:
                    raise ValueError(f"GRO/TPR identity mismatch at atom {i}")
                self.original_resid[i] = int(line[:5])
        self.starts = np.r_[0, np.flatnonzero(np.diff(self.atom_node)) + 1]
        self.resid = self.original_resid[self.starts]
        self.molecule = self.bio.molnums[self.starts].astype(np.int32)
        self.resnames = self.bio.resnames[self.starts]
        self.nprotein = len(self.protein.residues)
        self.dna_nodes = self.dna.residues.resindices
        self.masses = self.bio.masses.astype(float)
        if not np.all(self.masses > 0):
            raise ValueError("Missing/nonpositive mass")
        if not set(self.bio.elements) <= {"C", "N", "O", "P", "S", "H"}:
            raise ValueError("Unexpected element")
        self.mass_per_node = np.add.reduceat(self.masses, self.starts)
        self.pheavy = self.protein.indices[self.protein.elements != "H"]
        self.dheavy = self.dna.indices[self.dna.elements != "H"]
        self.lookups = []
        for res in self.res:
            lookup = {
                str(name): int(i) for name, i in zip(res.atoms.names, res.atoms.indices)
            }
            if len(lookup) != len(res.atoms):
                raise ValueError("Duplicate atom name")
            self.lookups.append(lookup)
        self.protein_mapping = {
            "protein_atom_indices": self.protein.indices,
            "protein_subunits": self.protein.molnums,
            "protein_resids": self.original_resid[self.protein.indices],
            "protein_resnames": self.protein.resnames,
            "protein_atom_names": self.protein.names,
        }
        self.chem = self.protein_templates(np.arange(self.nprotein))[0]
        dt = json.loads(
            (DEFS / "charmm36_dna_hbond_v1/dna_donor_acceptor.json").read_text()
        )["templates"]
        donors = []
        hydrogens = []
        acceptors = []
        self.termini = []
        for node in self.dna_nodes:
            name = str(self.resnames[node])
            lookup = self.lookups[node]
            t = dt[name]
            ds = {k: list(v) for k, v in t["donors"].items()}
            acs = list(t["acceptors"])
            if "H5T" in lookup:
                if {"P", "O1P", "O2P"} & lookup.keys():
                    raise ValueError("Unsupported 5-prime terminus")
                ds["O5'"] = ["H5T"]
                acs = [x for x in acs if x not in ("O1P", "O2P")]
                self.termini.append([int(node), "5TER"])
            if "H3T" in lookup:
                ds["O3'"] = ["H3T"]
                self.termini.append([int(node), "3TER"])
            for atom, hs in ds.items():
                for h in hs:
                    donors.append(lookup[atom])
                    hydrogens.append(lookup[h])
            acceptors.extend(lookup[x] for x in acs)
        self.dd, self.dh, self.da = map(
            lambda x: np.array(x, dtype=np.int32), (donors, hydrogens, acceptors)
        )
        rt = json.loads(
            (DEFS / "charmm36_dna_aromatic_v1/ring_templates.json").read_text()
        )["templates"]
        self.arom = self.make_rings(np.arange(self.n), rt)
        bonds = self.bio.bonds.indices
        bonds = bonds[(bonds < len(self.bio)).all(axis=1)]
        self.bonds = bonds
        bondkeys = set(
            map(
                int,
                np.minimum(bonds[:, 0], bonds[:, 1]).astype(np.int64) * len(self.bio)
                + np.maximum(bonds[:, 0], bonds[:, 1]),
            )
        )
        a = self.chem.arrays
        for ds, hs in [(self.dd, self.dh), (a["donor_atom"], a["hydrogen_atom"])]:
            keys = np.minimum(ds, hs).astype(np.int64) * len(self.bio) + np.maximum(
                ds, hs
            )
            if not set(map(int, keys)) <= bondkeys:
                raise ValueError("Template donor/hydrogen not bonded in topology")
        for node in np.flatnonzero(self.resnames == "GLUP"):
            if {"H1", "H2", "H3", "OT1", "OT2"} & self.lookups[node].keys():
                raise ValueError("Terminal GLUP not validated")
            if not np.isclose(self.res[node].atoms.charges.sum(), 0, atol=1e-5):
                raise ValueError("GLUP charge mismatch")
        # Ring membership/connectivity checks independent of fitting geometry.
        ar = self.arom.arrays
        for ids, size, node in zip(
            ar["ring_atom_indices"], ar["ring_size"], ar["ring_node"]
        ):
            ids = list(map(int, ids[:size]))
            induced = [
                (i, j)
                for i in ids
                for j in ids
                if i < j and i * len(self.bio) + j in bondkeys
            ]
            reached = {ids[0]}
            while True:
                extended = (
                    reached
                    | {b for a, b in induced if a in reached}
                    | {a for a, b in induced if b in reached}
                )
                if extended == reached:
                    break
                reached = extended
            rank = len(induced) - size + 1
            if reached != set(ids) or rank != (
                2 if self.resnames[node] in ("DA", "DG", "TRP") else 1
            ):
                raise ValueError("Invalid ring connectivity")

        self.salt_definition = json.loads(
            (DEFS / "charmm36_dna_salt_v1/definition.json").read_text()
        )
        self.salt_negative, self.salt_positive, self.phosphate_audit = (
            build_salt_templates(self, self.salt_definition)
        )

    def salt_bridge(self, xyz, general_keys):
        return salt_contacts(
            xyz,
            self.salt_negative,
            self.salt_positive,
            self.atom_node,
            self.n,
            general_keys,
            self.salt_definition["cutoff_A"],
        )

    def protein_templates(self, nodes):
        top = SimpleNamespace(
            subunit_ids=self.molecule[nodes],
            residue_ids=self.resid[nodes],
            residue_names=self.resnames[nodes],
        )
        return build_templates(self.protein_mapping, top), build_aromatic_templates(
            self.protein_mapping, top
        )

    def make_rings(self, nodes, dna_templates):
        rows = []
        rnodes = []
        rnames = []
        cations = []
        cnodes = []
        for node in nodes:
            name = str(self.resnames[node])
            lookup = self.lookups[node]
            required = dna_templates.get(name, RINGS.get(name))
            if required:
                ids = [lookup[x] for x in required]
                if len(set(ids)) != len(ids):
                    raise ValueError("Repeated ring atom")
                rows.append(ids)
                rnodes.append(node)
                rnames.append(name)
            if name in ("ARG", "LYS"):
                cations.append(lookup["CZ" if name == "ARG" else "NZ"])
                cnodes.append(node)
        return AromaticTemplates(
            {
                "ring_atom_indices": np.array(
                    [x + [-1] * (9 - len(x)) for x in rows], dtype=np.int32
                ),
                "ring_size": np.array(list(map(len, rows)), dtype=np.int32),
                "ring_node": np.array(rnodes, dtype=np.int32),
                "ring_name": np.array(rnames),
                "cation_atom": np.array(cations, dtype=np.int32),
                "cation_node": np.array(cnodes, dtype=np.int32),
            },
            self.resid,
            self.molecule,
        )

    def check_coordinates(self, xyz, box):
        delta = xyz[self.bonds[:, 0]] - xyz[self.bonds[:, 1]]
        length = np.linalg.norm(delta, axis=1)
        if not np.isfinite(xyz).all() or length.max() > 3.0:
            raise ValueError(
                "Broken/incomplete biomolecule coordinates: supply whole unwrapped complex"
            )
        if not np.allclose(box[3:], 90):
            raise ValueError(
                "Reference validation currently supports orthorhombic boxes only"
            )
        return float(length.max())

    def general(self, xyz, box=None):
        """Find candidate node pairs using minimum heavy-atom distances in angstroms."""
        periodic = box is not None
        p = xyz[self.pheavy]
        d = xyz[self.dheavy]
        tree = cKDTree(p % box if periodic else p, boxsize=box)
        keys = []
        distances = []
        for start in range(0, len(d), 1024):
            ids = self.dheavy[start : start + 1024]
            lists = tree.query_ball_point(xyz[ids] % box if periodic else xyz[ids], 8.0)
            left = np.repeat(ids, [len(x) for x in lists])
            right = self.pheavy[np.array([j for v in lists for j in v], dtype=int)]
            if not len(left):
                continue
            delta = xyz[left] - xyz[right]
            if periodic:
                delta -= box * np.rint(delta / box)
            distance = np.linalg.norm(delta, axis=1)
            valid = distance <= 8.0
            keys.append(
                self.atom_node[left[valid]].astype(np.int64) * self.n
                + self.atom_node[right[valid]]
            )
            distances.append(distance[valid])
        k = np.concatenate(keys) if keys else np.array([], dtype=np.int64)
        ds = np.concatenate(distances) if distances else np.array([])
        return aggregate(k // self.n, k % self.n, ds, self.n)

    def hbond(self, xyz, general_keys):
        """Test both donor directions and aggregate contacts by DNA and protein node."""
        parts = []
        for ds, hs, acs, dna_donor in [
            (self.dd, self.dh, self.chem.arrays["acceptor_atom"], True),
            (
                self.chem.arrays["donor_atom"],
                self.chem.arrays["hydrogen_atom"],
                self.da,
                False,
            ),
        ]:
            lists = cKDTree(xyz[acs]).query_ball_point(xyz[ds], 3.0)
            rows = np.repeat(np.arange(len(ds)), [len(v) for v in lists])
            cols = np.array([x for v in lists for x in v], dtype=int)
            d, h, a = ds[rows], hs[rows], acs[cols]
            i, j = (
                self.atom_node[d if dna_donor else a],
                self.atom_node[a if dna_donor else d],
            )
            gate = np.isin(i.astype(np.int64) * self.n + j, general_keys)
            d, h, a, i, j = d[gate], h[gate], a[gate], i[gate], j[gate]
            dh, ah = xyz[d] - xyz[h], xyz[a] - xyz[h]
            denom = np.linalg.norm(dh, axis=1) * np.linalg.norm(ah, axis=1)
            if (denom <= 0).any():
                raise ValueError("Degenerate hydrogen bond angle")
            angle = np.degrees(
                np.arccos(np.clip(np.einsum("ij,ij->i", dh, ah) / denom, -1, 1))
            )
            distance = np.linalg.norm(xyz[d] - xyz[a], axis=1)
            good = (angle >= 120) & (distance <= 3.0)
            parts.append((i[good], j[good], distance[good], angle[good]))
        merged = [np.concatenate([p[k] for p in parts]) for k in range(4)]
        return aggregate(*merged[:3], self.n, max_angle=merged[3])

    def aromatic(self, xyz, general_keys):
        a = self.arom.arrays
        centers, normals = ring_geometry(xyz, self.arom)
        dn = np.flatnonzero(a["ring_node"] >= self.nprotein)
        pn = np.flatnonzero(a["ring_node"] < self.nprotein)
        rg2 = np.array(
            [
                np.mean(np.sum((xyz[ids[:size]] - centers[k]) ** 2, axis=1))
                for k, (ids, size) in enumerate(
                    zip(a["ring_atom_indices"], a["ring_size"])
                )
            ]
        )
        bound_cat = np.sqrt((7.0 + 1e-12) ** 2 + rg2[dn].max())
        bound_pi = np.sqrt((6.0 + 1e-12) ** 2 + rg2[dn].max() + rg2[pn].max())
        if max(bound_cat, bound_pi) > 8.0:
            raise ValueError(
                "General coverage certificate failed; independent search/review required"
            )
        lists = cKDTree(centers[pn]).query_ball_point(centers[dn], 6.0 + 1e-12)
        left = dn[np.repeat(np.arange(len(dn)), [len(v) for v in lists])]
        right = pn[np.array([j for v in lists for j in v], dtype=int)]
        i, j = a["ring_node"][left], a["ring_node"][right]
        gate = np.isin(i.astype(np.int64) * self.n + j, general_keys)
        left, right, i, j = left[gate], right[gate], i[gate], j[gate]
        delta = centers[right] - centers[left]
        distance = np.linalg.norm(delta, axis=1)
        good = (distance > 0) & (distance <= 6.0 + 1e-12)
        left, right, i, j, delta, distance = (
            left[good],
            right[good],
            i[good],
            j[good],
            delta[good],
            distance[good],
        )
        normal = acute_angles(normals[left], normals[right])
        ai = acute_angles(normals[left], delta)
        aj = acute_angles(normals[right], delta)
        pi = dict(
            node_i=i,
            node_j=j,
            distance=distance,
            normal_angle=normal,
            approach_i=ai,
            approach_j=aj,
            orientation=orientation_codes(normal, ai, aj),
        )
        cp = xyz[a["cation_atom"]]
        lists = cKDTree(centers[dn]).query_ball_point(cp, 7.0 + 1e-12)
        ci = np.repeat(np.arange(len(cp)), [len(v) for v in lists])
        ri = dn[np.array([j for v in lists for j in v], dtype=int)]
        i, j = a["ring_node"][ri], a["cation_node"][ci]
        gate = np.isin(i.astype(np.int64) * self.n + j, general_keys)
        ci, ri, i, j = ci[gate], ri[gate], i[gate], j[gate]
        delta = cp[ci] - centers[ri]
        distance = np.linalg.norm(delta, axis=1)
        good = (distance > 0) & (distance <= 7.0 + 1e-12)
        ci, ri, i, j, delta, distance = (
            ci[good],
            ri[good],
            i[good],
            j[good],
            delta[good],
            distance[good],
        )
        angle = acute_angles(normals[ri], delta)
        good = angle <= 60.0 + 1e-12
        i, j, delta, distance, angle, ri = (
            i[good],
            j[good],
            delta[good],
            distance[good],
            angle[good],
            ri[good],
        )
        vertical = np.abs(np.einsum("ij,ij->i", delta, normals[ri]))
        lateral = np.sqrt(np.maximum(distance**2 - vertical**2, 0))
        cat = dict(
            node_i=i,
            node_j=j,
            distance=distance,
            approach_angle=angle,
            vertical_displacement=vertical,
            lateral_displacement=lateral,
        )
        return (
            pi,
            cat,
            {
                "pi_pi_nearest_atom_bound_A": float(bound_pi),
                "cation_pi_nearest_atom_bound_A": float(bound_cat),
            },
        )

    def node_arrays(self):
        return dict(
            node_id=np.arange(self.n, dtype=np.int32),
            resid=self.resid,
            resname=self.resnames.astype("U5"),
            molecule_id=self.molecule,
            species=np.array(
                ["protein"] * self.nprotein + ["DNA"] * (self.n - self.nprotein)
            ),
            atom_node=self.atom_node,
            atom_name=self.bio.names.astype("U5"),
            element=self.bio.elements.astype("U2"),
            mass=self.masses.astype(np.float32),
            atom_index=self.bio.indices.astype(np.int32),
        )


def summarize(out, layer, nframes, nnode, candidates):
    """Combine frame edges into a window union with half-open contact runs."""
    frame_keys = []
    distance_min = {}
    for f in range(nframes):
        with np.load(out / "frames" / f"{f:06d}" / (layer + ".npz")) as a:
            keys = edge_keys(a, nnode)
            frame_keys.append(keys)
            for k, d in zip(keys, a["distance"]):
                distance_min[int(k)] = min(
                    float(d), distance_min.get(int(k), float("inf"))
                )
    union = np.array(sorted(distance_min), dtype=np.int64)
    lookup = {int(k): i for i, k in enumerate(union)}
    counts = np.zeros(len(union), dtype=np.int32)
    active = {}
    runs = []
    for f, keys in enumerate(frame_keys):
        present = {lookup[int(k)] for k in keys}
        for idx in list(active):
            if idx not in present:
                runs.append((idx, active.pop(idx), f))
        for idx in present:
            counts[idx] += 1
            if idx not in active:
                active[idx] = f
    for idx, start in active.items():
        runs.append((idx, start, nframes))
    runs = np.array(sorted(runs), dtype=np.int32).reshape(-1, 3)
    nodes = np.unique(np.r_[union // nnode, union % nnode]).astype(np.int32)
    removed = np.setdiff1d(candidates, nodes).astype(np.int32)
    target = out / "graphs" / layer
    target.mkdir(parents=True)
    np.savez_compressed(
        target / "graph.npz",
        node_i=(union // nnode).astype(np.int32),
        node_j=(union % nnode).astype(np.int32),
        occupancy=counts / nframes,
        contact_frame_count=counts,
        min_distance_A=np.array(
            [distance_min[int(k)] for k in union], dtype=np.float32
        ),
        run_edge_index=runs[:, 0],
        run_start_frame=runs[:, 1],
        run_stop_frame_exclusive=runs[:, 2],
        active_node_ids=nodes,
    )
    with (target / "removed_residues.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["node_id", "reason"])
        w.writerows((int(x), "zero_degree_entire_window_this_layer") for x in removed)
    write_json(
        target / "metadata.json",
        {
            "layer": layer,
            "frames_denominator": nframes,
            "edges": len(union),
            "active_nodes": len(nodes),
            "removed_protein_residues": len(removed),
            "directed": False,
            "continuity": "Strict runs of selected frame ordinals, stop exclusive; physical duration not assigned",
            "zero_degree_nucleotide_policy": "Full nucleotide catalog retained in topology; graph endpoint list contains active nodes only; no final visualization policy imposed",
        },
    )
    return {
        "edges": len(union),
        "active_nodes": len(nodes),
        "removed_residues": len(removed),
        "segments": len(runs),
    }


def run(args):
    """Build cross-molecule layers first, then use their general-contact protein union."""
    start = time.perf_counter()
    out = Path(args.output).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory must be new or empty")
    out.mkdir(parents=True, exist_ok=True)
    (out / "frames").mkdir()
    (out / "topology").mkdir()
    inputs = [Path(args.topology).resolve(), Path(args.structure).resolve()]
    if args.trajectory:
        inputs.append(Path(args.trajectory).resolve())
    hashes = {str(p): sha(p) for p in inputs}
    definitions = {
        str(p.relative_to(ROOT)): sha(p) for p in DEFS.rglob("*") if p.is_file()
    }
    system = System(
        args.topology, args.structure, args.protein_selection, args.dna_selection
    )
    if args.trajectory:
        if Path(args.trajectory).suffix.lower() != ".xtc":
            raise ValueError("Trajectory adapter currently supports XTC only")
        system.u.load_new(args.trajectory, format=ReadOnlyXTCReader)
    if args.frames == "last":
        indices = [len(system.u.trajectory) - 1]
    else:
        bits = [int(x) if x else None for x in args.frames.split(":")]
        indices = (
            list(range(len(system.u.trajectory)))[slice(*bits)]
            if ":" in args.frames
            else [int(args.frames)]
        )
    if not indices or any(j <= i for i, j in zip(indices, indices[1:])):
        raise ValueError("Select increasing frames")
    np.savez_compressed(out / "topology/nodes.npz", **system.node_arrays())
    write_json(
        out / "topology/metadata.json",
        {
            "nodes": system.n,
            "protein_nodes": system.nprotein,
            "nucleotide_nodes": len(system.dna_nodes),
            "molecule_id": "Topology molnum, zero based; preserve explicit mapping for VP display",
            "atom_index": "Global zero-based TPR index",
            "resid": "Original GRO residue number",
            "termini": system.termini,
            "GLUP_included": int(np.count_nonzero(system.resnames == "GLUP")),
        },
    )
    write_json(out / "topology/phosphate_audit.json", system.phosphate_audit)
    rows = []
    candidate_set = set()
    nucleotide_set = set()
    cross_start = time.perf_counter()
    for ordinal, frame in enumerate(indices):
        ts = system.u.trajectory[frame]
        xyz = system.bio.positions.astype(float)
        box = np.asarray(ts.dimensions, dtype=float)
        clock = float(ts.time) if args.frame_time_ps is None else args.frame_time_ps
        if args.frame_time_ps is not None and len(indices) != 1:
            raise ValueError("Manual time only permitted for one frame")
        if rows and clock <= rows[-1]["time_ps"]:
            raise ValueError("Non-increasing time stamps")
        maxbond = system.check_coordinates(xyz, box)
        folder = out / "frames" / f"{ordinal:06d}"
        folder.mkdir()
        gen = system.general(xyz)
        gkeys = edge_keys(gen, system.n)
        # Diagnostic comparison, never silently move the supplied complex.
        periodic = system.general(xyz, box[:3])
        different = len(set(gkeys) ^ set(edge_keys(periodic, system.n)))
        if different:
            raise ValueError(
                f"Direct/MIC general edges differ ({different}); inspect relative molecular images before proceeding"
            )
        hb = system.hbond(xyz, gkeys)
        pi, cat, bounds = system.aromatic(xyz, gkeys)
        salt = system.salt_bridge(xyz, gkeys)
        for name, edges in zip(CROSS_LAYERS, [gen, hb, pi, cat, salt]):
            save_edges(folder / (name + ".npz"), edges)
        candidate_set.update(map(int, gen["node_j"]))
        nucleotide_set.update(map(int, gen["node_i"]))
        rows.append(
            {
                "ordinal": ordinal,
                "source_frame": frame,
                "time_ps": clock,
                "box_A": box.tolist(),
                "max_bond_A": maxbond,
                "direct_MIC_general_difference": different,
                "coverage": bounds,
                "np_counts": {
                    k: len(e["node_i"])
                    for k, e in zip(CROSS_LAYERS, [gen, hb, pi, cat, salt])
                },
            }
        )
        print(f'cross frame {ordinal}: {rows[-1]["np_counts"]}', flush=True)
    if len(rows) > 2 and not np.allclose(
        np.diff([r["time_ps"] for r in rows]),
        rows[1]["time_ps"] - rows[0]["time_ps"],
        rtol=1e-6,
        atol=1e-6,
    ):
        raise ValueError(
            "Selected frames are not uniformly spaced; missing-frame policy is not defined"
        )
    cross_seconds = time.perf_counter() - cross_start
    candidates = np.array(sorted(candidate_set), dtype=np.int32)
    np.save(out / "topology/protein_candidate_nodes.npy", candidates)
    display_nodes = np.array(sorted(candidate_set | nucleotide_set), dtype=np.int32)
    np.save(out / "topology/display_node_ids.npy", display_nodes)
    pp_start = time.perf_counter()
    chem, arom = system.protein_templates(candidates)
    ca = np.array([system.lookups[x]["CA"] for x in candidates], dtype=np.int32)
    for ordinal, frame in enumerate(indices):
        system.u.trajectory[frame]
        xyz = system.bio.positions.astype(float)
        com = (
            np.add.reduceat(xyz * system.masses[:, None], system.starts, axis=0)
            / system.mass_per_node[:, None]
        )
        np.savez_compressed(
            out / "frames" / f"{ordinal:06d}" / "node_com.npz",
            com_A=com[display_nodes].astype(np.float32),
        )
        caedges = compute_ca_contacts(
            xyz[ca], system.resid[candidates], system.molecule[candidates]
        ).as_arrays()
        ch = compute_chemical_contacts(xyz, chem, layers=("hbond", "salt_sidechain"))
        ar = compute_aromatic_contacts(xyz, arom, layers=("pi_pi", "cation_pi"))
        values = [
            caedges,
            ch["hbond"],
            ch["salt_sidechain"],
            ar["pi_pi"],
            ar["cation_pi"],
        ]
        for name, edges in zip(PROTEIN_LAYERS, values):
            edges = dict(edges)
            edges["node_i"] = candidates[edges["node_i"]]
            edges["node_j"] = candidates[edges["node_j"]]
            save_edges(out / "frames" / f"{ordinal:06d}" / (name + ".npz"), edges)
        rows[ordinal]["pp_counts"] = {
            k: len(e["node_i"]) for k, e in zip(PROTEIN_LAYERS, values)
        }
        print(f'protein frame {ordinal}: {rows[ordinal]["pp_counts"]}', flush=True)
    pp_seconds = time.perf_counter() - pp_start
    counts = {
        layer: summarize(out, layer, len(indices), system.n, candidates)
        for layer in LAYERS
    }
    write_json(out / "frames.json", rows)
    if any(sha(Path(p)) != h for p, h in hashes.items()):
        raise ValueError("Input changed during run")
    write_json(
        out / "run.json",
        {
            "status": "PASS",
            "project": "RIN-framework-genome",
            "inputs_sha256": hashes,
            "definitions_sha256": definitions,
            "source_code_sha256": {
                p.name: sha(p) for p in Path(__file__).parent.glob("*.py")
            },
            "arguments": vars(args),
            "frame_count": len(indices),
            "protein_candidate_nodes": len(candidates),
            "graphs": counts,
            "timing_seconds": {
                "total": time.perf_counter() - start,
                "cross_species_pass": cross_seconds,
                "protein_pass": pp_seconds,
            },
            "input_hashes_unchanged": True,
            "coordinate_policy": "Direct supplied whole-complex coordinates; MIC diagnostic must agree",
            "summary_scope": "Construction outputs only; no centrality/community/plotting analysis",
            "continuity_schema_status": "Raw selected-frame runs, not a decision on physical duration or final aggregate metrics",
        },
    )
    write_json(
        out / "files.json",
        [
            {
                "path": str(p.relative_to(out)),
                "bytes": p.stat().st_size,
                "sha256": sha(p),
            }
            for p in sorted(out.rglob("*"))
            if p.is_file()
        ],
    )
    print("PASS", out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--topology", required=True)
    p.add_argument("--structure", required=True)
    p.add_argument("--trajectory")
    p.add_argument(
        "--frames",
        default="last",
        help="last, index or start:stop:step (stop exclusive)",
    )
    p.add_argument(
        "--frame-time-ps",
        type=float,
        help="Timestamp override for a final GRO snapshot",
    )
    p.add_argument("--protein-selection", default="moltype Protein_chain_A")
    p.add_argument("--dna-selection", default="moltype DNA_chain_A")
    p.add_argument("--output", required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
