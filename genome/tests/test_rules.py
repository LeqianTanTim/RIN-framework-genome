import sys, tempfile, unittest, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rin_framework.genome import strict_runs, summarize, save_edges
from rin_framework.chemical import build_templates, compute_chemical_contacts
from rin_framework.contacts import compute_ca_contacts


class Rules(unittest.TestCase):
    def test_strict_continuity_and_all_frame_denominator(self):
        starts, stops = strict_runs([1, 1, 1, 0, 1, 1, 0, 0, 1, 1])
        np.testing.assert_array_equal(starts, [0, 4, 8])
        np.testing.assert_array_equal(stops, [3, 6, 10])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for f, present in enumerate([False, True, False, True]):
                folder = p / "frames" / f"{f:06d}"
                folder.mkdir(parents=True)
                save_edges(
                    folder / "np_general.npz",
                    {
                        "node_i": np.array([3] if present else [], dtype=int),
                        "node_j": np.array([1] if present else [], dtype=int),
                        "distance": np.array([2.0] if present else []),
                    },
                )
            result = summarize(p, "np_general", 4, 5, np.array([0, 1]))
            with np.load(p / "graphs/np_general/graph.npz") as a:
                self.assertEqual(a["occupancy"][0], 0.5)
                np.testing.assert_array_equal(a["run_start_frame"], [1, 3])
                np.testing.assert_array_equal(a["run_stop_frame_exclusive"], [2, 4])
            self.assertEqual(result["removed_residues"], 1)

    def test_glup_donor_acceptors_not_salt_negative(self):
        names = np.array(["N", "HN", "O", "OE1", "OE2", "HE2"])
        protein = {
            "protein_atom_indices": np.arange(6),
            "protein_subunits": np.zeros(6, dtype=int),
            "protein_resids": np.full(6, 567),
            "protein_resnames": np.full(6, "GLUP"),
            "protein_atom_names": names,
        }
        topology = SimpleNamespace(
            subunit_ids=np.array([0]),
            residue_ids=np.array([567]),
            residue_names=np.array(["GLUP"]),
        )
        a = build_templates(protein, topology).arrays
        self.assertEqual(
            set(zip(a["donor_atom"], a["hydrogen_atom"])), {(0, 1), (4, 5)}
        )
        self.assertEqual(set(a["acceptor_atom"]), {2, 3, 4})
        self.assertEqual(len(a["negative_atom"]), 0)
        protein["protein_atom_names"] = np.array(
            ["N", "HN", "O", "OE1", "OE2", "WRONG"]
        )
        with self.assertRaises(ValueError):
            build_templates(protein, topology)

    def test_same_vp_exclusion_and_cross_vp_identity(self):
        result = compute_ca_contacts(
            np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]),
            np.array([220, 223, 224, 220]),
            np.array([0, 0, 0, 1]),
        )
        edges = set(zip(result.node_i, result.node_j))
        self.assertNotIn((0, 1), edges)
        self.assertIn((0, 2), edges)
        self.assertIn((0, 3), edges)


# Nucleotide–residue phosphate salt-bridge rules.
from rin_framework.genome import classify_phosphate, salt_contacts
from rin_framework.genome import DEFS

T = json.loads((DEFS / "charmm36_dna_salt_v1/definition.json").read_text())["templates"]


class SaltRules(unittest.TestCase):
    def fixture(self):
        names = np.array(["P", "O1P", "O2P", "O5'", "C5'", "O3'"])
        elements = np.array(["P", "O", "O", "O", "C", "O"])
        types = np.array(["P2", "ON3", "ON3", "ON2", "CN8B", "ON2"])
        charges = np.array([1.5, -0.78, -0.78, -0.57, -0.08, -0.57])
        b = {0: {1, 2, 3, 5}, 1: {0}, 2: {0}, 3: {0, 4}}
        return (
            {name: i for i, name in enumerate(names[:5])},
            names,
            elements,
            types,
            charges,
            b,
        )

    def test_four_bases_and_no_position_dependency(self):
        for name in T:
            self.assertEqual(classify_phosphate(*self.fixture(), T[name])[0], [1, 2])

    def test_partial_phosphate_rejected(self):
        f = list(self.fixture())
        del f[0]["O2P"]
        with self.assertRaises(ValueError):
            classify_phosphate(*f, T["DA"])

    def test_unknown_name_not_silently_skipped(self):
        f = list(self.fixture())
        f[0] = {"PX": 0, "O5'": 3, "C5'": 4}
        with self.assertRaises(ValueError):
            classify_phosphate(*f, T["DC"])

    def test_bad_connectivity_and_protonated_oxygen_rejected(self):
        for atom in [0, 1]:
            f = list(self.fixture())
            f[5][atom].add(4)
            with self.assertRaises(ValueError):
                classify_phosphate(*f, T["DT"])

    def test_charge_mismatch_rejected(self):
        f = list(self.fixture())
        f[4][1] = -0.1
        with self.assertRaises(ValueError):
            classify_phosphate(*f, T["DG"])

    def test_verified_hydroxyl_only(self):
        names = np.array(["O5'", "H5T", "C5'"])
        f = (
            {x: i for i, x in enumerate(names)},
            names,
            np.array(["O", "H", "C"]),
            np.array(["ON5", "HN5", "CN8B"]),
            np.array([-0.66, 0.43, 0.05]),
            {0: {1, 2}, 1: {0}},
        )
        self.assertEqual(classify_phosphate(*f, T["DG"])[0], [])
        f[5][0] = {2}
        with self.assertRaises(ValueError):
            classify_phosphate(*f, T["DG"])

    def test_inclusive_cutoff_gate_and_atom_aggregation(self):
        xyz = np.array([[0.0, 0, 0], [0, 0, 0], [6, 0, 0], [6.000001, 0, 0], [5, 0, 0]])
        nodes = np.array([9, 9, 1, 2, 1])
        g = np.array([91, 92])
        r = salt_contacts(xyz, np.array([0, 1]), np.array([2, 3, 4]), nodes, 10, g)
        np.testing.assert_array_equal(r["node_i"], [9])
        np.testing.assert_array_equal(r["node_j"], [1])
        np.testing.assert_array_equal(r["distance"], [5.0])
        r = salt_contacts(xyz, np.array([0]), np.array([2, 3]), nodes, 10, g)
        np.testing.assert_array_equal(r["distance"], [6.0])
        self.assertEqual(
            len(
                salt_contacts(
                    xyz, np.array([0]), np.array([2]), nodes, 10, np.array([], int)
                )["node_i"]
            ),
            0,
        )


if __name__ == "__main__":
    unittest.main()
