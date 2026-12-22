# Genome–protein interface networks

This optional workflow builds residue interaction networks from a protein–DNA complex. The [notebook](../tutorial/Genome_Protein_Interface_RIN.ipynb) walks through input selection, construction and verification of the ten graph files. The [construction specification](docs/construction_spec_en.md) explains the atom templates and geometric criteria.

## Install

Run from the repository root. Python 3.12 is the tested interpreter. The original protein workflow keeps its own dependencies.

```bash
python3.12 -m venv .venv-genome
source .venv-genome/bin/activate
python -m pip install -r requirements-genome.txt
python -m unittest discover -s genome/tests -p 'test_*.py' -v
./genome/run.sh --help
```

The Bash launcher uses the active Python interpreter. Set `RIN_PYTHON` to an executable path to override it. To launch the tutorial in this environment, install the notebook dependencies too.

```bash
python -m pip install -r requirements-notebook.txt
python -m jupyter lab tutorial/Genome_Protein_Interface_RIN.ipynb
```

## Build from local data

[Download the three-frame AAV8 example (185 MB)](https://github.com/LeqianTanTim/RIN-framework-genome/releases/download/genome-tutorial-v1/aav8-genome-3frames.zip) and extract it directly into `local/inputs/` at the repository root. The folder should contain `input.tpr`, `run.gro` and `run.xtc`. You can also supply your own matching files.

Archive SHA-256 is `134f74d83074141a370d9ccff6c779b736d760247d6c4c1410bc18e5030d857b`.

Supply a TPR, a GRO with identical atom order and names, and optionally an XTC in the same atom order. The command below selects indices 0, 50 and 100 from a 101-frame XTC. For a three-frame XTC, use `--frames 0:3:1`. The notebook selects the three frames automatically. Check the timestamps in `frames.json` to establish the actual interval.

```bash
./genome/run.sh \
  --topology /path/to/input.tpr \
  --structure /path/to/run.gro \
  --trajectory /path/to/run.xtc \
  --frames 0:101:50 \
  --output local/genome-example
```

Use a new or empty output directory. Omit the trajectory and use `--frames last` for a single GRO snapshot. The default frame selection is `last`. A snapshot can take an explicit timestamp with `--frame-time-ps`.

The adapter expects a contiguous prefix of protein atoms followed by canonical DNA, with the supported CHARMM atom names, bonds, explicit hydrogens and phosphate states. Default selections are `moltype Protein_chain_A` and `moltype DNA_chain_A`. Keep the entire complex intact in consistent periodic images in an orthorhombic box. The program checks direct against minimum-image general contacts and stops on disagreement. There is no automatic unwrapping.

## Read the results

First, the program builds five nucleotide–residue layers for each frame. General heavy-atom contacts define candidate pairs for hydrogen bonds, π–π, cation–π and salt bridges. Second, it evaluates five protein layers on the union of general-contact protein nodes over the entire window. These comprise CA, hydrogen bonds, side-chain salt bridges, π–π and cation–π.

Check for `status: PASS` in `run.json` and a completed `files.json`. Inspect `topology/nodes.npz` for node identities, `frames/<ordinal>/<layer>.npz` for per-frame edges and `graphs/<layer>/graph.npz` for window unions. Each cross-layer edge stores the DNA node in `node_i` and the protein node in `node_j`. Each index references the node catalog. A residue number alone may identify multiple physical copies.

Occupancy uses all selected frames. Consecutive runs use half-open intervals of selected frame ordinals. Window edges can occur at different times. A one-frame occupancy supplies no lifetime information. Generated coordinates, inputs and graph outputs stay local.
