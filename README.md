# RIN-framework

Build residue interaction networks from a matching GRO topology and DCD trajectory.
The analysis code is version **0.19.0**. Each node is a physical
`(subunit_id, residue_id)` pair; different copies of the same residue remain distinct.

- **Trajectory analysis:** [RIN_Workflow.ipynb](notebooks/RIN_Workflow.ipynb) runs topology
  preparation, CA contacts, occupancy, residue statistics, betweenness, edge tables
  and PyMOL export. Five chemistry-specific layers are optional.
- **Single-structure tutorial:** [Protein_Network_Analysis_AAV8.ipynb](tutorial/Protein_Network_Analysis_AAV8.ipynb)
  contains [Jonathan Zajac's examples](https://github.com/Jonathan-Zajac/Tutorial-RIN)
  and an AAV8 snapshot. This notebook can download its example data automatically.
  Its minimum-heavy-atom `<6 Å` definition is separate from the trajectory workflow's
  CA `≤8 Å` definition. Tutorial provenance remains in [manifest.json](tutorial/manifest.json).

## Optional genome–protein interface workflow

For canonical DNA and protein complexes, see the [genome workflow](genome/README.md)
and [Jupyter tutorial](tutorial/Genome_Protein_Interface_RIN.ipynb). This optional
workflow uses MDAnalysis with TPR/GRO and optional XTC inputs. Install
`requirements-genome.txt` for this workflow. The GRO/DCD instructions below
apply to the original protein workflow.

## Included analysis

| Task | Entry points |
|---|---|
| Validate GRO/DCD and build topology | `src/prepare_topology.py` |
| CA contacts: CPU or CUDA | `src/ca_trajectory.py`, `src/ca_contacts.py` |
| Contact occupancy | `src/ca_occupancy.py`, `src/chemical_occupancy.py` |
| Residue degree and strength | `src/residue_statistics.py` |
| Occupancy-weighted betweenness: CPU | `src/residue_betweenness.py` |
| Residue-pair CSV tables | `src/ca_edges.py`, `src/chemical_edges.py` |
| Hydrogen bonds and salt bridges: CPU | `src/chemical_trajectory.py` |
| Aromatic contacts: CPU | `src/aromatic_trajectory.py` |
| PyMOL bundles | `src/ca_pymol.py`, `src/chemical_pymol.py` |
| VP interface matrix and lower-triangle overview | `src/ca_interface_matrix.py`, `src/ca_vp_overview.py` |
| Optional browser view | `src/ca_residue_view.py`, `rin_framework.notebook_view.network_view` |

The source and the workflow are separate from inputs and generated results.
This release adds analysis code, dependencies and a plotting style. It does not
include raw MD trajectories, production results, development tests or benchmarks.
The previously published tutorial example files remain available.

## Setup

Run commands from the cloned repository root. The scripts run directly from
`src/`; no editable package installation is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/prepare_topology.py --help
```

The validated CPU environment uses Python 3.12.3, NumPy 2.5.0, SciPy 1.18.0,
Matplotlib 3.11.1 and NetworkX 3.3. The dependency file lists packages rather than
locking platform-specific builds. Use Python 3.12 for the documented environment.
MDAnalysis and pandas are not required by the trajectory analysis code.

### Notebook environment setup

```bash
python -m pip install -r requirements-notebook.txt
python -m ipykernel install --user --name rin-framework --display-name "Python (RIN)"
jupyter lab notebooks/RIN_Workflow.ipynb
```

Choose **Python (RIN)**. Set `GRO`, `DCD`, `DT_NS` and `RESIDUE_RANGE` in Section 1,
then run the cells in order with a new `RUN_NAME`. The default is CPU and up to
100 sampled frames; chemical layers are disabled by default. Outputs go to
`local/notebook_runs/`, which Git ignores. With SSH, paths refer to the server.

CUDA is optional for CA contacts and requires an NVIDIA GPU, a compatible driver
and a working CuPy environment. Use `--backend cuda` with that environment's Python,
or set `CUDA_PYTHON` and `CA_BACKEND` in the notebook. The validated CUDA environment
uses NumPy 2.4.6, CuPy 14.2.0 and CUDA runtime 13.2. Chemical layers and betweenness
currently run on CPU. Install PyMOL separately on the computer used to view bundles;
PyMOL is not needed to calculate contacts or export a bundle.

The standalone **tutorial** additionally uses MDAnalysis, Plotly, ipywidgets,
py3Dmol, pandas and tqdm. Its interactive views need internet access for JavaScript
libraries. Neither notebook installs packages automatically.

## Input contract

Supply a GRO/DCD pair with the same atom count and ordering. The `gro_homomer`
profile supports one protein or contiguous identical protein copies, identified
by residue numbering restarting between copies. Every selected residue needs one
CA. Choose an inclusive residue range explicitly. Arbitrary heteromeric complexes,
ligands, PDB/mmCIF input and residue-number wraparound are not supported by this profile.

Coordinates must already keep the protein and relevant interfaces in consistent
periodic images. The calculations use Euclidean distances without a minimum-image
transform; the workflow does not unwrap or fit a trajectory. Specify saved-frame
spacing with `--dt-ns` and, when needed, `--time-origin-ns`. DCD headers are not used
to infer physical time. Frame indices are zero-based and refer to the supplied DCD.

## Command-line example

Replace the input paths, residue bounds and timing with those for your system.
These commands use three frames and a new output directory for a first run.
Each output directory must not already exist.

```bash
python src/prepare_topology.py \
  --topology-gro /path/to/topology.gro \
  --trajectory /path/to/trajectory.dcd \
  --profile gro_homomer --residue-range 204 738 \
  --branch my_protein --dt-ns 1.2 \
  --output-dir local/my_run/topology

python src/ca_trajectory.py \
  --trajectory /path/to/trajectory.dcd \
  --topology-cache local/my_run/topology/topology.npz \
  --branch my_protein --frames 0 1 2 --backend cpu --stage smoke \
  --output-dir local/my_run/ca/contacts

python src/ca_occupancy.py \
  --contacts-dir local/my_run/ca/contacts --branch my_protein \
  --output-dir local/my_run/ca/occupancy

python src/residue_statistics.py \
  --occupancy-dir local/my_run/ca/occupancy --branch my_protein \
  --output-dir local/my_run/ca/statistics

python src/residue_betweenness.py \
  --occupancy-dir local/my_run/ca/occupancy --branch my_protein \
  --sample-nodes 200 --seed 42 --output-dir local/my_run/ca/betweenness

python src/ca_edges.py \
  --occupancy-dir local/my_run/ca/occupancy --branch my_protein \
  --output-dir local/my_run/ca/edges

python src/ca_pymol.py \
  --occupancy-dir local/my_run/ca/occupancy \
  --topology-cache local/my_run/topology/topology.npz \
  --trajectory /path/to/trajectory.dcd --branch my_protein \
  --reference-frame 0 --style-rc plotting/matplotlibrc \
  --output-dir local/my_run/ca/pymol
```

In PyMOL, run the generated `load_rin.py`. The bundle is portable; transfer the
whole output folder when viewing it on another computer. Its edge occupancies
summarize all selected frames; the reference frame only positions the nodes.
Use a small evenly spaced sample after the initial run, then freeze the selection
and parameters before a separate production run. Do not overwrite earlier results.

## Selection and chemistry

Contact entry points support `--subunits`, `--residues`, `--residue-range`,
`--vp-residues VP:RESID,RESID` and `--contact-mode intra|inter|both`.
One selected VP defaults to `intra`; multiple VPs default to `both`.
For an interface, select the two VPs and `--contact-mode inter`.
Downstream selection can narrow an existing graph but cannot recover contacts
that were excluded upstream. Nodes retain their original VP/residue identities.

Run chemistry on the same topology and frame selection:

```bash
python src/chemical_trajectory.py \
  --trajectory /path/to/trajectory.dcd \
  --topology-cache local/my_run/topology/topology.npz \
  --branch my_protein --frames 0 1 2 --stage smoke \
  --layers hbond salt_sidechain salt_terminal pi_pi cation_pi \
  --output-dir local/my_run/chemical
```

For each layer, pass `local/my_run/chemical/<layer>/contacts` to
`chemical_occupancy.py`. Its occupancy folder then works with
`residue_statistics.py`, `residue_betweenness.py`, `chemical_edges.py` and
`chemical_pymol.py`. Run each layer separately downstream; weights are not fused.
The notebook contains the complete loops and commands.

| Layer | Frozen contact rule | Same-VP sequence exclusion |
|---|---|---|
| CA | CA distance ≤8 Å | Residue-ID gap ≤3 |
| Hydrogen bond | Donor–acceptor ≤3 Å and D–H–A angle ≥120°; explicit H required | Gap ≤3 |
| Sidechain / terminal salt bridge | Acidic O–basic N ≤6 Å; terminal events kept separate | Gap ≤3 |
| π–π | Ring-centroid distance ≤6 Å; orientation recorded without an angle gate | Same residue only |
| Cation–π | ARG CZ / LYS NZ to ring centroid ≤7 Å; acute normal angle ≤60° | Same residue only |

Cross-VP contacts are not excluded based on residue numbering. Chemistry requires
supported standard residue/atom names and the documented protonation state.
Termini are recognized from original H1/H2/H3 and OT1/OT2 atom names, not selection
boundaries. Aromatic templates use PHE/TYR/HIS/TRP, including a fused TRP ring.
See `src/rin_framework/layers.py` for complete machine-readable definitions.

**Experimental opt-in:** `arg_arg_trajectory.py` implements ARG CZ–CZ ≤5 Å
with same-VP sequence exclusion. It has synthetic and three-frame validation;
its sampled/full-window validation and downstream acceptance are unfinished.
It is not enabled by default or exposed in the standard notebook layer list.

## Statistics and interpretation

- **Occupancy:** contact frames divided by all selected frames, including empty frames.
- **Degree:** number of distinct neighbors observed at least once in the window.
- **Strength:** sum of incident occupancies, equal to mean instantaneous degree.
- **Betweenness:** undirected shortest paths with edge cost `1 / occupancy`,
  excluding endpoints and normalized over all selected nodes, including isolates.
  The default samples 200 source nodes with seed 42; `--exact` uses all sources.
  Sample identities and component coverage are saved. A zero estimate in a component
  with no sampled source is not evidence of an exact zero.

Artifacts record input fingerprints, node identities, frames, timing, definitions,
commands and code fingerprints. NPZ output is uncompressed by default; supported
entry points offer `--compression compressed`. `--input-check full` is the default;
`stat` only reuses a previously verified, unchanged local input fingerprint.

Centrality describes network position. It does not establish a biological mechanism,
allostery or independent replication. AAV8 reference analyses used 60 VPs × 535
residues and frames 334–800 (400.8–960 ns, 467 frames) from an 801-frame trajectory;
those production data are not distributed in this code release.
