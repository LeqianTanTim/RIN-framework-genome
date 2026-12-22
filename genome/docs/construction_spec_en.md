# Genome–capsid interface RIN: current construction specification

The workflow builds five nucleotide–residue and five protein–protein layers. All ten share the same occupancy and continuity conventions.

## Nodes, coordinates, and inputs

- One node per physical capsid residue and one node per genome nucleotide, retaining the base type. Residues with the same resid in different VPs are distinct nodes.
- Display beads use the COM of the entire residue/nucleotide. General, HB, and aromatic edge detection use their respective atomic geometries, not the display COM.
- Inputs consist of coordinates (GRO/trajectory) and the matching topology/TPR. Check atom counts, names and order, elements, masses, bonds, and terminal/protonation states. Do not infer donors/acceptors generically from names or partial charges.
- Store unique internal node IDs, VP/molecule identities, and original residue numbers separately. TPR reader resids have been found to differ from original GRO resids and must not be used directly for VP positions or sequence exclusions.
- Explicitly report missing required atoms, duplicate names, or unknown templates; do not silently continue with incomplete templates.
- Do not automatically add nucleotide–nucleotide edges, solvent-/ion-mediated edges, or peripheral protein neighbors. The initial version does not add base/sugar/phosphate classification, donor/acceptor direction analysis, atom-partner switching, or complete atomic-event output. Atomic events in diagnostic files are for validation only.

## Block 1: ten independent networks

Compute five nucleotide–residue graphs and five protein–protein graphs separately. Do not merge them or create 5 × 5 combinations. Different graphs may have different node sets.

### Five nucleotide–residue graphs

| Type | Frozen criterion |
|---|---|
| General | Minimum distance between all heavy atoms on the two endpoints ≤8 Å; selection is not restricted to N/O or hydrogen-bond atoms |
| Hydrogen bond | Valid explicit D–H and acceptor; D–A ≤3 Å and D–H–A ≥120°; H is the angle vertex, following the original protein geometry |
| π–π | Distance between the geometric centers of two aromatic systems: 0 < d ≤6 Å; angles describe orientation but do not gate edge formation |
| Cation–π | Distance from protein LYS NZ or ARG CZ to the base-ring geometric center: 0 < d ≤7 Å; acute angle between the connecting vector and ring normal ≤60° |
| Salt bridge | DNA phosphate O1P/O2P to protein LYS NZ or ARG NE/NH1/NH2 ≤6 Å; no angle gate |

Aromatic geometry retains the original framework's 1e-12 comparison tolerance. Cation–π retains the original algorithm's perpendicular/lateral displacements without adding filtering thresholds. ARG CZ represents the guanidinium group position; it does not imply that the entire positive charge is localized on that atom. No additional protonated bases or other cation types are introduced.

For each frame, first use general to construct candidate nucleotide–residue pairs. The other four types examine these candidate pairs, rather than testing all combinations of general-selected nodes. Once a pair is selected, use the complete relevant atom sets at both endpoints, including explicit hydrogens and complete rings, not only the atoms that satisfied general.

Do not apply same-VP sequence exclusion to cross-molecule contacts. Check hydrogen bonds in both directions—nucleotide donor → protein acceptor and the reverse—and aggregate them into the same undirected node pair. Multiple atomic events within a frame do not increase that edge's occupancy frame count more than once.

### DNA hydrogen-bond and terminal templates

Use the verified CHARMM declarations and actual atom naming. Template file: [DNA definitions](../definitions/charmm36_dna_hbond_v1/dna_donor_acceptor.json). Standard internal DNA uses:

| Base | Donor–H | Base acceptors |
|---|---|---|
| DA | N6–H61/H62 | N1, N3, N7 |
| DG | N1–H1; N2–H21/H22 | O6, N3, N7 |
| DC | N4–H41/H42 | O2, N3 |
| DT | N3–H3 | O2, O4 |

Shared acceptors are O1P, O2P, O3', O4', and O5'. A matching 5TER hydroxyl terminus adds the O5'–H5T donor and removes the absent O1P/O2P acceptors. A 3TER terminus adds the O3'–H3T donor; the corresponding hydroxyl oxygen remains an acceptor. The initial DC and terminal DG in the current sample have been checked. Do not automatically generalize these templates to unknown termini or modifications.

### Independent GLUP support

Treat GLUP as a separate entry; do not rename it GLU or exclude it in advance. Internal GLUP donors are N–HN and OE2–HE2; acceptors are O, OE1, and OE2. This follows inheritance of the parent GLU acceptor declarations and the GLUP patch adding a donor without deleting the OE2 acceptor. It does not claim that the patch explicitly repeats the acceptor list.

GLUP has net charge 0 and does not inherit GLU's negatively charged side-chain salt-bridge identity. It can still participate in general/CA/HB and other graphs according to each graph's rules. It has neither an aromatic ring nor a cation center supported by this scheme. Retaining its template does not force retention of a final node with no edges. Current validation is limited to internal GLUP; terminal forms require separate verification. [GLUP implementation](../../src/rin_framework/chemical.py).

### Single- and fused-ring templates

| Base | Ring atoms (shared atoms counted once) | Representation |
|---|---|---|
| DA, DG | N1, C2, N3, C4, C5, C6, N7, C8, N9 | One complete nine-atom fused bicyclic system |
| DC, DT | N1, C2, N3, C4, C5, C6 | One six-membered ring |

Include all ring C and N atoms; exclude exocyclic substituents, sugar, and phosphate. Exocyclic atoms such as DA N6, DG N2, and DC N4 do not enter the ring fit but still participate in general and applicable hydrogen bonds. Calculate the geometric center as the arithmetic mean of ring-atom coordinates and fit the plane using SVD. Do not apply mass weighting or split the A/G fused rings.

On the protein side, retain the PHE/TYR six-membered rings, HIS five-membered ring, and complete nine-atom fused TRP system. HIS uses the neutral tautomer templates supported by the original framework. π–π angles are mapped to 0–90°; the original orientation classes are parallel, T-shaped in either direction, and other. Classification does not remove edges, and not all edges should be interpreted as strict stacking. [Nucleic-acid ring templates](../definitions/charmm36_dna_aromatic_v1/ring_templates.json).

### Phosphate salt-bridge template and eligibility

`np_salt_bridge` is a standard nucleotide–residue layer. For DNA DA/DC/DG/DT, use the negatively charged phosphodiester nonbridging oxygens O1P/O2P and protein LYS NZ / ARG NE,NH1,NH2. Any specified atom pair with a direct distance ≤6.0 Å qualifies, with no angle restriction. Retain the protein atom sets from the original framework's side-chain salt bridges. Exclude protein terminal N and HIS. No energy calculation is involved.

In each frame, evaluate edges only for existing nucleotide–residue candidate pairs from heavy-atom general contacts ≤8 Å, then use the complete specified atom sets. Do not apply same-VP sequence exclusion to cross-species edges. The 8 Å general criterion geometrically covers this atom-distance definition of ≤6 Å.

Do not hard-code DC1, resid=1, or a DNA sequence index in the template. Structural checks cover the selected DNA: include a nucleotide when it has complete P/O1P/O2P atoms, correct connectivity, and agreement with the supported CHARMM36 canonical phosphodiester template. If it is confirmed to be a phosphate-free 5′ hydroxyl terminus (O5′–H5T and O5′–C5′, with no P/O1P/O2P), skip it as a salt-bridge endpoint and log the exclusion. Partial atom loss, unfamiliar naming, or mismatched phosphate protonation, charges, or connectivity must raise an error rather than being silently skipped. Do not automatically generalize to other unsupported terminal forms. A phosphate belongs to the nucleotide that owns its atoms in the TPR; a 3′ hydroxyl does not exclude that nucleotide's own phosphate.

Use CHARMM36 local atom types and charges to match supported chemical states, not the sign of individual partial charges to identify salt bridges generically. Do not require the sum of each nucleotide's atomic charges to equal -1: inter-residue bonds and charge allocation mean that a terminal residue's atom-charge sum need not be an integer.

Aggregate each node pair into one undirected edge per frame and save the minimum specified O–N distance. Include it in the window union if it occurs in any frame. The occupancy denominator is all selected frames; retain strictly consecutive contact segments separately. Overlap with hydrogen bonds and other interaction types is allowed, without merging weights. The original five protein graphs continue to use the full-window union of general-derived protein nodes.

### Five protein–protein graphs

The protein candidate-node set is the union of protein residues appearing in the general graph over the entire analysis window. After removing nucleotides, compute the following networks within this protein-node set using the original framework:

| Type | Original framework criterion | Same-VP exclusion |
|---|---|---|
| CA | CA distance ≤8 Å | Original resid difference ≤3 |
| Hydrogen bond | D–A ≤3 Å and D–H–A ≥120° | Original resid difference ≤3 |
| Sidechain salt bridge | Acidic O–basic N distance ≤6 Å, using the original chemical templates | Original resid difference ≤3 |
| π–π | Ring-center distance ≤6 Å; orientation is descriptive only | Same physical residue |
| Cation–π | ARG CZ/LYS NZ–ring-center distance ≤7 Å; acute angle ≤60° | Same physical residue |

Do not exclude pairs in different VPs because their residue numbers are close. These are not five separate graphs per nucleotide. The two residues need not contact the same nucleotide or contact a nucleotide in the same frame. Sharing a nucleotide does not create a protein edge. Protein-node pairs are not constrained by the cross-molecule general 8 Å candidate-pair gate. The original framework's protein terminal salt bridge is not added as a separate layer.

## Block 2: window unions, occupancy, and strict continuity

For each edge in each graph, define a binary sequence I(t) over the selected analysis frames: 1 when that type's criterion is satisfied in the frame, otherwise 0. When general is absent, a specific edge gated by general is 0 in that frame; do not remove the frame from the time series.

- Include an edge in that graph's window union if I(t)=1 in at least one frame. Do not prefilter transient contacts using a minimum occupancy threshold.
- Occupancy = sum(I)/N, where N is the total number of selected analysis frames. If 1000 frames are selected, the denominator is 1000, not the number of frames satisfying general.
- Continuity is strictly consecutive: consecutive 1s form a segment, and any valid analysis frame with 0 breaks it. Do not bridge gaps or apply a gap tolerance.
- Assess continuity separately for each interaction type. If general remains 1 but HB becomes 0, the HB segment still ends. An edge of another type cannot extend this type's segment.
- Store occupancy and continuity as separate edge attributes rather than forcing them into a single weight. The final weight/distance mapping for centrality remains undecided.

Example: `1 1 1 0 1 1 0 0 1 1` has N=10, occupancy=0.7, and consecutive segments of 3, 2, and 2 frames. This illustrates the definition; it is not a trajectory result.

Strict continuity means consecutive observations at the selected sampling frames, not a claim that contacts never broke between saved frames. The current implementation rejects non-increasing or irregularly spaced selected timestamps; it does not silently skip missing frames or fill them with zeros. Continuity is stored as half-open selected-frame intervals [start, stop), using run_edge_index, run_start_frame, and run_stop_frame_exclusive. No physical lifetime estimator or boundary-censoring correction is assigned.

### Node retention and removal

In each graph, retain a residue if it has at least one edge of that type anywhere in the window, regardless of its partner. Do not require membership in the largest component. Retain degree-1 nodes, two-node components, and multiple components. Remove residues with degree 0 throughout the window and log their node identities, graph type, and removal reason. An edge in another graph cannot justify retention.

A node in the window graph is not removed as a window-isolated node merely because it has no edges in a particular frame. Multiple edges in a union graph need not coexist. All source nucleotide identities remain in topology/nodes.npz; graph active_node_ids contains only actual edge endpoints.


## Inputs, coordinate checks, and output

Use matching TPR/GRO and optionally XTC. Selected protein atoms followed by DNA atoms must occupy a contiguous prefix of the topology. Arbitrary isolated nucleotide selections are not supported by this adapter. Use internal node IDs to extract per-nucleotide subgraphs from saved graphs.

The user supplies a complete, correctly unwrapped complex with consistent relative periodic images. Compute directly from those coordinates. The implementation checks bonds and compares direct and minimum-image general edge sets; disagreement stops the run rather than moving molecules silently. Only supported orthorhombic boxes and validated templates are accepted. Aromatic ring-size bounds must certify coverage by the 8 Å general gate; failure stops the run.

Two passes are used: first construct all five cross-molecule layers across the selected frames and collect the window-general protein-node union; then compute five protein layers on that fixed node set in every selected frame. Save each layer separately in frames/<ordinal>/<layer>.npz and graphs/<layer>/graph.npz. Save topology identity mapping, phosphate audit, removed-residue logs, timestamps, input/template/source hashes, and completion status. Only run.json status PASS indicates completion.

Select frames explicitly (last, an index, or start:stop:step with exclusive stop). Occupancy always uses the actual selected frame count. An example NPT trajectory spans 3000–4000 ps at 10 ps spacing, including both endpoints: 101 frames. This example is not a universal default. Whole-residue/nucleotide COMs are separate from atomic edge geometry.

See the [rule tests](../tests/test_rules.py) and [installation instructions](../README.md).
