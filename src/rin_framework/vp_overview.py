"""VP-pair summaries of physical CA residue edges, with a reproducible heatmap."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shlex
import sys
import time

import numpy as np

from . import __version__
from .occupancy import _require, _write_json
from .occupancy_io import array_signature, load_occupancy, select_occupancy
from .profiles import validate_branch
from .provenance import file_stamp, sha256_file, signature
from .selection import parse_vp_residues, subunit_contact_summary
from .storage import COMPRESSION_CHOICES, DEFAULT_COMPRESSION, npz_writer

PAIR_COLUMNS = ("subunit_i", "subunit_j", "union_residue_pairs", "contact_frames_sum", "frame_count", "mean_contacts_per_frame")
DEFINITION = {
    "source_representation": "physical_copy_aware",
    "aggregation": "Group physical residue edges by their unordered pair of distinct VP copy IDs",
    "union_residue_pairs": "Number of distinct residue-copy pairs observed at least once",
    "contact_frames_sum": "Sum of residue-edge frames_present, not the number of frames with any VP-pair contact",
    "mean_contacts_per_frame": "contact_frames_sum / all input frames; empty frames included; may exceed one",
    "diagonal": "Not applicable: intra-subunit edges excluded; float NaN and valid_pairs=False, integer placeholders zero",
    "symmetry": "Full matrices mirror undirected VP pairs; totals use one strict triangle; the figure shows only the lower triangle",
    "zero": "Off-diagonal zero means no selected CA residue-pair contact observed in this window",
    "selection": "Both residue endpoints selected; unavailable nodes or inter categories rejected",
    "ordering": "Increasing original zero-based VP copy IDs, not spatial order or symmetry class",
    "occupancy_threshold": None,
}


def summarize_vps(source, selection):
    """Reuse the canonical per-VP grouping and conserve original integer totals."""
    nodes, edges = source.nodes, source.edges
    copies = np.unique(nodes["subunits"][selection.node_rows])
    _require(len(copies) >= 2, "VP overview requires at least two selected VPs")
    rows = selection.edge_rows
    counts = edges["frames_present"][rows]
    records = subunit_contact_summary(selection.node_i, selection.node_j, counts,
                                     nodes["subunits"][selection.node_rows], source.metadata["frame_count"], "inter")
    size = len(copies)
    union = np.zeros((size, size), dtype=np.int64)
    appearances = np.zeros_like(union)
    for record in records:
        i, j = np.searchsorted(copies, [record["subunit_i"], record["subunit_j"]])
        union[i, j] = union[j, i] = record["union_edges"]
        appearances[i, j] = appearances[j, i] = record["edge_appearances"]
    _require(int(np.triu(union, 1).sum()) == len(rows) and int(np.triu(appearances, 1).sum()) == int(counts.sum()),
             "VP-pair grouping failed to conserve edges or counts")
    valid = ~np.eye(size, dtype=bool)
    mean = appearances/source.metadata["frame_count"]
    mean[~valid] = np.nan
    return dict(subunit_ids=copies, union_residue_pairs=union, contact_frames_sum=appearances,
                mean_contacts_per_frame=mean, valid_pairs=valid,
                selected_residues_per_subunit=np.array([np.count_nonzero(nodes["subunits"][selection.node_rows] == vp)
                                                       for vp in copies], dtype=np.int64),
                full_frames=edges["full_frames"], time_ns=edges["time_ns"],
                frame_count=np.asarray(source.metadata["frame_count"], dtype=np.int64),
                branch=np.asarray(source.metadata["branch"]), contact_kind=np.asarray("ca"), contact_mode=np.asarray("inter"))


def overview_figure(arrays, metadata, style_rc):
    """Build a figure without pyplot/global backend changes; return plot provenance."""
    import matplotlib as mpl
    from matplotlib import font_manager
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    with mpl.rc_context(fname=style_rc):
        overrides = {}
        # Arial is not available on every host. Use the canonical fallback list,
        # rather than install a font or silently accept an unrelated default.
        try:
            font_manager.findfont(font_manager.FontProperties(family=mpl.rcParams["font.family"]), fallback_to_default=False)
        except ValueError:
            mpl.rcParams["font.family"] = ["sans-serif"]
            overrides["font.family"] = {"value": ["sans-serif"], "reason": "Requested family unavailable; canonical sans-serif fallback list"}
        font = font_manager.findfont(font_manager.FontProperties(weight="bold"))
        # A square matrix with title, colorbar and footer requires more height
        # than the canonical 8 x 4 default. Overlay grids would obscure cells.
        fig = Figure(figsize=(8, 7.6))
        FigureCanvasAgg(fig)
        ax = fig.add_axes([.10, .15, .72, .74])
        cax = fig.add_axes([.85, .15, .028, .74])
        copies = arrays["subunit_ids"]
        vmax = float(np.nanmax(arrays["mean_contacts_per_frame"])) or 1.
        cmap = mpl.colormaps["Blues"].copy()
        cmap.set_bad("white")
        # Each undirected VP pair is displayed exactly once. Upper triangle and
        # excluded diagonal are blank; the saved matrices remain symmetric.
        display_mask = ~np.tril(arrays["valid_pairs"], k=-1)
        image = ax.imshow(np.ma.array(arrays["mean_contacts_per_frame"], mask=display_mask),
                          origin="upper", interpolation="nearest", aspect="equal", cmap=cmap, vmin=0, vmax=vmax)
        ticks = sorted(set(range(0, len(copies), max(1, int(np.ceil(len(copies)/12))))) | {len(copies)-1})
        ax.set_xticks(ticks, labels=copies[ticks])
        ax.set_yticks(ticks, labels=copies[ticks])
        ax.set_xlabel("VP copy ID")
        ax.set_ylabel("VP copy ID")
        ax.grid(False)
        cax.grid(False)
        colorbar = fig.colorbar(image, cax=cax)
        colorbar.set_label("Mean CA contacts per frame")
        fig.text(.10, .966, "Inter-subunit CA contacts", size=15, weight="bold", va="top")
        fig.text(.10, .924, f"{metadata['branch']}  |  {len(copies)} VPs  |  "
                 f"{metadata['time_ns'][0]:g}-{metadata['time_ns'][-1]:g} ns  |  {metadata['frame_count']} frames",
                 size=10, weight="normal", va="top")
        fig.text(.10, .062, f"CA cutoff: {metadata['contact_definition']['cutoff_angstrom_inclusive']:g} "
                 "angstrom. Lower triangle only; each VP pair is shown once.", size=9, weight="normal")
        fig.text(.10, .038, "VP IDs follow source topology order. Diagonal excluded; blank upper half is not zero.", size=9, weight="normal")
        overrides.update({"figure.figsize": {"value": [8, 7.6], "reason": "Square matrix plus labels/colorbar"},
                          "axes.grid": {"value": False, "reason": "Keep individual heatmap cells unobscured"},
                          "figure_text": {"reason": "Title hierarchy and legible method footer", "sizes": [15, 10, 9]}})
        record = dict(matplotlib=mpl.__version__, colormap="Blues", scale="linear", vmin=0., vmax=vmax,
                      interpolation="nearest", origin="upper", masked_color="white", visible_triangle="strict_lower",
                      tick_vp_ids=copies[ticks].tolist(),
                      rc_overrides=overrides, resolved_bold_font={"path": font, "sha256": sha256_file(font)},
                      figure_dpi=float(mpl.rcParams["figure.dpi"]), savefig_dpi=mpl.rcParams["savefig.dpi"])
        return fig, record


def run_ca_vp_overview(*, occupancy_dir, branch, output_dir, style_rc, subunits=None,
                       residues=None, residue_range=None, vp_residues=None,
                       compression=DEFAULT_COMPRESSION, command=None):
    started = time.perf_counter()
    output_dir, style_rc = Path(output_dir).resolve(), Path(style_rc).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    save = npz_writer(compression)
    style_stamp, style_hash = file_stamp(style_rc), sha256_file(style_rc)
    style_bytes = style_rc.read_bytes()
    source = load_occupancy(occupancy_dir, branch)
    if source.contact_kind != "ca":
        raise ValueError("This CA matrix/overview renderer requires a CA layer")
    selection = select_occupancy(source, subunits=subunits, residues=residues, residue_range=residue_range,
                                 vp_residues=vp_residues, contact_mode="inter")
    arrays = summarize_vps(source, selection)
    copies, mean = arrays["subunit_ids"], arrays["mean_contacts_per_frame"]
    upper = np.triu_indices(len(copies), 1)
    summary = dict(subunits=len(copies), selected_ca_nodes=len(selection.node_rows), possible_vp_pairs=len(upper[0]),
                   contacting_vp_pairs=int(np.count_nonzero(arrays["union_residue_pairs"][upper])),
                   union_inter_residue_pairs=int(arrays["union_residue_pairs"][upper].sum()),
                   inter_contact_frames_sum=int(arrays["contact_frames_sum"][upper].sum()),
                   mean_total_inter_contacts_per_frame=int(arrays["contact_frames_sum"][upper].sum())/source.metadata["frame_count"],
                   max_pair_mean_contacts_per_frame=float(np.max(mean[upper])))
    semantic = array_signature(arrays)
    m = source.metadata
    metadata = {key: m[key] for key in ("inputs", "topology_cache", "topology_metadata", "topology_summary", "trajectory",
                "actual_atom_count", "actual_frame_count", "source_time_ns", "full_frames", "time_ns", "frame_count",
                "contact_definition", "precision", "stage")}
    metadata.update(schema_version=1, state="running", package_version=__version__, branch=branch,
        analysis_scope="ca_vp_contact_overview", contact_kind="ca", contact_mode="inter", included_categories=["inter"],
        representation="vp_pair_summary_of_physical_copy_aware_residue_edges", definition=DEFINITION,
        analysis_selection=selection.metadata, upstream_node_selection=m.get("node_selection"),
        upstream_contact_mode=source.contact_mode, matrix_shape=list(mean.shape), csv_shape=[len(upper[0]), len(PAIR_COLUMNS)],
        csv_columns=list(PAIR_COLUMNS), summary=summary,
        array_schema={key: {"shape": list(value.shape), "dtype": value.dtype.str} for key, value in arrays.items()},
        source_occupancy={"path": str(source.directory), "relative_path": os.path.relpath(source.directory, output_dir),
            "metadata_sha256": source.metadata_sha256, "artifact_sha256": m["artifact_sha256"],
            "reproducibility_signature": m["reproducibility_signature"], "package_version": m["package_version"]},
        input_check={"occupancy_files": "Full SHA256 and validated schemas, graph invariants and scientific signatures",
            "raw_inputs_rechecked": False, "contact_frames_rechecked": False, "upstream_input_check": m["input_check"]},
        storage={"compression": compression, "float_csv_format": ".17g", "lossless": True},
        array_content_signature=semantic,
        reproducibility_signature=signature({"source": m["reproducibility_signature"], "selection": selection.metadata,
                                             "definition": DEFINITION, "arrays": semantic}),
        style={"path": str(style_rc), "sha256": style_hash, "snapshot": "plot_style.rc"},
        random_seed=None, command=command, python_executable=sys.executable,
        created_utc=datetime.now(timezone.utc).isoformat(), versions={"python": platform.python_version(), "numpy": np.__version__},
        code_sha256={str(p.relative_to(Path(__file__).resolve().parents[1])): sha256_file(p)
                     for p in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))})
    # Validate style and plotting dependencies before creating the output.
    fig, plot_record = overview_figure(arrays, metadata, style_rc)
    metadata["plot"] = plot_record
    metadata["plot_signature"] = signature({"data": metadata["reproducibility_signature"], "style_sha256": style_hash, "plot": plot_record})
    source.check_unchanged()
    _require(file_stamp(style_rc) == style_stamp, "Style file changed during analysis")
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        _write_json(output_dir/"metadata.json", metadata)
        save(output_dir/"vp_contact_overview.npz", **arrays)
        with (output_dir/"vp_pairs.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(PAIR_COLUMNS)
            for i, j in zip(*upper, strict=True):
                writer.writerow([int(copies[i]), int(copies[j]), int(arrays["union_residue_pairs"][i,j]),
                                 int(arrays["contact_frames_sum"][i,j]), m["frame_count"], format(mean[i,j], ".17g")])
        (output_dir/"plot_style.rc").write_bytes(style_bytes)
        # Saving also uses the canonical rc context; it controls DPI, padding,
        # font embedding and transparency after overview_figure returns.
        import matplotlib as mpl
        with mpl.rc_context(fname=style_rc):
            fig.savefig(output_dir/"vp_contact_overview.png", metadata={"Software": "RIN-framework"})
            fig.savefig(output_dir/"vp_contact_overview.pdf", metadata={"Creator": "RIN-framework", "CreationDate": None, "ModDate": None})
        (output_dir/"README.md").write_text(
            "# Inter-subunit CA contact overview\n\n"
            f"Branch: {branch}; {len(copies)} VP copies; {len(selection.node_rows)} selected CA residue nodes. "
            f"{m['frame_count']} frames, {m['time_ns'][0]:g}-{m['time_ns'][-1]:g} ns.\n\n"
            "Each cell is the summed presence count of CA residue edges between two VPs divided by all selected frames. "
            "This is a mean contact count, not a probability of the VP pair being in contact; values may exceed one.\n"
            "Both axes use increasing original zero-based VP IDs, not geometric or symmetry ordering. "
            "The two matrix halves mirror the same pairs: count only the strict upper triangle for global totals.\n"
            "Diagonal values are not applicable: intra-subunit contacts are excluded, not absent. "
            "mean_contacts_per_frame uses NaN on the diagonal, valid_pairs=False, with integer placeholders zero. "
            "Off-diagonal zero means no contact observed for selected residues in this window.\n\n"
            "vp_contact_overview.npz contains subunit_ids, selected_residues_per_subunit, union_residue_pairs, "
            "contact_frames_sum, mean_contacts_per_frame, valid_pairs and the source frame/time/branch fields. "
            "vp_pairs.csv contains every distinct unordered VP pair once, including zero-contact pairs.\n"
            "PNG/PDF show only the strict lower triangle on a linear scale, with the upper half and diagonal blank. "
            "Each VP pair is displayed once; blank upper cells are hidden duplicates, not measured zeroes. No threshold, smoothing, "
            "VP clustering or residue-ID collapse is applied. The source physical copy-aware graph is unchanged.\n"
            "metadata.json preserves selection, provenance, code/output hashes, command, method and rendering settings. "
            "plot_style.rc is an exact snapshot of the supplied canonical style for portable reproduction. "
            "Only occupancy artifacts were reread; no coordinates or per-frame distances were recalculated.\n",
            encoding="utf-8")
        metadata["artifact_sha256"] = {name: sha256_file(output_dir/name) for name in
            ("vp_contact_overview.npz", "vp_pairs.csv", "vp_contact_overview.png", "vp_contact_overview.pdf", "plot_style.rc", "README.md")}
        source.check_unchanged()
        _require(file_stamp(style_rc) == style_stamp, "Style file changed during export")
        metadata.update(state="complete", input_stamps_unchanged=True,
                        elapsed_before_final_metadata_write_seconds=time.perf_counter()-started)
        _write_json(output_dir/"metadata.json", metadata)
    except BaseException as error:
        metadata.update(state="incomplete", error=f"{type(error).__name__}: {error}")
        _write_json(output_dir/"metadata.json", metadata)
        raise
    finally:
        fig.clear()
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plot mean inter-subunit CA contact counts across VP pairs.")
    parser.add_argument("--occupancy-dir", type=Path, required=True)
    parser.add_argument("--branch", type=validate_branch, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--style-rc", type=Path, required=True, help="Canonical project Matplotlib rc file")
    parser.add_argument("--subunits", type=int, nargs="+")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--residues", type=int, nargs="+")
    group.add_argument("--residue-range", type=int, nargs=2, metavar=("START", "END"))
    group.add_argument("--vp-residues", action="append", metavar="VP:RESID,RESID")
    parser.add_argument("--compression", choices=COMPRESSION_CHOICES, default=DEFAULT_COMPRESSION)
    args = parser.parse_args(argv)
    command = shlex.join(sys.orig_argv) if argv is None else shlex.join([sys.executable, "ca_vp_overview.py", *argv])
    try:
        m = run_ca_vp_overview(occupancy_dir=args.occupancy_dir, branch=args.branch, output_dir=args.output_dir,
            style_rc=args.style_rc, subunits=args.subunits, residues=args.residues, residue_range=args.residue_range,
            vp_residues=parse_vp_residues(args.vp_residues), compression=args.compression, command=command)
    except (ValueError, TypeError, KeyError, IndexError, OSError, ImportError) as error:
        parser.exit(2, f"CA VP overview failed: {error}\n")
    print(json.dumps({key: m[key] for key in ("state", "branch", "matrix_shape", "frame_count", "summary")}))
    return 0
