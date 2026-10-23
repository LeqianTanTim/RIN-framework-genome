"""Lossless residue graph export with a single, explicitly identified DCD layout.

The chosen renderer filters presentation only. No distances, occupancies or centralities
are recomputed, and a window edge need not exist in the reference frame.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shlex
import sys

import numpy as np

from . import __version__
from .dcd import DCDReader
from .occupancy import _write_json
from .occupancy_io import array_signature, load_occupancy, select_occupancy
from .profiles import validate_branch
from .provenance import file_stamp, sha256_file, signature, verify_source
from .selection import parse_vp_residues
from .topology import load_ca_topology

ASSETS = Path(__file__).with_name("viewer")
VIEW_DEFINITION = {
    "representation": "physical_copy_aware",
    "node_identity": ["subunit_id", "residue_id"],
    "coordinates": "Unmodified CA coordinates in angstrom from one selected source DCD frame",
    "edges": "All observed canonical edges of the selected induced graph; no occupancy threshold",
    "occupancy": "Original frames_present / all selected frames, including empty frames",
    "trace": "Adjacent selected residues with same VP and original residue ID difference +1; context only, not contacts",
    "reference_semantics": "Window occupancy projected onto a reference structure; edges need not be present in that frame",
    "display_filters": "VP/residue/category/occupancy controls affect display only, not saved graph or metrics",
    "isolates": "All selected nodes retained, including nodes without visible edges",
    "projection": "Interactive orthographic 3D rotation, equal coordinate scaling; no force-directed layout",
}


def graph_arrays(source, selection, coordinates, reference_frame):
    """Keep native coordinates and exact graph values with explicit source rows."""
    rows, erows = selection.node_rows, selection.edge_rows
    n, e = source.nodes, source.edges
    xyz = np.asarray(coordinates)
    if xyz.shape != (len(rows), 3) or not np.isfinite(xyz).all():
        raise ValueError("Reference coordinates must be finite with shape (selected nodes, 3)")
    subunits, resids = n["subunits"][rows], n["resids"][rows]
    trace_i = np.flatnonzero((subunits[1:] == subunits[:-1]) &
                            (resids[1:].astype(np.int64) - resids[:-1] == 1)).astype(np.int32)
    topo_rows = n.get("source_node_indices", np.arange(len(n["resids"]), dtype=np.int32))
    spec = source.metadata["trajectory"]
    return dict(xyz=xyz, subunits=subunits, resids=resids, resnames=n["resnames"][rows],
                atom_indices=n["atom_indices"][rows], source_node_indices=rows,
                source_topology_node_indices=topo_rows[rows], source_edge_indices=erows,
                node_i=selection.node_i, node_j=selection.node_j,
                frames_present=e["frames_present"][erows], occupancy=e["occupancy"][erows],
                is_intra=e["is_intra"][erows], trace_i=trace_i, trace_j=trace_i + 1,
                full_frames=e["full_frames"], time_ns=e["time_ns"],
                frame_count=np.array(source.metadata["frame_count"], dtype=np.int64),
                reference_frame=np.array(reference_frame, dtype=np.int64),
                reference_time_ns=np.array(spec["time_origin_ns"] + reference_frame * spec["dt_ns"]),
                branch=np.array(source.metadata["branch"]), contact_mode=np.array(selection.contact_mode))


def render_html(arrays, contact_definition, style):
    """Self-contained file: no CDN, network, browser storage or trajectory access."""
    payload = {k: v.tolist() for k, v in arrays.items()}
    payload.update(contact_definition=contact_definition, style=style, dataset_signature=array_signature(arrays))
    return render_html_payload(payload)


def render_html_payload(payload):
    """Render a saved CA graph without reading coordinates or recomputing edges."""
    # Escape HTML script terminators even if a topology has an unusual name.
    data = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = (ASSETS / "residue_network.html").read_text(encoding="utf-8")
    return template.replace("/*__VIEWER__*/", (ASSETS / "residue_network.js").read_text(encoding="utf-8")).replace("__RIN_DATA__", data)


def run_ca_residue_view(*, occupancy_dir, topology_cache, trajectory_path, branch, output_dir,
                        style_rc, topology_metadata=None, reference_frame=None, input_check="full",
                        subunits=None, residues=None, residue_range=None, vp_residues=None,
                        contact_mode=None, command=None, renderer="html"):
    """Validate the existing graph and its coordinate mapping, then export a new view."""
    if renderer not in ("html", "pymol"):
        raise ValueError("Renderer must be html or pymol")
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    source = load_occupancy(occupancy_dir, branch)
    if source.contact_kind != "ca" and renderer != "pymol":
        raise ValueError("Chemical layers currently support the PyMOL renderer")
    m = source.metadata
    sel = select_occupancy(source, subunits=subunits, residues=residues, residue_range=residue_range,
                           vp_residues=vp_residues, contact_mode=contact_mode)
    reference_frame = m["full_frames"][0] if reference_frame is None else reference_frame
    if (isinstance(reference_frame, (bool, np.bool_)) or not isinstance(reference_frame, (int, np.integer))
            or reference_frame not in m["full_frames"]):
        raise ValueError("Reference frame must be an integer source frame included in the occupancy window")
    reference_frame = int(reference_frame)
    cache = Path(topology_cache).resolve()
    meta_path = Path(topology_metadata).resolve() if topology_metadata else cache.with_name("metadata.json")
    trajectory = Path(trajectory_path).resolve()
    style_path = Path(style_rc).resolve()
    stamps = {p: file_stamp(p) for p in (cache, meta_path, trajectory, style_path)}
    topo = load_ca_topology(cache, meta_path, branch)
    if topo.cache_fingerprint["sha256"] != m["topology_cache"]["sha256"]:
        raise ValueError("Topology cache does not match the source occupancy topology")
    if topo.source_metadata["trajectory"] != m["trajectory"]:
        raise ValueError("Topology and occupancy trajectory dimensions/timing disagree")
    for name in ("topology", "trajectory"):
        if topo.source_metadata["inputs"][name]["digest"] != m["inputs"][name]["digest"]:
            raise ValueError(f"Topology and occupancy {name} fingerprints disagree")
    nodes = source.nodes
    mapped = np.searchsorted(topo.atom_indices, nodes["atom_indices"])
    if np.any(mapped >= len(topo.atom_indices)):
        raise ValueError("Occupancy CA atom absent from topology")
    for expected, actual in ((topo.atom_indices[mapped], nodes["atom_indices"]),
                             (topo.residue_ids[mapped], nodes["resids"]),
                             (topo.subunit_ids[mapped], nodes["subunits"]),
                             (topo.residue_names[mapped], nodes["resnames"])):
        if not np.array_equal(expected, actual):
            raise ValueError("Occupancy node identity disagrees with topology CA mapping")
    if "source_node_indices" in nodes and not np.array_equal(mapped, nodes["source_node_indices"]):
        raise ValueError("Occupancy source topology rows disagree with CA atom mapping")
    verified = verify_source(trajectory, m["inputs"]["trajectory"], input_check)
    with DCDReader(trajectory) as reader:
        if reader.header.magic != "CORD" or reader.atom_count != m["actual_atom_count"] or reader.n_frames != m["actual_frame_count"]:
            raise ValueError("Require coordinate DCD matching the frozen source atom/frame counts")
        xyz = reader.read_frame(reference_frame)[nodes["atom_indices"][sel.node_rows]]
        header = reader.header.to_dict()
    arrays = graph_arrays(source, sel, xyz, reference_frame)
    # This canvas is an exploratory interactive figure, not a raster export.
    # Load canonical rcParams and inherit the font/color; document pixel overrides.
    import matplotlib as mpl
    from matplotlib.colors import to_hex
    rc = mpl.rc_params_from_file(style_path, use_default_template=False)
    fonts = list(dict.fromkeys([*rc.get("font.family", ["sans-serif"]), *rc.get("font.sans-serif", [])]))
    style = {"fonts": fonts, "foreground": to_hex(rc.get("text.color", "0.15")),
             "background": to_hex(rc.get("figure.facecolor", "white")),
             "style_sha256": sha256_file(style_path)}
    definition = VIEW_DEFINITION
    assets = [p for p in sorted(ASSETS.iterdir()) if p.suffix in (".html", ".js")]
    if renderer == "pymol":
        from .pymol_export import DEFINITION, SCENE, write_bundle
        definition, assets = DEFINITION, [SCENE]
    content = array_signature(arrays)
    code_root = Path(__file__).resolve().parents[1]
    code = {str(p.relative_to(code_root)): sha256_file(p) for p in sorted(code_root.rglob("*"))
            if p.is_file() and p.suffix in (".py", ".js", ".html")}
    incident = np.unique(np.concatenate((sel.node_i, sel.node_j))).size
    summary = dict(nodes=len(sel.node_rows), edges=len(sel.edge_rows),
                   subunits=len(np.unique(arrays["subunits"])), incident_nodes=int(incident),
                   isolated_nodes=len(sel.node_rows) - int(incident),
                   intra_edges=int(arrays["is_intra"].sum()), inter_edges=int((~arrays["is_intra"]).sum()),
                   edge_appearances=int(arrays["frames_present"].sum()))
    metadata = {key: m[key] for key in ("inputs", "topology_cache", "topology_metadata", "topology_summary", "trajectory",
        "actual_atom_count", "actual_frame_count", "source_time_ns", "full_frames", "time_ns", "frame_count", "contact_definition", "stage")}
    metadata.update(schema_version=1, state="running", package_version=__version__, branch=branch,
        analysis_scope=f"{source.contact_kind}_residue_3d_view", renderer=renderer, representation="physical_copy_aware", contact_kind=source.contact_kind,
        contact_mode=sel.contact_mode, included_categories=sel.included_categories,
        analysis_selection=sel.metadata, upstream_node_selection=m.get("node_selection"),
        view_definition=definition, summary=summary, array_shapes={k: list(v.shape) for k, v in arrays.items()},
        reference_frame=reference_frame, reference_time_ns=float(arrays["reference_time_ns"]),
        source_occupancy={"path": str(source.directory), "metadata_sha256": source.metadata_sha256,
                          "artifact_sha256": m["artifact_sha256"], "reproducibility_signature": m["reproducibility_signature"]},
        coordinate_source={"trajectory": str(trajectory), "topology_cache": topo.cache_fingerprint,
                           "topology_metadata": topo.metadata_fingerprint, "dcd_header": header},
        input_check={"trajectory": verified, "topology_cache": "Full SHA256 and embedded metadata checked",
                     "occupancy": "Full SHA256, schemas, identities and scientific signatures checked",
                     "coordinate_frames_read": [reference_frame], "gro_reread": False, "contact_distances_recomputed": False},
        storage={"arrays": "uncompressed NPZ; lossless native coordinates and graph values", "html": "self-contained UTF-8; embedded data; offline"},
        style={**style, "source": str(style_path), "snapshot": "plot_style.rc",
               "overrides": "Canvas uses device pixel ratio, responsive layout and 14px controls; no 600dpi/PDF claim. Node hue identifies VP; neutral line width 0.5+2.5*occupancy px. Trace is dashed context."},
        array_content_signature=content,
        reproducibility_signature=signature({"source": m["reproducibility_signature"], "selection": sel.metadata,
            "mode": sel.contact_mode, "arrays": content, "definition": definition}),
        view_signature=signature({"arrays": content, "style": style,
            "assets": {p.name: sha256_file(p) for p in assets}}),
        created_utc=datetime.now(timezone.utc).isoformat(), command=command, random_seed=None,
        python_executable=sys.executable, versions={"python": platform.python_version(), "numpy": np.__version__, "matplotlib": mpl.__version__},
        code_sha256=code)

    if renderer == "pymol":
        metadata["storage"] = {"arrays": "uncompressed NPZ; lossless native coordinates and graph values",
                               "pymol": "portable UTF-8 JSON and Python loader; no NumPy or project dependency at load time"}
        metadata["style"]["overrides"] = ("PyMOL native font/lighting and spheres/CGO; canonical background/foreground. "
            "VP colors and inter orange; cylinder radius 0.04+0.16*occupancy angstrom. "
            "Separate gray CA trace context. No Matplotlib axes or implicit 600dpi claim.")
        metadata["runtime_requirement"] = "PyMOL; complete denotes validated data export, not renderer runtime acceptance"

    def check_unchanged():
        source.check_unchanged()
        for path, stamp in stamps.items():
            if file_stamp(path) != stamp:
                raise ValueError(f"Input changed during view export: {path}")

    check_unchanged()
    output.mkdir(parents=True, exist_ok=False)
    try:
        _write_json(output / "metadata.json", metadata)
        np.savez(output / "residue_network.npz", **arrays)
        (output / "plot_style.rc").write_bytes(style_path.read_bytes())
        if renderer == "pymol":
            write_bundle(output, arrays, m["contact_definition"], style, contact_kind=source.contact_kind)
        else:
            (output / "residue_network.html").write_text(render_html(arrays, m["contact_definition"], style), encoding="utf-8")
            (output / "README.md").write_text(
                "# 三维 CA 残基接触图\n\n"
                f"分支 {branch}；物理节点 (VP, residue)；{summary['nodes']} 个 CA/残基，{summary['edges']} 条无向边。\n"
                f"统计 {m['frame_count']} 帧，{m['time_ns'][0]:g}–{m['time_ns'][-1]:g} ns；布局源帧 {reference_frame}，{float(arrays['reference_time_ns']):g} ns。\n\n"
                "用现代浏览器直接打开 residue_network.html，无网络/服务器/插件依赖。拖动旋转，滚轮或按钮缩放。\n"
                "输入原始 VP 编号及残基编号/区间，选择接触类别后应用；单 VP 自动模式只显示内部接触。\n"
                "节点颜色区分 VP，线宽表示占有率；淡色虚线只表示相邻选中 CA 的结构轨迹，不是接触边。\n"
                "点击节点/连线查看原始身份及出现次数。小范围内也可通过详情选择器访问节点和边。\n"
                "最低显示占有率默认 0（全部观察到的边），筛选只改变画面；没有重新计算网络指标，孤立节点仍保留。\n"
                "参考帧只决定位置；窗口内的接触边未必在参考帧发生，线长不能解释成窗口平均距离。\n\n"
                "residue_network.npz 保留未经过浏览器筛选的全部导出节点/边，坐标 xyz 为源 DCD float32 Å，形状 (N,3)。\n"
                "node_i/j 是当前文件节点行；source_node_indices/source_edge_indices 是输入占有率节点/边行；\n"
                "source_topology_node_indices 是拓扑 CA 行；atom_indices 是原始 GRO/DCD 原子行（全部索引从0开始）。\n"
                "trace_i/j 只连接相同 VP 的连续原始残基编号，不跨残基选择缺口，不参与接触统计。\n"
                "占有率=frames_present/frame_count；所有源选定帧含空帧保留在分母。原残基编号和 VP 副本身份不合并。\n"
                "CLI 的 VP/残基/类别选择会缩小导出集合；浏览器只能进一步缩小，不能恢复未导出的节点或类别。\n"
                "保存视图按钮导出选择/阈值/相机 JSON；本地导入可复现该视角，不包含新的科学分析。\n"
                "plot_style.rc 为项目 canonical 样式快照；交互画布使用屏幕像素，不能当作600dpi出版图。\n"
                "metadata.json 记录帧、选择、定义、坐标来源、输入校验强度、执行命令和代码/输出指纹。\n",
                encoding="utf-8")
        check_unchanged()
        metadata.update(state="complete", input_stamps_unchanged=True,
                        artifact_sha256={p.name: sha256_file(p) for p in sorted(output.iterdir()) if p.name != "metadata.json"})
        _write_json(output / "metadata.json", metadata)
    except Exception as error:
        metadata.update(state="incomplete", error=f"{type(error).__name__}: {error}")
        _write_json(output / "metadata.json", metadata)
        raise
    return metadata


def main(argv=None, *, renderer="html"):
    parser = argparse.ArgumentParser(description=f"Export a {renderer} CA residue network using one reference DCD frame.")
    for flag in ("occupancy-dir", "topology-cache", "trajectory", "output-dir", "style-rc"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--topology-metadata", type=Path)
    parser.add_argument("--branch", type=validate_branch, required=True)
    parser.add_argument("--reference-frame", type=int, help="Original source frame in the occupancy window; default its first frame")
    parser.add_argument("--input-check", choices=["full", "stat"], default="full", help="full: hash DCD; stat: explicitly inherit frozen hash after path/size/mtime check")
    parser.add_argument("--subunits", nargs="+", type=int)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--residues", nargs="+", type=int)
    group.add_argument("--residue-range", nargs=2, type=int, metavar=("START", "END"))
    group.add_argument("--vp-residues", action="append", metavar="VP:RESID,RESID")
    parser.add_argument("--contact-mode", choices=["intra", "inter", "both"])
    args = vars(parser.parse_args(argv))
    args["trajectory_path"] = args.pop("trajectory")
    args["vp_residues"] = parse_vp_residues(args["vp_residues"])
    args["command"] = shlex.join(sys.orig_argv) if argv is None else shlex.join([sys.executable, "ca_pymol.py" if renderer == "pymol" else "ca_residue_view.py", *argv])
    try:
        m = run_ca_residue_view(**args, renderer=renderer)
    except (ValueError, TypeError, KeyError, IndexError, OSError) as error:
        parser.exit(2, f"Residue view failed: {error}\n")
    print(json.dumps({key: m[key] for key in ("state", "branch", "frame_count", "reference_frame", "summary")}))
    return 0
