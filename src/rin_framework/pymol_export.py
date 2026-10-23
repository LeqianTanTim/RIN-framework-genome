"""Write a portable, exact-data PyMOL bundle after shared scientific validation."""
import json
from pathlib import Path

SCENE = Path(__file__).with_name('viewer') / 'pymol_scene.py'
DEFINITION = {
    'renderer': 'PyMOL native CA atoms and CGO contacts',
    'node_identity': ['subunit_id', 'residue_id'],
    'representation': 'physical_copy_aware',
    'coordinates': 'Unmodified reference-frame CA coordinates in angstrom',
    'reference_semantics': 'Window edges need not be present in the reference frame; lengths are not mean distances',
    'display_filters': 'VP/residue/mode/min_occ change display only; all selected nodes including isolates are retained',
    'trace': 'Separate gray context lines for adjacent selected original residue IDs in the same VP; not RIN edges',
    'node_fields': 'name=CA, chain=str(VP), segi=VP<number>, resi=original residue, id=source occupancy node row+1',
    'contact_radius_angstrom': '0.04 + 0.16 * occupancy',
    'colors': 'VP-specific spheres; intra=canonical foreground; inter=orange; trace=gray',
    'initial_view': 'All exported nodes and observed edges; min_occ=0; no default research interface',
}


def write_bundle(output, arrays, contact_definition, style, contact_kind="ca"):
    payload = {k: v.tolist() for k, v in arrays.items()}
    payload.update(schema_version=1, contact_definition=contact_definition, style=style)
    if contact_kind != "ca":
        payload["contact_kind"] = contact_kind
    (output / 'rin_graph.json').write_text(json.dumps(payload, ensure_ascii=True, separators=(',', ':'), allow_nan=False)+'\n', encoding='utf-8')
    (output / 'load_rin.py').write_bytes(SCENE.read_bytes())
    (output / 'README.md').write_text(f'''# PyMOL {contact_kind} 残基接触网络

节点为物理(VP,residue)，{len(arrays['resids'])}个CA/残基，{len(arrays['node_i'])}条无向边；分支{arrays['branch']}。
占有率使用{int(arrays['frame_count'])}帧，{float(arrays['time_ns'][0]):g}–{float(arrays['time_ns'][-1]):g}ns；
参考布局源帧{int(arrays['reference_frame'])}（{float(arrays['reference_time_ns']):g}ns）。参考帧不代表这些窗口接触同时存在。

把整个目录复制到有PyMOL的电脑。在PyMOL命令行执行（替换为实际路径）：

```pml
run /absolute/path/to/load_rin.py
rin_show vps=0
rin_show vps=0+1, mode=inter
rin_show vps=0+1, residues=204-300, mode=inter, min_occ=0.5
rin_show
```

上述编号只是语法示例，请选择自己的VP/残基；不存在的编号会报错。vps/residues支持加号或空格分隔及闭区间。
单VP自动只显示intra，多VP默认继承导出的contact_mode；可选intra/inter/both。
每次rin_show省略的参数恢复默认，而非沿用上一次。zoom=0保留相机；trace=0隐藏灰色CA背景线。
只显示两个端点均在选择内的边。所有选中残基仍显示，包括没有可见接触的残基。
阈值只筛选显示，不修改JSON/NPZ、帧分母或网络指标；不能恢复CLI导出时已排除的节点/类别。

PyMOL对象：rin_nodes为可拾取CA球（颜色区分VP）；rin_intra为深色内部接触；rin_inter为橙色跨VP接触；
rin_trace为灰色相邻CA结构背景，不是化学键或RIN接触，不跨残基选择缺口。接触圆柱半径=0.04+0.16×占有率 Å。
chain为VP数字字符串，segi为VP加编号，resi保留原残基编号，atom ID=源occupancy节点行+1（不是原DCD原子序号）。
例如可用PyMOL原生选择/标签（按实际编号调整）：

```pml
select site, rin_nodes and segi VP0 and resi 300
label site, segi + ":" + resn + resi
rin_edge 0, 300, 1, 301
save my_rin_view.pse
png my_rin_view.png, width=2400, height=1800, dpi=600, ray=1
```

rin_edge查询保存的出现次数、帧分母、占有率及源边索引；没有该边不推断未导出类别中的接触。
PSE保存当前画面；在新PyMOL进程中继续用rin_show/重新筛选，应重新run本脚本（自定义Python命令不随PSE持久化）。
脚本不清空用户会话；已存在同名对象时拒绝覆盖。再次加载另一份数据请使用新的会话。
CGO圆柱本身没有原子属性；用端点身份和rin_edge查数值。大图建议选择VP/残基后再制作图片。

rin_graph.json是标准库可读的精确节点/边/坐标数据，load_rin.py是可独立运行的加载脚本；无需原GRO/DCD或本项目安装。
residue_network.npz是无压缩、无损数值副本；xyz(N,3)保持源float32 Å，occupancy保留float64，次数int64。
node_i/j为当前节点行，source_node_indices/source_edge_indices为源occupancy行，source_topology_node_indices为拓扑CA行，atom_indices为GRO/DCD原子行，全部从0起。
metadata.json记录科学定义、源文件、选中帧、CLI命令、代码和输出SHA256；加载脚本校验JSON SHA256。
plot_style.rc是canonical样式快照；PyMOL沿用背景/前景色。PyMOL使用原生字体、光照、球/圆柱，不套用Matplotlib坐标轴设置；600dpi仅在显式png导出时指定。
运行时需要PyMOL。metadata中的complete表示数据导出完成，不代表已在当前机器通过PyMOL渲染验收。
''', encoding='utf-8')

    if contact_kind != "ca":
        readme = output / 'README.md'
        text = readme.read_text(encoding='utf-8').replace('rin_', 'rin_' + contact_kind + '_')
        text += '\n化学判据见 metadata.contact_definition；CA 仅定位残基，圆柱不是实际 D–A/O–N 原子连线，也不代表 CA 距离接触。\n不同层使用独立对象和命令前缀，可在同一会话加载各层；颜色区分 intra/inter，层由对象名称区分。\n'
        # The portable filenames retain their common names.
        text = text.replace('load_rin_' + contact_kind + '.py', 'load_rin.py').replace('rin_' + contact_kind + '_graph.json', 'rin_graph.json')
        if contact_kind in ('pi_pi', 'cation_pi'):
            text = text.replace('实际 D–A/O–N 原子连线', '用于几何判据的环中心／阳离子中心连线')
        readme.write_text(text, encoding='utf-8')
