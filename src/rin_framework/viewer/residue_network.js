/* Offline renderer. Pure selection/projection functions are also testable in Node. */
(function () {
  "use strict";
  function parseIds(text, available, label) {
    if (!text.trim() || text.trim().toLowerCase() === "all") return new Set(available);
    const result = new Set(), valid = new Set(available);
    for (const token of text.trim().split(/[+\s,，]+/)) {
      const match = /^(\d+)(?:-(\d+))?$/.exec(token);
      if (!match) throw Error(`${label}: invalid selection ${token}`);
      const lo = Number(match[1]), hi = Number(match[2] ?? match[1]);
      if (!Number.isSafeInteger(lo) || !Number.isSafeInteger(hi) || hi < lo || hi - lo > 1000000) throw Error(`${label}: invalid range`);
      for (let id = lo; id <= hi; id++) {
        if (!valid.has(id)) throw Error(`${label} ${id} is absent from the export`);
        result.add(id);
      }
    }
    return result;
  }
  function selectGraph(data, options) {
    const vpSet = parseIds(options.vps, data.subunits, "VP");
    const availableResidues = data.resids.filter((r, i) => vpSet.has(data.subunits[i]));
    const resSet = parseIds(options.residues, availableResidues, "Residue");
    if (options.residues.trim() && options.residues.trim().toLowerCase() !== "all") {
      const present = new Map([...vpSet].map(vp=>[vp,new Set()]));
      for (let i=0;i<data.resids.length;i++) if(vpSet.has(data.subunits[i]))present.get(data.subunits[i]).add(data.resids[i]);
      for (const vp of vpSet) for (const r of resSet) if(!present.get(vp).has(r))throw Error(`Residue ${r} is absent from exported VP ${vp}`);
    }
    const allowed = data.contact_mode === "both" ? ["intra", "inter", "both"] : [data.contact_mode];
    const mode = options.mode === "auto" ? (vpSet.size === 1 ? "intra" : data.contact_mode) : options.mode;
    if (!allowed.includes(mode)) throw Error(`Export contains ${data.contact_mode} contacts; cannot restore ${mode}`);
    if (mode === "inter" && vpSet.size < 2) throw Error("Inter contacts require at least two VPs");
    if (vpSet.size === 1 && mode === "both") throw Error("Select Auto or Intra for a single VP");
    const threshold = options.threshold;
    if (typeof threshold !== "number" || !Number.isFinite(threshold) || threshold < 0 || threshold > 1) throw Error("Occupancy must be between 0 and 1");
    const nodes = [], mask = new Uint8Array(data.resids.length);
    for (let i = 0; i < data.resids.length; i++) if (vpSet.has(data.subunits[i]) && resSet.has(data.resids[i])) { nodes.push(i); mask[i] = 1; }
    if (!nodes.length) throw Error("No residues selected");
    const edges = [], trace = []; let totalEdges = 0, intra = 0, appearances = 0;
    for (let e = 0; e < data.node_i.length; e++) {
      if (!mask[data.node_i[e]] || !mask[data.node_j[e]]) continue;
      if (mode !== "both" && data.is_intra[e] !== (mode === "intra")) continue;
      totalEdges++;
      if (data.occupancy[e] < threshold) continue;
      edges.push(e); intra += Number(data.is_intra[e]); appearances += data.frames_present[e];
    }
    for (let k = 0; k < data.trace_i.length; k++) if (mask[data.trace_i[k]] && mask[data.trace_j[k]]) trace.push(k);
    return {nodes, edges, trace, mask, totalEdges, intra, inter:edges.length-intra, appearances, mode, vps:[...vpSet].sort((a,b)=>a-b)};
  }
  function layout(xyz, nodes) {
    const lo = [Infinity,Infinity,Infinity], hi = [-Infinity,-Infinity,-Infinity];
    for (const i of nodes) for (let d = 0; d < 3; d++) { lo[d] = Math.min(lo[d],xyz[i][d]); hi[d] = Math.max(hi[d],xyz[i][d]); }
    const center = lo.map((x,d)=>(x+hi[d])/2);
    let radius = 1;
    for (const i of nodes) radius = Math.max(radius,Math.hypot(...xyz[i].map((x,d)=>x-center[d])));
    return {center,radius};
  }
  function project(xyz, center, yaw, pitch, scale, width, height) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    return xyz.map(p => {
      const x=p[0]-center[0], y=p[1]-center[1], z=p[2]-center[2];
      const xx=cy*x+sy*z, zz=-sy*x+cy*z;
      return [width/2+scale*xx,height/2-scale*(cp*y-sp*zz),sp*y+cp*zz];
    });
  }
  function segmentDistance(x,y,a,b) {
    const dx=b[0]-a[0],dy=b[1]-a[1],den=dx*dx+dy*dy;
    const t=den ? Math.max(0,Math.min(1,((x-a[0])*dx+(y-a[1])*dy)/den)) : 0;
    return Math.hypot(x-a[0]-t*dx,y-a[1]-t*dy);
  }
  if (typeof module !== "undefined" && module.exports) { module.exports={parseIds,selectGraph,layout,project,segmentDistance}; return; }

  const data = JSON.parse(document.getElementById("rin-data").textContent);
  const el = id => document.getElementById(id), canvas = el("scene"), ctx = canvas.getContext("2d");
  document.body.style.fontFamily = data.style.fonts.map(f=>JSON.stringify(f)).join(",");
  document.documentElement.style.setProperty("--ink",data.style.foreground);
  document.documentElement.style.setProperty("--paper",data.style.background);
  const palette = vp => `hsl(${(210+vp*137.508)%360} 57% 43%)`;
  const name = i => `VP${data.subunits[i]} · ${data.resnames[i]}${data.resids[i]}`;
  const initial = data.initial_view || {};
  if (data.initial_view) {
    document.body.classList.add("code-view");
    el("syntax").textContent=`VPs: ${initial.vps || "all"} · Residues: ${initial.residues || "all"} · Mode: ${initial.mode} · Minimum occupancy: ${initial.threshold} · Trace: ${initial.trace ? "on" : "off"}. Edit the notebook cell and rerun to change these settings.`;
  }
  let options={vps:initial.vps ?? "",residues:initial.residues ?? "",mode:initial.mode ?? "auto",threshold:initial.threshold ?? 0}, graph, bounds;
  for (const key of ["vps","residues","mode","threshold"]) el(key).value=options[key];
  el("threshold-range").value=options.threshold;
  el("trace").checked=initial.trace ?? true;
  let yaw=.45,pitch=-.2,zoom=1,projected=[], nodeRadius=3,selected=null,drawPending=false;
  const error = message => { el("error").textContent=message; };
  el("provenance").textContent=`${data.branch} · CA ≤ ${data.contact_definition.cutoff_angstrom_inclusive} Å · ${data.frame_count} frames · ${data.time_ns[0]}–${data.time_ns.at(-1)} ns · ${data.resids.length.toLocaleString()} exported residues`;
  el("reference-note").textContent=`Reference: frame ${data.reference_frame} (${data.reference_time_ns} ns). Edges summarize the whole analysis window; they need not coexist in this frame. Line lengths are not average distances.`;
  for (const option of el("mode").options) if (option.value !== "auto" && data.contact_mode !== "both" && option.value !== data.contact_mode) option.disabled=true;
  function updateStatus() {
    el("status").textContent=`${graph.vps.length} VPs · ${graph.nodes.length.toLocaleString()} residues / CA · ${graph.edges.length.toLocaleString()} / ${graph.totalEdges.toLocaleString()} contacts (intra ${graph.intra.toLocaleString()} / inter ${graph.inter.toLocaleString()}) · occupancy ≥ ${options.threshold}`;
    canvas.setAttribute("aria-label",`3D residue network: ${graph.nodes.length} nodes, ${graph.edges.length} visible contacts. Drag or use arrow keys to rotate; scroll or use plus/minus to zoom.`);
  }
  function resetCamera() { yaw=.45; pitch=-.2; zoom=1; requestDraw(); }
  function apply(next, refit=true) {
    try {
      const nextGraph=selectGraph(data,next);
      options={...next}; graph=nextGraph;
      if (refit || !bounds) { bounds=layout(data.xyz,graph.nodes); resetCamera(); }
      selected=null; el("details").textContent="Click a node or edge to inspect residue identity and contact occupancy."; el("neighbors").replaceChildren();
      updateStatus(); error("");
      el("legend").replaceChildren();
      if (graph.vps.length <= 12) for (const vp of graph.vps) {
        const item=document.createElement("span"),dot=document.createElement("span");
        item.className="key"; dot.className="dot";dot.style.backgroundColor=palette(vp);
        item.append(dot,document.createTextNode(`VP${vp}`));el("legend").append(item);
      } else el("legend").textContent=`${graph.vps.length} VPs displayed. Click a residue to identify its VP; select fewer VPs to show a color legend.`;
      requestDraw(); return true;
    } catch(e) { error(e.message); return false; }
  }
  function requestDraw() { if (!drawPending) { drawPending=true; requestAnimationFrame(draw); } }
  function stroke(a,b,width,color,dashed=false) {
    ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.lineWidth=width;ctx.strokeStyle=color;
    ctx.setLineDash(dashed?[3,3]:[]);ctx.stroke();
  }
  function draw() {
    drawPending=false;
    if (!graph) return;
    const box=canvas.getBoundingClientRect(),w=box.width,h=box.height,dpr=window.devicePixelRatio||1;
    if (canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)) { canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr); }
    ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);ctx.fillStyle=data.style.background;ctx.fillRect(0,0,w,h);
    const scale=Math.min(w,h)*.43/bounds.radius*zoom;
    projected=project(data.xyz,bounds.center,yaw,pitch,scale,w,h);
    nodeRadius=graph.nodes.length>5000?1.65:3.1;
    if (el("trace").checked) for (const k of graph.trace) stroke(projected[data.trace_i[k]],projected[data.trace_j[k]],.8,"rgba(120,130,140,.32)",true);
    ctx.setLineDash([]);
    // Contacts are a neutral overlay. Nodes are depth sorted for structural cues.
    for (const e of graph.edges) stroke(projected[data.node_i[e]],projected[data.node_j[e]],.5+2.5*data.occupancy[e],"rgba(65,75,85,.44)");
    const order=graph.nodes.slice().sort((a,b)=>projected[a][2]-projected[b][2]);
    for (const i of order) {
      const [x,y,z]=projected[i];if(x< -8||y< -8||x>w+8||y>h+8)continue;
      ctx.globalAlpha=.5+.5*Math.max(0,Math.min(1,(z/bounds.radius+1)/2));
      ctx.fillStyle=palette(data.subunits[i]);ctx.beginPath();ctx.arc(x,y,nodeRadius,0,2*Math.PI);ctx.fill();
    }
    ctx.globalAlpha=1;
    if (selected) {
      const ids=selected.kind==="node"?[selected.index]:[data.node_i[selected.index],data.node_j[selected.index]];
      if(selected.kind==="edge")stroke(projected[ids[0]],projected[ids[1]],3.5,"#161a20");
      for(const i of ids) {
        const [x,y]=projected[i];ctx.strokeStyle="#161a20";ctx.lineWidth=1.5;ctx.beginPath();ctx.arc(x,y,nodeRadius+3,0,Math.PI*2);ctx.stroke();
        // Near-contact endpoints overlap on screen; their two identities belong
        // in the detail panel. Only an individually selected node gets a label.
        if (selected.kind === "node") {
          ctx.font=`13px ${document.body.style.fontFamily}`;const text=name(i),tw=ctx.measureText(text).width;
          const tx=Math.max(4,Math.min(w-tw-8,x+9)),ty=Math.max(20,Math.min(h-6,y-9));
          ctx.fillStyle=data.style.background;ctx.fillRect(tx-2,ty-14,tw+5,18);ctx.fillStyle=data.style.foreground;ctx.fillText(text,tx,ty);
        }
      }
    }
    ctx.font=`12px ${document.body.style.fontFamily}`;ctx.fillStyle=data.style.foreground;
    const length=10**Math.floor(Math.log10(80/scale)),pixels=length*scale;
    stroke([18,h-24],[18+pixels,h-24],1.5,data.style.foreground);
    ctx.fillText(`${length} Å`,18,h-32);
  }
  function edgeDetails(e) {
    selected={kind:"edge",index:e};el("neighbors").replaceChildren();
    el("details").textContent=`${name(data.node_i[e])}\n↔ ${name(data.node_j[e])}\n${data.is_intra[e]?"intra · within VP":"inter · between VPs"}\nPresent in ${data.frames_present[e]} / ${data.frame_count} frames\nOccupancy ${(100*data.occupancy[e]).toFixed(3)}%\nSource edge row ${data.source_edge_indices[e]}`;
    requestDraw();
  }
  function nodeDetails(i) {
    selected={kind:"node",index:i};
    const incident=graph.edges.filter(e=>data.node_i[e]===i||data.node_j[e]===i);
    el("details").textContent=`${name(i)}\nCA atom index ${data.atom_indices[i]}\nOccupancy node row ${data.source_node_indices[i]}\n${incident.length} visible incident edges\nReference coordinates (${data.xyz[i].map(x=>x.toFixed(3)).join(", ")}) Å`;
    el("neighbors").replaceChildren();
    for(const e of incident) {
      const j=data.node_i[e]===i?data.node_j[e]:data.node_i[e],li=document.createElement("li"),button=document.createElement("button");
      button.type="button";button.textContent=`${name(j)} · ${(data.occupancy[e]*100).toFixed(2)}%`;
      button.addEventListener("click",()=>edgeDetails(e));li.append(button);el("neighbors").append(li);
    }
    requestDraw();
  }
  function pick(x,y) {
    let hit=-1,bestZ=-Infinity;
    for(const i of graph.nodes) if(Math.hypot(projected[i][0]-x,projected[i][1]-y)<=nodeRadius+3 && projected[i][2]>bestZ){hit=i;bestZ=projected[i][2];}
    if(hit>=0){nodeDetails(hit);return;}
    let edge=-1,distance=5;
    for(const e of graph.edges) { const d=segmentDistance(x,y,projected[data.node_i[e]],projected[data.node_j[e]]);if(d<distance){distance=d;edge=e;} }
    if(edge>=0)edgeDetails(edge);
  }
  let drag=null;
  canvas.addEventListener("pointerdown",e=>{if(e.button!==0)return;canvas.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,startX:e.clientX,startY:e.clientY,moved:false};});
  canvas.addEventListener("pointermove",e=>{
    if(!drag)return;
    if(Math.hypot(e.clientX-drag.startX,e.clientY-drag.startY)>3)drag.moved=true;
    if(drag.moved){yaw+=(e.clientX-drag.x)*.009;pitch+=(e.clientY-drag.y)*.009;requestDraw();}
    drag.x=e.clientX;drag.y=e.clientY;
  });
  canvas.addEventListener("pointerup",e=>{if(!drag)return;const moved=drag.moved;drag=null;canvas.releasePointerCapture(e.pointerId);if(!moved){const b=canvas.getBoundingClientRect();pick(e.clientX-b.left,e.clientY-b.top);}});
  canvas.addEventListener("pointercancel",()=>{drag=null;});
  function zoomBy(factor){zoom=Math.max(.1,Math.min(30,zoom*factor));requestDraw();}
  canvas.addEventListener("wheel",e=>{e.preventDefault();zoomBy(Math.exp(-e.deltaY*.001));},{passive:false});
  canvas.addEventListener("keydown",e=>{
    if(e.key==="ArrowLeft")yaw-=.12;else if(e.key==="ArrowRight")yaw+=.12;else if(e.key==="ArrowUp")pitch-=.12;else if(e.key==="ArrowDown")pitch+=.12;
    else if(e.key==="+"||e.key==="=")zoomBy(1.2);else if(e.key==="-")zoomBy(1/1.2);else return;e.preventDefault();requestDraw();
  });
  el("filters").addEventListener("submit",e=>{e.preventDefault();apply({vps:el("vps").value,residues:el("residues").value,mode:el("mode").value,threshold:options.threshold});});
  el("threshold").addEventListener("input",()=>{
    if(!el("threshold").value.trim()){error("Enter an occupancy between 0 and 1");return;}
    const value=Number(el("threshold").value);if(apply({...options,threshold:value},false))el("threshold-range").value=value;
  });
  el("threshold-range").addEventListener("input",()=>{const value=Number(el("threshold-range").value);if(apply({...options,threshold:value},false))el("threshold").value=value;});
  el("trace").addEventListener("change",requestDraw);
  el("reset").addEventListener("click",resetCamera);
  el("zoom-in").addEventListener("click",()=>zoomBy(1.2));el("zoom-out").addEventListener("click",()=>zoomBy(1/1.2));
  el("locate-form").addEventListener("submit",e=>{
    e.preventDefault();const match=/^(\d+):(\d+)$/.exec(el("locate").value.trim());
    if(!match){error("Enter VP:residue, e.g. 0:450");return;}
    const i=graph.nodes.find(i=>data.subunits[i]===Number(match[1])&&data.resids[i]===Number(match[2]));
    if(i===undefined){error("Residue is outside the current view");return;}error("");nodeDetails(i);
  });
  el("save-view").addEventListener("click",()=>{
    const state={schema_version:1,dataset_signature:data.dataset_signature,options,camera:{yaw,pitch,zoom},trace:el("trace").checked};
    const url=URL.createObjectURL(new Blob([JSON.stringify(state,null,2)+"\n"],{type:"application/json"}));
    const a=document.createElement("a");a.href=url;a.download="rin-view-settings.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  });
  el("load-view").addEventListener("change",async()=>{
    try {
      const file=el("load-view").files[0];if(!file)return;if(file.size>65536)throw Error("View settings file is too large");
      const state=JSON.parse(await file.text()),c=state.camera,o=state.options;
      if(state.schema_version!==1||state.dataset_signature!==data.dataset_signature)throw Error("View settings belong to a different dataset");
      if(!c||![c.yaw,c.pitch,c.zoom].every(Number.isFinite)||c.zoom<.1||c.zoom>30||Math.abs(c.yaw)>1e6||Math.abs(c.pitch)>1e6)throw Error("Invalid camera settings");
      if(!o||![o.vps,o.residues,o.mode].every(v=>typeof v==="string")||typeof state.trace!=="boolean")throw Error("Invalid view selection");
      if(!apply(o))return;
      for(const key of ["vps","residues","mode","threshold"])el(key).value=o[key];el("threshold-range").value=o.threshold;
      yaw=c.yaw;pitch=c.pitch;zoom=c.zoom;el("trace").checked=state.trace;requestDraw();
    }catch(e){error(e.message);}
  });
  new ResizeObserver(requestDraw).observe(canvas);
  apply(options);
}());
