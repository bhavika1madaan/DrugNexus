"""
DrugNexus -- interactive 3D knowledge-graph view
================================================

Builds browser-ready graph data from the frozen knowledge graph
(kg_triples.csv + entity_types.csv, built in Step 0) and renders it as an
interactive 3D force-directed graph (3d-force-graph, MIT licence, bundled in
assets/vendor so it works offline).

Two views:
  * "ddi"   the drug-drug interaction layer used by the Stage-3 safety check:
            51 drugs and their DrugBank interactions, coloured by mechanism.
  * "full"  the whole knowledge graph: patients, treatments, drugs and clinical
            attributes. Patient and treatment nodes are shown as anonymous
            points (no registry IDs), so no individual can be identified.

Display only: nothing here changes the data, models or rankings.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

VENDOR_JS = Path(__file__).resolve().parent / "assets" / "vendor" / "3d-force-graph.min.js"

# Validated dark-mode palette (dataviz validator: all checks pass on a dark surface).
DDI_COLORS = {"ddi_metabolism": "#338ced", "ddi_excretion": "#e76624",
              "ddi_serum_concentration": "#00a888", "ddi_other": "#d28e05"}
DDI_LABELS = {"ddi_metabolism": "Metabolism", "ddi_excretion": "Excretion",
              "ddi_serum_concentration": "Serum concentration", "ddi_other": "Other / unspecified"}
TYPE_STYLE = {   # colour, relative size, legend label
    "Drug": ("#338ced", 6.0, "Drug"),
    "Attribute": ("#00a888", 3.5, "Clinical attribute"),
    "Treatment": ("#d28e05", 1.2, "Treatment decision"),
    "Patient": ("#8a94a6", 1.0, "Registry patient (anonymous)"),
}
DDI_EDGE_COLOR = "#e76624"
CONTEXT_EDGE_COLOR = "#5b6b8c"
NEUTRAL_NODE = "#e8ecf4"

_ATTR_PREFIX = {"Stage_": "Stage ", "Hist_": "Histology: ", "EGFR_": "EGFR ", "ALK_": "ALK ",
                "Smoke_": "Smoking: ", "Sex_": "Sex: ", "Line_": "Treatment line ",
                "Class_": "Regimen class: ", "DClass_": "Drug class: ", "Resp_": "Response: "}
_RESP = {"RC": "complete response", "RP": "partial response", "EE": "stable disease",
         "PR": "progressive disease", "NE": "not evaluable", "NR": "NR"}


# Sequential blue ramp (palette steps 600 -> 100): on a dark surface, more interactions = brighter.
_BLUE_RAMP = ["#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]


def _blue_ramp(x: float) -> str:
    return _BLUE_RAMP[min(len(_BLUE_RAMP) - 1, int(max(0.0, x) * len(_BLUE_RAMP)))]


def _attr_label(e: str) -> str:
    for p, nice in _ATTR_PREFIX.items():
        if e.startswith(p):
            v = e[len(p):]
            if p == "Resp_":
                v = _RESP.get(v, v)
            return nice + v.replace("_", " ")
    return e.replace("_", " ")


def load_kg(root: str):
    root = Path(root)
    kg = pd.read_csv(root / "kg_triples.csv")
    et = pd.read_csv(root / "entity_types.csv").set_index("entity").entity_type.to_dict()
    ddi = pd.read_csv(root / "ddi_edges.csv")
    names = dict(zip(ddi.src.astype(str), ddi.drugA)) | dict(zip(ddi.dst.astype(str), ddi.drugB))
    for e, t in et.items():
        if t == "Drug" and e not in names:
            names[e] = e.replace("UNMAPPED__", "").replace("_", " ")
    drug_class = {r.src: _attr_label(r.dst).replace("Drug class: ", "")
                  for r in kg[kg.rel == "has_drug_class"].itertuples()}
    return kg, et, names, drug_class


def build_graph(root: str, view: str = "ddi") -> Dict:
    """Graph data for the browser: {'nodes': [...], 'links': [...], 'stats': {...}}."""
    kg, et, names, drug_class = load_kg(root)
    is_ddi = kg.rel.str.startswith("ddi_")
    if view == "ddi":
        edges = kg[is_ddi]
        drugs = sorted({e for e, t in et.items() if t == "Drug"})
        deg = pd.concat([edges.src, edges.dst]).value_counts()
        top = max(int(deg.max()), 1) if len(deg) else 1
        nodes = [{"id": d, "name": names.get(d, d), "type": "Drug",
                  "group": drug_class.get(d, "unclassified"), "deg": int(deg.get(d, 0)),
                  "color": _blue_ramp(int(deg.get(d, 0)) / top), "val": 1 + 0.12 * int(deg.get(d, 0))}
                 for d in drugs]
        links = [{"source": r.src, "target": r.dst, "rel": r.rel, "label": DDI_LABELS.get(r.rel, r.rel),
                  "color": DDI_COLORS.get(r.rel, DDI_EDGE_COLOR), "ddi": True} for r in edges.itertuples()]
        legend = [(DDI_COLORS[k], DDI_LABELS[k], "line") for k in DDI_COLORS]
        legend += [(_BLUE_RAMP[-1], "Drug (brighter = more interactions)", "dot")]
        stats = {"Drugs": len(drugs), "Interactions": len(links),
                 "Interaction types": int(edges.rel.nunique())}
    else:
        ents = sorted(et)
        deg = pd.concat([kg.src, kg.dst]).value_counts()
        nodes = []
        for e in ents:
            t = et[e]
            color, size, _ = TYPE_STYLE.get(t, ("#999999", 1.0, t))
            if t == "Drug":
                name = names.get(e, e)
            elif t == "Attribute":
                name = _attr_label(e)
            elif t == "Treatment":
                m = re.search(r"_L(\d+)$", e)
                name = f"Treatment decision (line {m.group(1)})" if m else "Treatment decision"
            else:
                name = "Registry patient"
            nodes.append({"id": e, "name": name, "type": t, "deg": int(deg.get(e, 0)),
                          "group": drug_class.get(e, ""), "color": color, "val": size})
        links = [{"source": r.src, "target": r.dst, "rel": r.rel,
                  "label": DDI_LABELS.get(r.rel, r.rel.replace("_", " ")),
                  "color": DDI_EDGE_COLOR if r.rel.startswith("ddi_") else CONTEXT_EDGE_COLOR,
                  "ddi": bool(r.rel.startswith("ddi_"))} for r in kg.itertuples()]
        legend = [(TYPE_STYLE[t][0], TYPE_STYLE[t][2], "dot") for t in ["Drug", "Attribute", "Treatment", "Patient"]]
        legend += [(DDI_EDGE_COLOR, "Drug-drug interaction", "line"), (CONTEXT_EDGE_COLOR, "Clinical context link", "line")]
        stats = {"Entities": len(nodes), "Triples": len(links), "Relation types": int(kg.rel.nunique())}
    return {"nodes": nodes, "links": links, "legend": legend, "stats": stats, "view": view}


# Patient-case highlight. Blue / aqua / orange are the first three palette slots, which pass the
# dataviz validator on all pairs on the dark surface; the shared-neighbour role uses the neutral ink,
# and every role also carries a direct text label, so identity never rests on colour alone.
CASE_COLORS = {"rec": "#338ced", "taken": "#00a888", "flag": "#e76624", "via": "#e8ecf4"}


def with_case(data: Dict, name2id: Dict[str, str], recs: list, prior: list, current: list,
              train_pairs: set, max_via: int = 6) -> Dict:
    """Add one patient's case to graph data from build_graph().

    recs    top recommendations: [{"rank", "regimen", "drugs", "flags"}], flags as from v4.ddi_flags()
    prior   drugs received in prior lines;  current: current medications
    train_pairs  the Stage-3 training DDI pairs (drug names); for every PREDICTED flag the shared
            neighbours in this graph are what produced its Adamic-Adar score, so they are shown.
    Display only: the flags themselves are taken as computed by the app, never recomputed here."""
    lower = {k.lower(): v for k, v in name2id.items()}

    def nid(n):
        return name2id.get(n) or lower.get(str(n).lower())

    node_ids = {n["id"] for n in data["nodes"]}
    roles: Dict[str, dict] = {}

    def role(name):
        i = nid(name)
        if i is None or i not in node_ids:
            return None
        return roles.setdefault(i, {"name": name, "ranks": [], "taken": [], "via": False})

    for d in prior:
        if (r := role(d)) is not None:
            r["taken"].append("prior line")
    for d in current:
        if (r := role(d)) is not None:
            r["taken"].append("current medication")
    for rec in recs:
        for d in rec["drugs"]:
            if (r := role(d)) is not None and rec["rank"] not in r["ranks"]:
                r["ranks"].append(rec["rank"])

    adj: Dict[str, set] = {}
    for a, b in train_pairs:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)

    flags: Dict[tuple, dict] = {}
    for rec in recs:
        for f in rec["flags"]:
            a, b = nid(f["drug"]), nid(f["other"])
            if a is None or b is None or a not in node_ids or b not in node_ids:
                continue
            key = tuple(sorted((a, b)))
            e = flags.setdefault(key, {"a": a, "b": b, "drug": f["drug"], "other": f["other"],
                                       "kind": f["kind"], "ranks": [], "via": [], "via_ids": []})
            if rec["rank"] not in e["ranks"]:
                e["ranks"].append(rec["rank"])
            if f["kind"] == "predicted" and not e["via"]:
                common = adj.get(f["drug"], set()) & adj.get(f["other"], set())
                # Adamic-Adar weight 1/log(degree): rarer shared neighbours count for more
                common = sorted(common, key=lambda n: (-1.0 / np.log(max(len(adj[n]), 2)), n))
                e["via"] = [n for n in common if nid(n) in node_ids][:max_via]
                e["via_ids"] = [nid(n) for n in e["via"]]

    via_pairs = set()
    for e in flags.values():
        for n in e["via"]:
            if (r := role(n)) is not None:
                r["via"] = True
            v = nid(n)
            via_pairs |= {tuple(sorted((v, e["a"]))), tuple(sorted((v, e["b"])))}

    links = [dict(l) for l in data["links"]]
    have = set()
    for l in links:
        k = tuple(sorted((l["source"], l["target"])))
        have.add(k)
        if k in flags:
            l["case"] = "flag"
        elif k in via_pairs and l.get("ddi"):
            l["case"] = "via"
    for k, e in flags.items():          # predicted flags are not recorded edges: draw them explicitly
        if k not in have:
            links.append({"source": e["a"], "target": e["b"], "rel": "predicted", "ddi": True,
                          "label": "Predicted interaction (flagged by the safety check)",
                          "color": CASE_COLORS["flag"], "case": "flag"})
    for k in via_pairs - have:
        links.append({"source": k[0], "target": k[1], "rel": "ddi", "ddi": True,
                      "label": "Recorded interaction", "color": CASE_COLORS["via"], "case": "via"})

    out = dict(data, links=links)
    out["case"] = {"roles": roles, "recs": [{"rank": r["rank"], "regimen": r["regimen"]} for r in recs],
                   "flags": list(flags.values()), "colors": CASE_COLORS}
    out["legend"] = [(CASE_COLORS["rec"], "Recommended drug (top regimens)", "dot"),
                     (CASE_COLORS["taken"], "Patient's drug (prior / current)", "dot"),
                     (CASE_COLORS["via"], "Shared neighbour behind a predicted flag", "dot"),
                     (CASE_COLORS["flag"], "Flagged interaction", "line")]
    out["stats"] = {"Recommended drugs": sum(1 for r in roles.values() if r["ranks"]),
                    "Patient's drugs": sum(1 for r in roles.values() if r["taken"]),
                    "Flagged interactions": len(flags)}
    return out


def graph_html(data: Dict, height: int = 620, focus: Optional[str] = None, title: str = "") -> str:
    """Self-contained HTML (library inlined, works offline) for st.iframe.
    If data carries a "case" (see with_case), that patient's drugs, flags and the shared
    neighbours behind predicted flags are highlighted, labelled and listed in a side panel."""
    lib = VENDOR_JS.read_text(encoding="utf-8")
    payload = json.dumps({"nodes": data["nodes"], "links": data["links"]})
    case = json.dumps(data.get("case"))
    legend = "".join(
        f'<div class="lg"><span class="sw {kind}" style="background:{c}"></span>{label}</div>'
        for c, label, kind in data["legend"])
    stats = "".join(f'<div class="st"><b>{v:,}</b><span>{k}</span></div>' for k, v in data["stats"].items())
    return f"""<!doctype html><html><head><meta charset="utf-8">
<style>
  html,body{{margin:0;height:100%;background:#050914;overflow:hidden;font-family:Inter,Segoe UI,system-ui,sans-serif}}
  #wrap{{position:relative;width:100%;height:{height}px;border-radius:14px;overflow:hidden;
        background:radial-gradient(ellipse at 50% 40%,#0d1830 0%,#070c1a 55%,#03060e 100%);
        box-shadow:inset 0 0 0 1px rgba(80,140,255,.18),0 0 32px rgba(40,110,255,.12)}}
  #g{{position:absolute;inset:0}}
  .panel{{position:absolute;z-index:5;background:rgba(8,14,30,.72);backdrop-filter:blur(6px);
         border:1px solid rgba(90,150,255,.22);border-radius:10px;color:#dfe6f3;font-size:12px;padding:10px 12px}}
  #legend{{top:12px;left:12px}} #stats{{top:12px;right:12px;display:flex;gap:16px}}
  #hint{{bottom:12px;left:12px;color:#9fb0cc;font-size:11px;padding:6px 10px}}
  #title{{bottom:12px;right:12px;color:#9fb0cc;font-size:11px;padding:6px 10px;letter-spacing:.06em;text-transform:uppercase}}
  #case{{top:84px;right:12px;width:270px;max-height:{height - 150}px;overflow:auto;display:none;
         scrollbar-width:thin;scrollbar-color:rgba(90,150,255,.35) transparent}}
  #case h4{{margin:2px 0 6px;font-size:10px;color:#9fb0cc;text-transform:uppercase;letter-spacing:.08em;font-weight:600}}
  #case .row{{padding:4px 6px;border-radius:6px;cursor:pointer;line-height:1.35}}
  #case .row:hover{{background:rgba(90,150,255,.14)}}
  #case .sub{{color:#9fb0cc;font-size:11px}} #case .sep{{height:8px}}
  .lg{{display:flex;align-items:center;gap:8px;margin:3px 0}}
  .sw{{display:inline-block;width:10px;height:10px;border-radius:50%;box-shadow:0 0 8px currentColor}}
  .sw.line{{width:18px;height:3px;border-radius:2px}}
  .st{{display:flex;flex-direction:column;align-items:flex-end}} .st b{{font-size:18px;color:#fff;font-weight:600}}
  .st span{{color:#9fb0cc;font-size:10px;text-transform:uppercase;letter-spacing:.08em}}
  #labels{{position:absolute;inset:0;pointer-events:none;z-index:4}}
  .nl{{position:absolute;transform:translate(-50%,-150%);white-space:nowrap;font-size:11px;color:#eef3ff;
       background:rgba(6,12,28,.78);border:1px solid rgba(120,160,255,.28);border-radius:6px;padding:2px 6px}}
  .nl i{{font-style:normal;color:#9fb0cc}} .nl.via{{font-size:10px;opacity:.8;padding:1px 5px}}
  .scene-tooltip{{background:rgba(6,12,28,.92)!important;border:1px solid rgba(90,150,255,.35);
                  border-radius:8px;padding:6px 9px!important;font-size:12px!important;color:#eef3ff!important}}
</style></head><body>
<div id="wrap"><div id="g"></div><div id="labels"></div>
  <div id="legend" class="panel">{legend}</div>
  <div id="stats" class="panel">{stats}</div>
  <div id="case" class="panel"></div>
  <div id="hint" class="panel">Drag to rotate &middot; scroll to zoom &middot; hover for details &middot; click a node to focus</div>
  <div id="title" class="panel">{title}</div>
</div>
<script>{lib}</script>
<script>
const data = {payload};
const CASE = {case};
const FOCUS = {json.dumps(focus)};
const el = document.getElementById('g');
const byId = Object.fromEntries(data.nodes.map(n => [n.id, n]));
const nbrs = {{}}, nodeLinks = {{}};
data.links.forEach(l => {{
  (nbrs[l.source] ||= new Set()).add(l.target); (nbrs[l.target] ||= new Set()).add(l.source);
  (nodeLinks[l.source] ||= new Set()).add(l); (nodeLinks[l.target] ||= new Set()).add(l);
}});
const roles = CASE ? CASE.roles : {{}};
const CC = CASE ? CASE.colors : {{}};
function caseColor(n) {{
  const r = roles[n.id]; if (!r) return null;
  return r.ranks.length ? CC.rec : (r.taken.length ? CC.taken : CC.via);
}}
let hiNodes = new Set(), hiLinks = new Set();
function setHighlight(id) {{
  hiNodes = new Set(); hiLinks = new Set();
  if (id && byId[id]) {{ hiNodes.add(id); (nbrs[id]||[]).forEach(x => hiNodes.add(x)); (nodeLinks[id]||[]).forEach(l => hiLinks.add(l)); }}
  G.nodeColor(G.nodeColor()).linkColor(G.linkColor()).linkWidth(G.linkWidth()).linkDirectionalParticles(G.linkDirectionalParticles());
}}
const dim = c => c + '33';
function baseNodeColor(n) {{ return CASE ? (caseColor(n) || '#2a3550') : n.color; }}
function baseLinkColor(l) {{ return !CASE ? l.color : (l.case === 'flag' ? CC.flag : (l.case === 'via' ? CC.via + '99' : '#131b2b')); }}
function baseLinkWidth(l) {{ return !CASE ? (l.ddi ? 0.6 : 0.15) : (l.case === 'flag' ? 2.4 : (l.case === 'via' ? 0.9 : 0.12)); }}
function baseParticles(l) {{ return !CASE ? (l.ddi ? 1 : 0) : (l.case === 'flag' ? 5 : (l.case === 'via' ? 1 : 0)); }}
function nodeTip(n) {{
  let s = `<b>${{n.name}}</b><br>${{n.type}}${{n.group ? ' &middot; ' + n.group : ''}}<br>${{n.deg}} connection${{n.deg === 1 ? '' : 's'}}`;
  const r = roles[n.id];
  if (r) {{
    if (r.ranks.length) s += `<br>In recommendation ${{r.ranks.map(k => '#' + k).join(', ')}}`;
    if (r.taken.length) s += `<br>Patient: ${{r.taken.join(', ')}}`;
    if (r.via) s += `<br>Shared neighbour behind a predicted flag`;
  }}
  return s;
}}
const G = ForceGraph3D({{ controlType: 'orbit' }})(el)
  .width(el.clientWidth).height({height})
  .backgroundColor('rgba(0,0,0,0)').showNavInfo(false)
  .graphData(data)
  .nodeRelSize(data.nodes.length > 300 ? 2.6 : 3)
  .nodeVal(n => roles[n.id] ? n.val * 1.6 + 6 : n.val).nodeResolution(18).nodeOpacity(0.95)
  .nodeColor(n => hiNodes.size && !hiNodes.has(n.id) ? dim(baseNodeColor(n)) : baseNodeColor(n))
  .nodeLabel(nodeTip)
  .linkColor(l => hiLinks.size && !hiLinks.has(l) ? '#1a2335' : baseLinkColor(l))
  .linkOpacity(0.55)
  .linkWidth(l => hiLinks.has(l) ? Math.max(1.6, baseLinkWidth(l)) : baseLinkWidth(l))
  .linkLabel(l => l.label)
  .linkDirectionalParticles(l => hiLinks.size ? (hiLinks.has(l) && l.ddi ? 4 : 0) : baseParticles(l))
  .linkDirectionalParticleWidth(l => hiLinks.has(l) || l.case === 'flag' ? 2.4 : 1.4)
  .linkDirectionalParticleSpeed(0.006)
  .linkDirectionalParticleColor(l => CASE ? baseLinkColor(l).slice(0, 7) : l.color)
  .onNodeHover(n => {{ el.style.cursor = n ? 'pointer' : null; if (!locked) setHighlight(n ? n.id : null); }})
  .onNodeClick(n => focusNode(n.id, true))
  .onBackgroundClick(() => {{ locked = false; setHighlight(null); }});
// spread the layout out so individual interactions are visible
G.d3Force('charge').strength(data.nodes.length > 300 ? -30 : -220);
G.d3Force('link').distance(l => l.ddi ? (data.nodes.length > 300 ? 40 : 70) : 18);
let locked = false;
function focusNode(id, lock) {{
  const n = byId[id]; if (!n || n.x === undefined) return;
  locked = !!lock; autoRotate = false; setHighlight(id);
  const d = 90, r = 1 + d / Math.hypot(n.x || 1, n.y || 1, n.z || 1);
  G.cameraPosition({{ x: n.x * r, y: n.y * r, z: n.z * r }}, n, 1400);
}}
// gentle auto-orbit until the user interacts (not in case mode: the camera frames the case instead)
let autoRotate = !CASE, angle = 0;
const dist = data.nodes.length > 300 ? 900 : 380;
G.cameraPosition({{ z: dist }});
setInterval(() => {{
  if (!autoRotate) return;
  angle += 0.0025;
  G.cameraPosition({{ x: dist * Math.sin(angle), z: dist * Math.cos(angle) }});
}}, 30);
el.addEventListener('pointerdown', () => autoRotate = false);
el.addEventListener('wheel', () => autoRotate = false);
window.addEventListener('resize', () => G.width(el.clientWidth));

// ---- patient case: floating labels on the case drugs + a clickable side panel
if (CASE) {{
  const esc = s => String(s).replace(/[&<>"]/g, c => ({{'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}})[c]);
  const box = document.getElementById('labels');
  const tags = Object.entries(roles).map(([id, r]) => {{
    const d = document.createElement('div'); d.className = 'nl';
    const bits = [];
    if (r.ranks.length) bits.push(r.ranks.map(k => '#' + k).join(' '));
    if (r.taken.length) bits.push(r.taken.includes('current medication') ? 'current' : 'prior');
    const pri = r.ranks.length ? 0 : (r.taken.length ? 1 : 2);
    if (pri === 2) d.classList.add('via');
    d.innerHTML = esc(byId[id].name) + (bits.length ? ` <i>${{esc(bits.join(' · '))}}</i>` : '');
    d.style.borderColor = caseColor(byId[id]);
    box.appendChild(d); return [byId[id], d, pri];
  }}).sort((x, y) => x[2] - y[2]);   // recommended first, then patient's drugs, then shared neighbours
  (function tick() {{
    const placed = [];   // de-clutter: a label that would overlap a higher-priority one is hidden
    for (const [n, d] of tags) {{
      if (n.x === undefined) continue;
      const p = G.graph2ScreenCoords(n.x, n.y, n.z);
      const w = d.offsetWidth || 80, h = d.offsetHeight || 18;
      const bx = [p.x - w / 2, p.y - 1.5 * h, p.x + w / 2, p.y - 0.5 * h];
      const clash = placed.some(q => bx[0] < q[2] && bx[2] > q[0] && bx[1] < q[3] && bx[3] > q[1]);
      const show = (!hiNodes.size || hiNodes.has(n.id)) && !clash;
      d.style.display = show ? '' : 'none';
      if (show) placed.push(bx);
      d.style.left = p.x + 'px'; d.style.top = p.y + 'px';
    }}
    requestAnimationFrame(tick);
  }})();

  const panel = document.getElementById('case'); panel.style.display = 'block';
  let h = '<h4>Top recommendations</h4>';
  for (const r of CASE.recs) {{
    const ids = Object.entries(roles).filter(([, v]) => v.ranks.includes(r.rank)).map(([k]) => k);
    h += `<div class="row" data-ids="${{ids.join(',')}}">#${{r.rank}} ${{esc(r.regimen)}}</div>`;
  }}
  h += '<div class="sep"></div><h4>Flagged interactions</h4>';
  if (!CASE.flags.length) h += '<div class="sub">None for these regimens and this patient\\'s drugs.</div>';
  for (const f of CASE.flags) {{
    const why = f.kind === 'predicted'
      ? 'predicted from the network' + (f.via.length ? ': both interact with ' + f.via.map(esc).join(', ') : '')
      : 'recorded in DrugBank';
    h += `<div class="row" data-ids="${{[f.a, f.b, ...f.via_ids].join(',')}}">${{esc(f.drug)}} &times; ${{esc(f.other)}}`
       + `<div class="sub">${{why}} &middot; affects ${{f.ranks.map(k => '#' + k).join(', ')}}</div></div>`;
  }}
  panel.innerHTML = h;
  panel.querySelectorAll('.row').forEach(row => row.addEventListener('click', () => {{
    const ids = row.dataset.ids.split(',').filter(Boolean); if (!ids.length) return;
    locked = true; autoRotate = false;
    hiNodes = new Set(ids); hiLinks = new Set();
    data.links.forEach(l => {{
      const s = l.source.id || l.source, t = l.target.id || l.target;
      if (hiNodes.has(s) && hiNodes.has(t)) hiLinks.add(l);
    }});
    G.nodeColor(G.nodeColor()).linkColor(G.linkColor()).linkWidth(G.linkWidth()).linkDirectionalParticles(G.linkDirectionalParticles());
    G.zoomToFit(1200, 120, n => hiNodes.has(n.id));
  }}));
  // frame the whole case once the layout has settled
  setTimeout(() => {{ if (!FOCUS && !locked) G.zoomToFit(1400, 90, n => !!roles[n.id]); }}, 2600);
}}
if (FOCUS) setTimeout(() => focusNode(FOCUS, true), 2600);
</script></body></html>"""


def write_standalone(root: str, out_dir: str) -> list:
    """Write both views as standalone HTML files (handy for slides or a browser check)."""
    out = []
    for view, title in [("ddi", "Drug interaction network"), ("full", "Full knowledge graph")]:
        p = Path(out_dir) / f"kg_{view}.html"
        p.write_text(graph_html(build_graph(root, view), title=title), encoding="utf-8")
        out.append(str(p))
    return out
