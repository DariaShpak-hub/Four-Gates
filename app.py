"""
app.py — Four-Gate Structural Collapse Detector (Streamlit UI).

Run:  streamlit run app.py
Set "what this is for", map your columns, point at your data, and it runs the four gates,
the attribution overlay, and the H2/H3 tests, then shows a verdict with the kill conditions.

Domain-agnostic: works for Telegram/Twitter forward networks, brain networks, or any
temporal edge list with a shock/event date.
"""
import io, json
import numpy as np, pandas as pd, streamlit as st
import fourgate_core as core

st.set_page_config(page_title="Four-Gate Collapse Detector", layout="wide")

PRESETS = {
    "Communication network (Telegram / Twitter / forums)": dict(
        src=["from_id","source","src","forwarded_from","author","from_channel"],
        tgt=["to_id","target","dst","channel_id","reposter_id","to_channel"],
        dat=["date","datetime","timestamp","created_at","time"],
        hint="Edges = forwards / retweets / replies (directed). Bloc = a stance/side column to measure fragmentation BETWEEN."),
    "Brain / biological network (time-resolved)": dict(
        src=["region_i","source","node_i","roi_a"], tgt=["region_j","target","node_j","roi_b"],
        dat=["time","window","t","frame"], hint="Edges = functional/structural connections per time window."),
    "Generic temporal graph": dict(
        src=["source","src","u","from"], tgt=["target","dst","v","to"], dat=["date","time","timestamp","t"],
        hint="Any list of edges with a timestamp and an event/shock date."),
}
def guess(cols, cands, default=0):
    low={c.lower():c for c in cols}
    for c in cands:
        if c in low: return cols.index(low[c])
    return default

st.title("Four-Gate Structural Collapse Detector")
st.caption("Certifies whether a real integration→segregation collapse occurred (structure axis), "
           "and overlays INDEPENDENT attribution markers you supply (attribution axis). "
           "It never infers attribution from network shape, and never treats stance as attribution.")

# ---------------- sidebar: study + parameters ----------------
with st.sidebar:
    st.header("1 · What is this study?")
    study_name = st.text_input("Study name / what this is for", "Untitled collapse study")
    preset = st.selectbox("Domain preset", list(PRESETS.keys()))
    p = PRESETS[preset]; st.caption(p["hint"])

    st.header("4 · Event & windowing")
    shock_date = st.text_input("Shock / event date (YYYY-MM-DD)", "2022-02-24")
    c1,c2 = st.columns(2)
    window_start = c1.text_input("Window start", "2021-11-01")
    window_end   = c2.text_input("Window end", "2022-08-31")
    bin_days = st.slider("Time-bin size (days)", 1, 30, 7)
    d_min = st.slider("Min activity per node (d_min)", 1, 50, 5)
    weighted = st.checkbox("Weighted edges for topology", value=False)
    speed = st.radio("Gate 2 null ensemble", ["Quick (150)","Standard (500)","Pre-registered (1000)"], index=1)
    n_null = {"Quick (150)":150,"Standard (500)":500,"Pre-registered (1000)":1000}[speed]
    with st.expander("Advanced thresholds"):
        g2_thresh = st.number_input("Gate 2 z threshold", value=1.64, step=0.1)
        g4_min_dec = st.number_input("Gate 4 min plateau (decades)", value=1.0, step=0.5)
        h3_margin  = st.number_input("H3 structural margin (rel.)", value=0.15, step=0.05)

st.divider()
colL, colR = st.columns(2)

# ---------------- edges ----------------
with colL:
    st.subheader("2 · Edges (the network)")
    e_mode = st.radio("Edges source", ["Upload CSV","Local file path"], horizontal=True, key="emode")
    edges_file = edges_path = None
    if e_mode=="Upload CSV":
        edges_file = st.file_uploader("Edge list CSV", type=["csv"], key="eup")
    else:
        edges_path = st.text_input("Path to edges CSV (use this for large files, e.g. the 18M-row forwards file)", "")
    e_cols=None
    try:
        if edges_file is not None:
            e_head=pd.read_csv(edges_file, nrows=5); edges_file.seek(0); e_cols=list(e_head.columns)
        elif edges_path:
            e_head=pd.read_csv(edges_path, nrows=5); e_cols=list(e_head.columns)
    except Exception as ex:
        st.error(f"Could not read edges header: {ex}")
    if e_cols:
        src_col=st.selectbox("Source column (origin)", e_cols, index=guess(e_cols,p["src"]))
        tgt_col=st.selectbox("Target column (receiver / re-poster)", e_cols, index=guess(e_cols,p["tgt"],1))
        dat_col=st.selectbox("Timestamp column", e_cols, index=guess(e_cols,p["dat"]))

# ---------------- nodes / attribution ----------------
with colR:
    st.subheader("3 · Node attributes (optional)")
    st.caption("Bloc = groups to measure fragmentation BETWEEN (structure). "
               "Attribution = INDEPENDENT coordination / state-linkage markers (NOT stance, NOT topology).")
    n_mode = st.radio("Nodes source", ["None","Upload CSV","Local file path"], horizontal=True, key="nmode")
    nodes_file=nodes_path=None
    if n_mode=="Upload CSV": nodes_file=st.file_uploader("Node attributes CSV", type=["csv"], key="nup")
    elif n_mode=="Local file path": nodes_path=st.text_input("Path to nodes CSV","")
    n_cols=None
    try:
        if nodes_file is not None:
            n_head=pd.read_csv(nodes_file,nrows=5); nodes_file.seek(0); n_cols=list(n_head.columns)
        elif nodes_path:
            n_head=pd.read_csv(nodes_path,nrows=5); n_cols=list(n_head.columns)
    except Exception as ex:
        st.error(f"Could not read nodes header: {ex}")
    node_id_col=bloc_col=None; attribution_cols=[]
    if n_cols:
        node_id_col=st.selectbox("Node ID column", n_cols, index=guess(n_cols,["id","peer_id","node","channel_id"]))
        bloc_col=st.selectbox("Bloc / side column (structure axis, optional)", ["(none)"]+n_cols)
        bloc_col=None if bloc_col=="(none)" else bloc_col
        attribution_cols=st.multiselect("Attribution columns (independent markers only)", n_cols)
        if attribution_cols:
            st.warning("Reminder: attribution must be INDEPENDENT of topology and must measure coordination / "
                       "inauthenticity / state-linkage — never stance, content, or a Leiden cluster. "
                       "Using a 'side'/'score'/'cluster' column here invalidates H2/H3.")

st.divider()
run = st.button("▶  Run four-gate analysis", type="primary", use_container_width=True)

# ---------------- run ----------------
if run:
    if not e_cols:
        st.error("Provide an edges file first."); st.stop()
    cfg=dict(study_name=study_name, shock_date=shock_date, window_start=window_start, window_end=window_end,
             bin_days=bin_days, d_min=d_min, weighted=weighted, g2_n_null=n_null, g2_z_thresh=g2_thresh,
             g4_min_decades=g4_min_dec, h3_struct_margin=h3_margin,
             node_id_col=node_id_col, bloc_col=bloc_col, attribution_cols=attribution_cols)
    try:
        with st.spinner("Loading data…"):
            edges=pd.read_csv(edges_file if edges_file is not None else edges_path)
            edges=edges.rename(columns={src_col:"source",tgt_col:"target",dat_col:"date"})
            nodes=None
            if n_cols: nodes=pd.read_csv(nodes_file if nodes_file is not None else nodes_path)
        bar=st.progress(0.0,"starting"); 
        def prog(f,m): bar.progress(min(f,1.0),m)
        results,figs=core.run_analysis(edges,nodes,cfg,progress=prog)
        bar.progress(1.0,"done")
    except Exception as ex:
        st.error(f"Analysis failed: {ex}"); st.stop()

    v=results["verdict"]
    st.header(f"Verdict — {results['study']}")
    st.caption(f"{results['n_active_nodes']:,} active nodes · {results['n_slices']} time slices · primary metric: {results['primary_metric']}")
    def badge(col,label,val):
        if val is True: col.success(f"✓ {label}")
        elif val is False: col.error(f"✗ {label}")
        else: col.info(f"– {label} (n/a)")
    cols=st.columns(4)
    badge(cols[0],"Gate 1 multi-probe",v["gate1"]); badge(cols[1],"Gate 2 null divergence",v["gate2"])
    badge(cols[2],"Gate 3 ITS",v["gate3"]); badge(cols[3],"Gate 4 scale-invariance",v["gate4"])
    cols=st.columns(3)
    badge(cols[0],"H1 REAL COLLAPSE",v["H1_real_collapse"])
    badge(cols[1],"H2 attribution asymmetry",v["H2_asymmetry"])
    badge(cols[2],"H3 same-shape/diff-cause",v["H3_same_shape_diff_cause"])
    if "KILL" in v: st.error("KILL CONDITION — "+v["KILL"])
    elif v["H1_real_collapse"]: st.success("All four gates cleared: the collapse is certified non-artifactual at its scale.")

    st.subheader("Structure axis"); st.pyplot(figs["trajectories"])
    st.pyplot(figs["gates"])
    if "heatmaps" in figs:
        st.subheader("Outcome heatmaps")
        st.caption("Bloc×bloc forwarding before/after the shock (off-diagonal = cross-bloc bridging), "
                   "the composition shift over time, and all structure probes z-scored "
                   "(a simultaneous color flip at the shock is Gate 1).")
        st.pyplot(figs["heatmaps"])
    if "asymmetry" in figs:
        st.subheader("Attribution overlay"); st.pyplot(figs["asymmetry"])
        if results["H3_pairs"]:
            st.write("**H3 — same structure, different attribution (top pairs):**")
            st.dataframe(pd.DataFrame(results["H3_pairs"]))
        if results["H2"]:
            st.write("**H2 — attribution concentration:**")
            st.dataframe(pd.DataFrame(results["H2"]).T)
    if results["community_table"]:
        st.subheader("Communities (representative post-shock slice)")
        st.dataframe(pd.DataFrame(results["community_table"]))

    st.download_button("⬇ Download results.json",
        data=json.dumps(results,indent=2,default=str), file_name="results.json", mime="application/json")
