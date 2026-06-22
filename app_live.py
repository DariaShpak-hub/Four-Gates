import json, time, random
from collections import deque
import pandas as pd
import igraph as ig
import streamlit as st
import fourgate_core as core
from fourgate_core import modularity   # cheap: just Q, not the full metrics() (which also does lambda2)

# ----------------------------- stream utilities (reusable, UI-free) -----------------------------
def parse_logs_into_window(log_stream, active_edges,
                           time_key="timestamp", src_key="src_ip", dst_key="dest_ip"):
    """Parse JSON log strings into (timestamp, src, dst) tuples appended to active_edges (a deque)."""
    added = 0
    for log_entry in log_stream:
        try:
            data = json.loads(log_entry)
        except json.JSONDecodeError:
            continue
        log_time = data.get(time_key); source = data.get(src_key); target = data.get(dst_key)
        # explicit None check: a timestamp of 0 is valid and must not be dropped by a falsy test
        if log_time is not None and source and target and source != target:
            active_edges.append((log_time, source, target)); added += 1
    return added


def expire_window(active_edges, now, window_size):
    """Drop edges older than the window. Compares the OLDEST edge's timestamp = active_edges[0][0]."""
    removed = 0
    while active_edges and active_edges[0][0] < now - window_size:
        active_edges.popleft(); removed += 1
    return removed


def window_graph(active_edges):
    """Build an undirected igraph from the current window's edges (None if empty)."""
    edges_only = [(s, t) for _, s, t in active_edges]
    if not edges_only:
        return None
    nodes = list({n for e in edges_only for n in e})
    idx = {n: i for i, n in enumerate(nodes)}
    g = ig.Graph(n=len(nodes), edges=[(idx[s], idx[t]) for s, t in edges_only], directed=False)
    g.simplify(combine_edges="sum")
    return g

# ----------------------------- UI -----------------------------
st.set_page_config(page_title="Four-Gate Structural Collapse Detector", layout="wide")
st.sidebar.title("Four-Gate Detector")
app_mode = st.sidebar.radio("Operating mode", ["Offline (certified)", "Online (live monitor)"])
st.sidebar.markdown("---")

# ==========================================================================================
# MODE 1 — OFFLINE (the certified, gated path)
# ==========================================================================================
if app_mode == "Offline (certified)":
    st.title("Offline mode — retrospective four-gate validation")
    st.write("Upload an edge list to run the full, pre-registered pipeline. This is the certified path "
             "(for the complete column-mapping UI, use app.py).")
    edge_file = st.file_uploader("Edge list CSV", type=["csv"])
    node_file = st.file_uploader("Node attributes CSV (optional)", type=["csv"])
    shock = st.text_input("Shock / event date (YYYY-MM-DD)", "2022-02-24")
    c1, c2 = st.columns(2)
    win_start = c1.text_input("Window start", "2021-11-01")
    win_end   = c2.text_input("Window end", "2022-08-31")
    if st.button("▶ Run gated pipeline", type="primary"):
        if edge_file is None:
            st.warning("Upload an edge file first."); st.stop()
        def pick(cols, cands, default_i=0):
            low = {c.lower(): c for c in cols}
            for c in cands:
                if c in low: return low[c]
            return cols[default_i]
        edges = pd.read_csv(edge_file); cols = list(edges.columns)
        s = pick(cols, ["from_id","source","src","forwarded_from"])
        t = pick(cols, ["to_id","target","dst","channel_id"], 1)
        d = pick(cols, ["date","timestamp","time","created_at"])
        edges = edges.rename(columns={s:"source", t:"target", d:"date"})
        nodes = pd.read_csv(node_file) if node_file is not None else None
        cfg = dict(study_name="offline run", shock_date=shock, window_start=win_start, window_end=win_end,
                   g2_n_null=200, node_id_col=(list(nodes.columns)[0] if nodes is not None else None))
        try:
            with st.spinner("Running the four gates…"):
                results, figs = core.run_analysis(edges, nodes, cfg)
        except Exception as ex:
            st.error(f"Analysis failed: {ex}"); st.stop()
        st.subheader("Verdict"); st.json(results["verdict"])
        for k in ["trajectories","gates","heatmaps","asymmetry"]:
            if k in figs: st.pyplot(figs[k])

# ==========================================================================================
# MODE 2 — ONLINE (uncertified live monitor, non-blocking fragment)
# ==========================================================================================
elif app_mode == "Online (live monitor)":
    st.title("Online mode — real-time structural health")
    st.caption("⚠ Uncertified early-warning monitor — NOT a Gate-2 verdict. Raw modularity rises whenever "
               "the sliding window thins out, so a rising line here is a *trigger to run the gated offline "
               "analysis on this window*, not evidence of a real collapse. The four gates are retrospective "
               "by construction and cannot run at 1-second cadence.")

    ss = st.session_state
    ss.setdefault("streaming", False)
    ss.setdefault("active_edges", deque())
    ss.setdefault("mod_history", [])
    ss.setdefault("tick", 0)

    ss.window_size    = st.slider("Sliding window size (seconds)", 5, 60, 10)
    ss.alert_margin   = st.slider("Alert margin over recent baseline (modularity)", 0.0, 0.5, 0.15, 0.05)
    ss.ingest_rate    = st.slider("Simulated edges per tick", 1, 50, 12)

    c1, c2, c3 = st.columns(3)
    if c1.button("▶ Start", disabled=ss.streaming, use_container_width=True):
        ss.streaming = True; st.rerun()
    if c2.button("⏹ Stop", disabled=not ss.streaming, use_container_width=True):
        ss.streaming = False; st.rerun()
    if c3.button("↺ Reset", use_container_width=True):
        ss.active_edges = deque(); ss.mod_history = []; ss.tick = 0; ss.streaming = False; st.rerun()

    # The fragment owns its output region and re-renders itself every second WITHOUT
    # blocking the rest of the script (no time.sleep, no frozen widgets).
    @st.fragment(run_every="1s")
    def live_tick():
        ss = st.session_state
        if not ss.streaming:
            return
        now = time.time()
        # --- ingest (replace this block with a real socket/file tail + parse_logs_into_window) ---
        for _ in range(random.randint(1, max(ss.ingest_rate, 1))):
            s = f"Ch_{random.randint(1,20)}"; t = f"Ch_{random.randint(1,20)}"
            if s != t:
                ss.active_edges.append((now, s, t))
        # --- expire (FIXED: compare oldest edge's timestamp, not the deque object) ---
        expire_window(ss.active_edges, now, ss.window_size)

        g = window_graph(ss.active_edges)
        if g is None:
            st.info("Window empty — waiting for edges…"); return
        q, _ = modularity(g)                 # cheap per-tick: modularity only, no lambda2 eigendecomp
        ss.mod_history.append(q); ss.mod_history[:] = ss.mod_history[-50:]; ss.tick += 1

        a, b, c = st.columns(3)
        a.metric("Active nodes", g.vcount())
        b.metric("Active edges", g.ecount())
        c.metric("Modularity (segregation)", f"{q:.3f}")

        hist = ss.mod_history
        if len(hist) >= 10:
            base = sum(hist[:-5]) / max(len(hist[:-5]), 1)
            if q > base + ss.alert_margin:
                st.warning(f"⚠ Modularity {q:.3f} is {q-base:+.3f} above recent baseline ({base:.3f}). "
                           f"Trigger: run the **gated offline analysis** on this window to certify it isn't "
                           f"a window-thinning artifact.")
        st.line_chart(pd.DataFrame({"Modularity": hist}), height=240)
        st.caption(f"tick {ss.tick} · window {ss.window_size}s · edges in window {g.ecount()}")

    if ss.streaming:
        live_tick()
    elif ss.mod_history:
        st.line_chart(pd.DataFrame({"Modularity": ss.mod_history}), height=240)
        st.info(f"Stopped at tick {ss.tick}. Last modularity {ss.mod_history[-1]:.3f}. "
                f"Press Start to resume or Reset to clear.")
    else:
        st.info("Press **Start** to begin the live monitor.")
