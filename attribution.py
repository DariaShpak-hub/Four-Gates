"""
attribution.py — produce INDEPENDENT attribution markers for the four-gate pipeline.

These are the signals H2/H3 need, kept independent of the forward-network *topology*:
  1. creation_burst   — channels born in anomalous creation spikes (from channels.csv dates ONLY).
  2. coordination_score — co-forwarding synchrony: channels that repeatedly forward the SAME
                          original post within seconds of each other (behavioural coordination).
  3. merge_registry   — flag channels appearing in an external state/IO list you trust.

Output: an enriched channels CSV with columns [burst, coord_score, registry_flag] that you then map
as `attribution_cols` in the app. NONE of these uses the forward-graph community structure, so they
do not contaminate the structure axis.

Honesty note: creation_burst and registry are fully independent of topology. coordination_score is
*behavioural* (synchrony of forwarding), distinct from network position but still derived from
forwarding activity — the strongest fully-independent signal remains an external registry.
"""
from __future__ import annotations
import pandas as pd, numpy as np
from collections import defaultdict

# ----------------------------------------------------------------------
def creation_burst(ch, id_col="id", date_col="date",
                   baseline=("2018-01-01","2021-01-01"), z_thresh=3.0, factor=5.0):
    """Flag channels created in weeks where creation count is anomalously high vs a quiet baseline."""
    d = pd.to_datetime(ch[date_col], errors="coerce", utc=True).dt.tz_localize(None)
    wk = d.dt.to_period("W")
    counts = wk.value_counts().sort_index()
    starts = counts.index.to_timestamp()
    base = counts[(starts >= pd.Timestamp(baseline[0])) & (starts < pd.Timestamp(baseline[1]))]
    mu, sd = base.mean(), base.std()
    z = (counts - mu) / (sd + 1e-9)
    burst_weeks = set(counts.index[(counts > mu*factor) | (z > z_thresh)])
    out = ch.copy()
    out["burst"] = wk.isin(burst_weeks).astype(int)
    info = dict(baseline_mean=float(mu), baseline_sd=float(sd),
                n_burst_weeks=len(burst_weeks), n_flagged=int(out["burst"].sum()),
                top_weeks=[str(w) for w in counts[counts.index.isin(burst_weeks)].sort_values(ascending=False).head(6).index])
    return out, info

# ----------------------------------------------------------------------
def _auto(cols, cands):
    low={c.lower():c for c in cols}
    for c in cands:
        if c in low: return low[c]
    return None

def coordination_score(fwd, forwarder_col=None, orig_chan_col=None, orig_msg_col=None, date_col=None,
                       dt_sec=300, max_group=500):
    """Co-forwarding synchrony. weight(a,b) = #times a,b forwarded the same original post within dt_sec.
    coord_score(channel) = co-forward strength normalised by the channel's forwarding activity."""
    cols=list(fwd.columns)
    forwarder_col = forwarder_col or _auto(cols,["to_id","channel_id","reposter_id","forwarder","to_channel"])
    orig_chan_col = orig_chan_col or _auto(cols,["from_id","forwarded_from","orig_channel","source","from_channel"])
    orig_msg_col  = orig_msg_col  or _auto(cols,["orig_msg_id","forwarded_msg_id","original_message_id","msg_id","post_id"])
    date_col      = date_col      or _auto(cols,["date","datetime","timestamp","created_at","time"])
    if not forwarder_col or not orig_chan_col or not date_col:
        raise ValueError(f"Need forwarder/orig_channel/date columns. Found {cols}. Pass them explicitly.")
    use=[forwarder_col,orig_chan_col,date_col]+([orig_msg_col] if orig_msg_col else [])
    f=fwd[use].copy()
    f[date_col]=pd.to_datetime(f[date_col],errors="coerce",utc=True).astype("int64")//10**9
    f=f.dropna(subset=[forwarder_col,orig_chan_col,date_col])
    # content key: original post if msg id present, else original channel (weaker fallback)
    key = [orig_chan_col,orig_msg_col] if orig_msg_col else [orig_chan_col]
    co=defaultdict(float); act=defaultdict(int); skipped=0
    for _,grp in f.groupby(key, sort=False):
        g=grp.sort_values(date_col)
        chans=g[forwarder_col].to_numpy(); ts=g[date_col].to_numpy()
        for c in chans: act[c]+=1
        if len(chans)>max_group:              # ultra-viral post: organic, not coordination signal
            skipped+=1; continue
        for i in range(len(chans)):
            j=i+1
            while j<len(chans) and ts[j]-ts[i]<=dt_sec:
                a,b=chans[i],chans[j]
                if a!=b: co[(min(a,b),max(a,b))]+=1.0
                j+=1
    strength=defaultdict(float)
    for (a,b),w in co.items(): strength[a]+=w; strength[b]+=w
    rows=[(c, strength[c], strength[c]/(act[c]+1e-9)) for c in strength]
    res=pd.DataFrame(rows,columns=["cid","coord_strength","coord_score"])
    if len(res): res["coord_score"]=res["coord_score"]/res["coord_score"].max()
    info=dict(n_scored=len(res), posts_skipped_viral=skipped, dt_sec=dt_sec, content_key=key)
    return res.sort_values("coord_score",ascending=False), info

# ----------------------------------------------------------------------
def merge_registry(ch, registry_ids, id_col="id", colname="registry_flag"):
    """Flag channels whose id is in an external state/IO registry you supply (list or set of ids)."""
    out=ch.copy(); out[colname]=out[id_col].isin(set(registry_ids)).astype(int)
    return out, dict(n_flagged=int(out[colname].sum()), registry_size=len(set(registry_ids)))

# ----------------------------------------------------------------------
def build_attribution(channels_csv, out_csv, forwards_csv=None, registry_csv=None,
                      id_col="id", date_col="date", registry_id_col="id",
                      coord_cfg=None, verbose=True):
    """Enrich channels.csv with whatever attribution markers are available; write out_csv."""
    ch=pd.read_csv(channels_csv, low_memory=False)
    ch, binfo = creation_burst(ch, id_col=id_col, date_col=date_col)
    if verbose: print("[burst]", binfo)
    if forwards_csv:
        fwd=pd.read_csv(forwards_csv, low_memory=False)
        cs, cinfo = coordination_score(fwd, **(coord_cfg or {}))
        if verbose: print("[coord]", cinfo)
        ch=ch.merge(cs[["cid","coord_score"]].rename(columns={"cid":id_col}), on=id_col, how="left")
        ch["coord_score"]=ch["coord_score"].fillna(0.0)
    if registry_csv:
        reg=pd.read_csv(registry_csv); ch, rinfo = merge_registry(ch, reg[registry_id_col].tolist(), id_col=id_col)
        if verbose: print("[registry]", rinfo)
    ch.to_csv(out_csv, index=False)
    cols=[c for c in ["burst","coord_score","registry_flag"] if c in ch.columns]
    if verbose: print(f"[done] wrote {out_csv} with attribution columns: {cols}")
    return ch, cols

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser(description="Build independent attribution markers.")
    ap.add_argument("channels"); ap.add_argument("-o","--out",default="channels_enriched.csv")
    ap.add_argument("--forwards"); ap.add_argument("--registry")
    ap.add_argument("--id-col",default="id"); ap.add_argument("--date-col",default="date")
    a=ap.parse_args()
    build_attribution(a.channels, a.out, forwards_csv=a.forwards, registry_csv=a.registry,
                      id_col=a.id_col, date_col=a.date_col)
