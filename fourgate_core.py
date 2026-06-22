"""
fourgate_core.py — domain-agnostic engine for the four-gate criterion.

Takes dataframes + a config dict (no hard-coded columns) and returns a results dict
plus matplotlib figures. Used by app.py (Streamlit) and runnable headless.

Two axes, kept strictly separate:
  STRUCTURE  (gates 1-4)  — the integration->segregation shape; certifies real vs artifact.
  ATTRIBUTION (overlay)   — INDEPENDENT markers you supply; never inferred from topology.
  BLOC (optional)         — groups to measure fragmentation BETWEEN (structure axis), e.g. 'side'.
"""
from __future__ import annotations
import numpy as np, pandas as pd, igraph as ig, leidenalg, ruptures as rpt
from collections import Counter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

DEFAULTS = dict(
    bin_days=7, d_min=5, weighted=False,
    g1_window=3, g2_n_null=500, g2_z_thresh=1.64,
    g4_gammas=list(np.logspace(-2.4,-0.4,26)), g4_nmi_stable=0.90, g4_min_decades=1.0,
    h3_struct_margin=0.15, rep_offset=10, h2_n_perm=5000,
)

# ----------------------------- network construction -----------------------------
def build_networks(edges, cfg, progress=None):
    """edges: DataFrame already renamed to columns ['source','target','date'] (date parseable)."""
    e = edges.copy()
    e["date"] = pd.to_datetime(e["date"], errors="coerce", utc=True).dt.tz_localize(None)
    e = e.dropna(subset=["source","target","date"])
    e = e[e["source"] != e["target"]]
    t0 = pd.Timestamp(cfg["window_start"]); t1 = pd.Timestamp(cfg["window_end"])
    e = e[(e.date>=t0)&(e.date<=t1)]
    deg = pd.concat([e.source,e.target]).value_counts()
    active = set(deg[deg>=cfg["d_min"]].index)
    e = e[e.source.isin(active)&e.target.isin(active)]
    nb = (t1-t0).days//cfg["bin_days"]+1
    bins = t0 + pd.to_timedelta(np.arange(nb+1)*cfg["bin_days"],"D")
    e["bin"] = pd.cut(e.date,bins=bins,labels=bins[:-1],right=False)
    slices=[]
    groups=list(e.groupby("bin",observed=True))
    for i,(b,grp) in enumerate(groups):
        if progress: progress(i/max(len(groups),1), f"building week {i+1}/{len(groups)}")
        w = grp.groupby(["source","target"]).size().reset_index(name="w")
        nodes = pd.unique(w[["source","target"]].values.ravel()); idx={n:i for i,n in enumerate(nodes)}
        g = ig.Graph(n=len(nodes), edges=[(idx[s],idx[t]) for s,t in zip(w.source,w.target)], directed=False)
        g.es["weight"] = list(w.w) if cfg["weighted"] else [1]*len(w)
        g.vs["nid"] = list(nodes); g.simplify(combine_edges="sum")
        slices.append((pd.Timestamp(b),g))
    slices.sort(key=lambda x:x[0])
    return slices, len(active)

def attach_node_attrs(g, nodes_idx, bloc_col, attr_cols):
    """Map bloc + attribution columns onto graph vertices by node id."""
    bloc=[]; attr={c:[] for c in attr_cols}
    for nid in g.vs["nid"]:
        row = nodes_idx.loc[nid] if (nodes_idx is not None and nid in nodes_idx.index) else None
        bloc.append(row[bloc_col] if (row is not None and bloc_col and bloc_col in nodes_idx.columns and not pd.isna(row[bloc_col])) else None)
        for c in attr_cols:
            v = row[c] if (row is not None and c in nodes_idx.columns and not pd.isna(row[c])) else 0.0
            try: attr[c].append(float(v))
            except (ValueError,TypeError): attr[c].append(float(bool(v)))
    if bloc_col: g.vs["bloc"]=bloc
    for c,v in attr.items(): g.vs["attr_"+c]=v

# ----------------------------- metrics -----------------------------
def efficiency(g):
    n=g.vcount()
    if n<2: return 0.0
    D=np.array(g.distances(),float)
    with np.errstate(divide="ignore"): inv=1.0/D
    inv[~np.isfinite(inv)]=0.0; np.fill_diagonal(inv,0.0)
    return inv.sum()/(n*(n-1))

def lambda2(g):
    n=g.vcount()
    if n<3: return 0.0
    A=np.array(g.get_adjacency().data,float); L=np.diag(A.sum(1))-A
    return float(np.sort(np.linalg.eigvalsh(L))[1])

def partition(g, use_w=True):
    w="weight" if (use_w and "weight" in g.es.attributes()) else None
    try: return g.community_multilevel(weights=w).membership
    except Exception: return g.community_multilevel(weights=None).membership

def participation(g,mem):
    mem=np.asarray(mem); out=[]
    for v in range(g.vcount()):
        nb=g.neighbors(v); k=len(nb)
        if k==0: continue
        _,c=np.unique(mem[nb],return_counts=True); out.append(1-np.sum((c/k)**2))
    return float(np.mean(out)) if out else 0.0

def modularity(g,mem=None,use_w=True):
    mem=mem if mem is not None else partition(g,use_w)
    w=g.es["weight"] if (use_w and "weight" in g.es.attributes()) else None
    try: return g.modularity(mem,weights=w),mem
    except Exception: return g.modularity(mem),mem

def cross_bloc_fraction(g):
    if "bloc" not in g.vs.attributes() or g.ecount()==0: return np.nan
    bl=np.array(g.vs["bloc"],dtype=object); diff=tot=0
    for a,b in g.get_edgelist():
        if bl[a] is None or bl[b] is None: continue
        tot+=1; diff+= (bl[a]!=bl[b])
    return diff/tot if tot else np.nan

def metrics(g):
    q,mem=modularity(g)
    return dict(E=efficiency(g),Q=q,P=participation(g,mem),L2=lambda2(g),
                CrossBloc=cross_bloc_fraction(g),n=g.vcount())

# ----------------------------- gates -----------------------------
def gate1(series,cfg):
    cps={}
    for k,s in series.items():
        s=np.asarray(s,float)
        if np.all(np.isnan(s)) or len(s)<6: continue
        s=np.nan_to_num(s,nan=np.nanmean(s)); s=(s-s.mean())/(s.std()+1e-12)
        try:
            cps[k]=rpt.Dynp(model="l2",min_size=2,jump=1).fit(s.reshape(-1,1)).predict(n_bkps=1)[0]
        except Exception:
            continue
    if not cps: return dict(changepoints={},spread=None,pass_=None)   # N/A: too few points
    spread=max(cps.values())-min(cps.values())
    return dict(changepoints=cps,spread=spread,pass_=bool(spread<=cfg["g1_window"]+1))

def gate2_z(g,n_null):
    obs,_=modularity(g,use_w=False); E=g.ecount()
    if E<3: return obs,0.0
    nl=np.empty(n_null)
    for i in range(n_null):
        h=g.copy()
        if "weight" in h.es.attributes(): del h.es["weight"]
        h.rewire(n=10*E); nl[i],_=modularity(h,use_w=False)
    return obs,(obs-nl.mean())/(nl.std()+1e-12)

def gate3_its(series,shock_idx):
    y=np.asarray(series,float)
    if np.all(np.isnan(y)) or shock_idx<=1 or shock_idx>=len(y)-1: return dict(level_change=np.nan,slope_change=np.nan,t_level=np.nan)
    y=np.nan_to_num(y,nan=np.nanmean(y)); t=np.arange(len(y))
    D=(t>=shock_idx).astype(float); tt=(t-shock_idx)*D
    X=np.column_stack([np.ones_like(t),t,D,tt]); beta,_,_,_=np.linalg.lstsq(X,y,rcond=None)
    r=y-X@beta; dof=max(len(y)-4,1); s2=(r@r)/dof
    se=np.sqrt(np.diag(s2*np.linalg.inv(X.T@X)))
    return dict(level_change=float(beta[2]),slope_change=float(beta[3]),t_level=float(beta[2]/se[2]))

def gate4(g,cfg):
    G=cfg["g4_gammas"]
    w="weight" if "weight" in g.es.attributes() else None
    parts=[leidenalg.find_partition(g,leidenalg.CPMVertexPartition,resolution_parameter=float(gm),seed=0,weights=w).membership for gm in G]
    ncom=[len(set(p)) for p in parts]
    nmi=[ig.compare_communities(parts[i],parts[i+1],method="nmi") for i in range(len(parts)-1)]
    best=cur=0
    for x in nmi: cur=cur+1 if x>cfg["g4_nmi_stable"] else 0; best=max(best,cur)
    dec=best*(np.log10(G[1])-np.log10(G[0]))
    mode=Counter([n for n,x in zip(ncom[:-1],nmi) if x>cfg["g4_nmi_stable"] and 1<n<g.vcount()]).most_common(1)
    return dict(plateau_decades=float(dec),modal_comms=int(mode[0][0]) if mode else None,
                nontrivial=bool(mode),gammas=G,ncom=ncom)

# ----------------------------- attribution overlay -----------------------------
def h2_concentration(g,attr_keys,n_perm):
    comm=np.array(partition(g)); res={}
    for k in attr_keys:
        x=np.array(g.vs["attr_"+k],float)
        if x.sum()==0: res[k]=dict(observed=0.0,p=1.0,top_community=None); continue
        obs=max(x[comm==c].mean() for c in set(comm))
        null=np.array([max(np.random.permutation(x)[comm==c].mean() for c in set(comm)) for _ in range(n_perm)])
        res[k]=dict(observed=float(obs),p=float((np.sum(null>=obs)+1)/(n_perm+1)),
                    top_community=int(max(set(comm),key=lambda c:x[comm==c].mean())))
    return res,comm

def community_table(g,comm,attr_keys):
    deg=np.array(g.degree()); rows=[]
    for c in sorted(set(comm)):
        idx=np.where(comm==c)[0]
        if len(idx)<5: continue
        sub=g.subgraph(idx)
        row=dict(community=int(c),size=len(idx),
                 internal_density=2*sub.ecount()/(len(idx)*(len(idx)-1)) if len(idx)>1 else 0,
                 mean_degree=float(deg[idx].mean()),
                 modularity_local=sub.modularity(partition(sub)) if sub.ecount() else 0.0)
        for k in attr_keys: row[f"attr_{k}"]=float(np.array(g.vs["attr_"+k])[idx].mean())
        if "bloc" in g.vs.attributes():
            bl=[g.vs["bloc"][i] for i in idx if g.vs["bloc"][i] is not None]
            row["dominant_bloc"]=Counter(bl).most_common(1)[0][0] if bl else None
        rows.append(row)
    return pd.DataFrame(rows)

def h3_pairs(ftab,attr_keys,margin):
    if len(ftab)<2 or not attr_keys: return []
    feats=["internal_density","mean_degree","modularity_local"]
    rel=lambda r1,r2,cs: float(np.mean([abs(r1[c]-r2[c])/(abs(r1[c])+abs(r2[c])+1e-9) for c in cs]))
    out=[]
    for i in range(len(ftab)):
        for j in range(i+1,len(ftab)):
            r1,r2=ftab.iloc[i],ftab.iloc[j]
            sd=rel(r1,r2,feats); ad=float(np.mean([abs(r1[f"attr_{k}"]-r2[f"attr_{k}"]) for k in attr_keys]))
            if sd<margin and ad>0.10:
                out.append(dict(c1=int(r1.community),c2=int(r2.community),struct_reldist=sd,attr_dist=ad,
                                attr1={k:float(r1[f"attr_{k}"]) for k in attr_keys},
                                attr2={k:float(r2[f"attr_{k}"]) for k in attr_keys}))
    out.sort(key=lambda d:(d["struct_reldist"],-d["attr_dist"])); return out

# ----------------------------- orchestration -----------------------------
def run_analysis(edges, nodes, cfg, progress=None):
    c={**DEFAULTS,**cfg}
    slices,nactive=build_networks(edges,c,progress)
    if len(slices)<6: raise ValueError(f"Only {len(slices)} time slices built; need >=6. Widen the window or shrink bin size.")
    weeks=[w for w,_ in slices]
    shock=pd.Timestamp(c["shock_date"]); shock_idx=int(np.searchsorted(weeks,shock))
    nodes_idx = nodes.set_index(c["node_id_col"]) if (nodes is not None and c.get("node_id_col")) else None
    bloc_col=c.get("bloc_col"); attr_cols=c.get("attribution_cols",[]) or []

    if progress: progress(0.55,"computing structure metrics")
    if bloc_col or attr_cols:
        for _,g in slices: attach_node_attrs(g,nodes_idx,bloc_col,attr_cols)
    M=[metrics(g) for _,g in slices]
    series={k:[m[k] for m in M] for k in ["E","Q","P","L2","CrossBloc"]}
    has_bloc = not all(np.isnan(series["CrossBloc"]))
    probe_keys=["E","Q","P","L2"]+(["CrossBloc"] if has_bloc else [])

    if progress: progress(0.62,"Gate 1")
    g1=gate1({k:series[k] for k in probe_keys},c)
    if progress: progress(0.66,f"Gate 2 ({c['g2_n_null']} nulls x {len(slices)} slices)")
    z=[gate2_z(g,c["g2_n_null"])[1] for _,g in slices]
    post=[zz for zz,w in zip(z,weeks) if w>=shock]
    g2_pass=bool(np.nanmax(post)>c["g2_z_thresh"]) if post else False
    if progress: progress(0.86,"Gate 3 / Gate 4")
    prim = "CrossBloc" if has_bloc else "E"
    g3=gate3_its(series[prim],shock_idx)
    g3_pass = (g3["level_change"]<0 or g3["slope_change"]<0) and abs(g3["t_level"])>1.96
    rep=min(shock_idx+c["rep_offset"],len(slices)-1)
    g4=gate4(slices[rep][1],c); g4_pass=g4["nontrivial"] and g4["plateau_decades"]>=c["g4_min_decades"]

    if progress: progress(0.92,"attribution overlay (H2/H3)")
    grep=slices[rep][1]
    if attr_cols:
        h2,comm=h2_concentration(grep,attr_cols,c["h2_n_perm"]); h2_pass=any(v["p"]<0.05 for v in h2.values())
    else:
        h2,comm,h2_pass={},np.array(partition(grep)),None
    ftab=community_table(grep,comm,attr_cols)
    pairs=h3_pairs(ftab,attr_cols,c["h3_struct_margin"]) if attr_cols else []

    verdict=dict(H1_real_collapse=bool(g1["pass_"] and g2_pass and g3_pass and g4_pass),
                 gate1=g1["pass_"],gate2=g2_pass,gate3=g3_pass,gate4=g4_pass,
                 H2_asymmetry=(None if h2_pass is None else bool(h2_pass)),
                 H3_same_shape_diff_cause=bool(len(pairs)>0))
    if not g2_pass:
        verdict["KILL"]="Post-shock fragmentation within configuration-model null -> sparsification artifact; collapse claim WITHDRAWN (null result)."

    figs=make_figures(weeks,series,z,shock_idx,g4,ftab,attr_cols,has_bloc,prim,c)
    try: figs["heatmaps"]=make_heatmaps(slices,weeks,shock_idx,series,has_bloc,c)
    except Exception: pass
    results=dict(study=c.get("study_name","(unnamed)"),n_active_nodes=int(nactive),n_slices=len(slices),
                 weeks=[str(w.date()) for w in weeks],shock_idx=shock_idx,primary_metric=prim,
                 series=series,gate1=g1,gate2_z=z,gate2_post_max=float(np.nanmax(post)) if post else None,
                 gate3=g3,gate4={k:g4[k] for k in ["plateau_decades","modal_comms","nontrivial"]},
                 H2=h2,H3_pairs=pairs[:10],community_table=ftab.to_dict("records"),verdict=verdict)
    return results,figs

def make_heatmaps(slices,weeks,shock_idx,series,has_bloc,cfg):
    """Outcome heatmaps: bloc x bloc mixing (pre/post), temporal composition, probe x time z."""
    probes=["E","Q","P","L2"]+(["CrossBloc"] if has_bloc else [])
    plabels={"E":"efficiency","Q":"modularity","P":"participation","L2":"\u03bb\u2082","CrossBloc":"cross-bloc"}
    Z=np.array([series[p] for p in probes],float)
    Z=(Z-np.nanmean(Z,1,keepdims=True))/(np.nanstd(Z,1,keepdims=True)+1e-9)
    if not has_bloc:                                   # only the probe heatmap
        f,a=plt.subplots(figsize=(9,3.2)); im=a.imshow(Z,aspect="auto",cmap="RdBu_r",vmin=-2,vmax=2)
        a.axvline(shock_idx,color="k",ls="--",lw=1.5); a.set_yticks(range(len(probes)))
        a.set_yticklabels([plabels[p] for p in probes],fontsize=8); a.set_xlabel("time slice")
        a.set_title("Structure probes z-scored over time (simultaneous flip at shock = Gate 1)",fontsize=10)
        plt.colorbar(im,ax=a,fraction=0.046,label="z"); f.tight_layout(); return f
    blocs=sorted({b for _,g in slices for b in (g.vs["bloc"] if "bloc" in g.vs.attributes() else []) if b is not None})
    bi={b:k for k,b in enumerate(blocs)}; nb=len(blocs)
    def mat(g):
        M=np.zeros((nb,nb))
        for a,b in g.get_edgelist():
            ba,bb=g.vs["bloc"][a],g.vs["bloc"][b]
            if ba is None or bb is None: continue
            M[bi[ba],bi[bb]]+=1; M[bi[bb],bi[ba]]+=1
        return M
    nr=lambda M: M/(M.sum(1,keepdims=True)+1e-9)
    pre=mat(slices[max(shock_idx-6,0)][1]); post=mat(slices[min(shock_idx+cfg["rep_offset"],len(slices)-1)][1])
    pairs=[(i,j) for i in range(nb) for j in range(i,nb)]
    comp=np.zeros((len(pairs),len(slices)))
    for t,(_,g) in enumerate(slices):
        M=mat(g); tot=M.sum() or 1
        for r,(i,j) in enumerate(pairs): comp[r,t]=(M[i,j]/tot) if i!=j else (M[i,j]/2/ (tot/2 or 1))
    comp=comp/(comp.sum(0,keepdims=True)+1e-9)
    lab=[str(b) for b in blocs]
    fig=plt.figure(figsize=(13,9)); gs=fig.add_gridspec(2,2,height_ratios=[1,1.05],hspace=0.45,wspace=0.3)
    for k,(M,ttl) in enumerate([(pre,"BEFORE shock"),(post,"AFTER shock")]):
        ax=fig.add_subplot(gs[0,k]); im=ax.imshow(nr(M),cmap="magma",vmin=0,vmax=1)
        ax.set_title(f"Bloc\u00d7bloc forwarding — {ttl}",fontsize=10)
        ax.set_xticks(range(nb)); ax.set_xticklabels(lab,rotation=30,ha="right",fontsize=7)
        ax.set_yticks(range(nb)); ax.set_yticklabels(lab,fontsize=7)
        if nb<=8:
            for i in range(nb):
                for j in range(nb): ax.text(j,i,f"{nr(M)[i,j]:.2f}",ha="center",va="center",fontsize=7,color="w" if nr(M)[i,j]<0.6 else "k")
        plt.colorbar(im,ax=ax,fraction=0.046)
    axC=fig.add_subplot(gs[1,0]); im=axC.imshow(comp,aspect="auto",cmap="viridis"); axC.axvline(shock_idx,color="r",ls="--",lw=1.5)
    axC.set_title("Forwarding composition over time (cross-bloc rows fade = segregation)",fontsize=10); axC.set_xlabel("time slice")
    axC.set_yticks(range(len(pairs))); axC.set_yticklabels([f"within {lab[i]}" if i==j else f"{lab[i]}\u2194{lab[j]}" for i,j in pairs],fontsize=6)
    plt.colorbar(im,ax=axC,fraction=0.046,label="share")
    axD=fig.add_subplot(gs[1,1]); im=axD.imshow(Z,aspect="auto",cmap="RdBu_r",vmin=-2,vmax=2); axD.axvline(shock_idx,color="k",ls="--",lw=1.5)
    axD.set_title("Structure probes z-scored (flip together = Gate 1)",fontsize=10); axD.set_xlabel("time slice")
    axD.set_yticks(range(len(probes))); axD.set_yticklabels([plabels[p] for p in probes],fontsize=8)
    plt.colorbar(im,ax=axD,fraction=0.046,label="z"); return fig

def make_figures(weeks,series,z,shock_idx,g4,ftab,attr_cols,has_bloc,prim,cfg):
    NAVY,CRIM="#1F3A5F","#C44E52"; xs=np.arange(len(weeks)); figs={}
    labels=[("E","Global efficiency (integration)"),("Q","Modularity (segregation)"),
            ("P","Participation (bridging)"),("L2","Algebraic connectivity \u03bb\u2082")]
    if has_bloc: labels.append(("CrossBloc","Cross-bloc forwarding (integration)"))
    n=len(labels); ncol=2; nrow=(n+1)//2
    f1,ax=plt.subplots(nrow,ncol,figsize=(11,3*nrow)); ax=np.array(ax).ravel()
    for a,(k,lab) in zip(ax,labels):
        a.plot(xs,series[k],color=NAVY,lw=2); a.axvline(shock_idx,color=CRIM,ls="--",lw=1.2)
        a.set_title(lab+("  [PRIMARY]" if k==prim else "")); a.set_xlabel("time slice")
    for a in ax[n:]: a.axis("off")
    f1.suptitle(f"Structure axis — {cfg.get('study_name','')}"); f1.tight_layout(); figs["trajectories"]=f1

    f2,ax=plt.subplots(1,2,figsize=(11,4))
    ax[0].plot(xs,z,color=NAVY,lw=2); ax[0].axhline(cfg["g2_z_thresh"],color="k",ls=":"); ax[0].axvline(shock_idx,color=CRIM,ls="--")
    ax[0].set_title("Gate 2 — null-model divergence z(t)"); ax[0].set_xlabel("time slice"); ax[0].set_ylabel("z vs config null")
    ax[1].plot(g4["gammas"],g4["ncom"],"o-",color=NAVY,ms=3); ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_title("Gate 4 — CPM resolution sweep"); ax[1].set_xlabel("resolution \u03b3"); ax[1].set_ylabel("# communities")
    f2.tight_layout(); figs["gates"]=f2

    if attr_cols and len(ftab):
        k=attr_cols[0]; f3,a=plt.subplots(figsize=(6.5,4.6))
        a.scatter(ftab["modularity_local"],ftab[f"attr_{k}"],s=ftab["size"]/ftab["size"].max()*240+25,color=NAVY,alpha=0.75)
        a.set_xlabel("local modularity (STRUCTURE axis)"); a.set_ylabel(f"{k} density (ATTRIBUTION axis)")
        a.set_title("Same structure, different attribution? (vertical spread at equal x = H3)")
        f3.tight_layout(); figs["asymmetry"]=f3
    return figs
