"""
matrix_adapter.py — four-gate criterion on connectivity matrices (fMRI/DTI connectomes).

Modes (user picks):
  single        : one matrix.  Gates 2 + 4 only (no trajectory -> no Gate 1/3).
  longitudinal  : same subjects over time.  Gates 1,2,4 (+Gate 3 ITS if an event index is given).
  cross_sectional: groups at ordered stages (control->MCI->AD).  Gate 3 is N/A and is REPLACED by a
                   cross-stage group comparison, explicitly NOT interventionist causation.

Matrix handling:
  binary source            -> used as-is (NO thresholding).
  weighted + 'weighted'    -> weighted graph metrics (PRESERVES weak-edge / weight-carried effects).
  weighted + 'binary'      -> density-thresholded to binary, headline test re-run across a density
                              sweep so a result can't hide at one cutoff.
Gate 1 needs >=6 ordered points; with fewer it reports N/A rather than forcing a changepoint.
"""
from __future__ import annotations
import numpy as np, pandas as pd, igraph as ig
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import fourgate_core as core

# ----------------------------- matrix -> graph -----------------------------
def detect_binary(M):
    off=M[~np.eye(M.shape[0],dtype=bool)]; u=np.unique(off)
    return len(u)<=2 and set(np.unique(u)).issubset({0,1})

def binary_graph(M, density=0.15):
    M=np.abs(np.array(M,float)); np.fill_diagonal(M,0.0); n=M.shape[0]
    if detect_binary(M):
        A=(M!=0).astype(int)
    else:
        iu=np.triu_indices(n,1); w=M[iu]
        k=max(int(len(w)*density),1); thr=np.sort(w)[::-1][k-1]; A=(M>=thr).astype(int)
    np.fill_diagonal(A,0)
    g=ig.Graph.Adjacency((A>0).tolist(),mode="undirected"); g.simplify(); g.vs["region"]=list(range(n)); return g

def weighted_graph(M, prune_frac=0.0):
    M=np.abs(np.array(M,float)); np.fill_diagonal(M,0.0); n=M.shape[0]
    iu=np.triu_indices(n,1); ii,jj=iu; w=M[iu]
    if prune_frac>0 and (w>0).sum()>0:
        thr=np.quantile(w[w>0],prune_frac); keep=w>=thr
    else:
        keep=w>0
    g=ig.Graph(n=n); g.add_edges(list(zip(ii[keep],jj[keep]))); g.es["weight"]=list(w[keep])
    g.vs["region"]=list(range(n)); return g

def mean_matrix(mats): return np.mean(np.stack(mats,0),0)

# ----------------------------- weighted metrics -----------------------------
def w_efficiency(g):
    n=g.vcount()
    if n<2 or g.ecount()==0: return 0.0
    inv_w=[1.0/x for x in g.es["weight"]]
    D=np.array(g.distances(weights=inv_w),float)
    with np.errstate(divide="ignore"): inv=1.0/D
    inv[~np.isfinite(inv)]=0.0; np.fill_diagonal(inv,0.0); return inv.sum()/(n*(n-1))
def w_modularity(g):
    mem=g.community_multilevel(weights="weight").membership; return g.modularity(mem,weights="weight"),mem
def w_lambda2(g):
    n=g.vcount()
    if n<3: return 0.0
    A=np.array(g.get_adjacency(attribute="weight").data,float); L=np.diag(A.sum(1))-A
    return float(np.sort(np.linalg.eigvalsh(L))[1])
def w_metrics(g):
    q,mem=w_modularity(g); return dict(E=w_efficiency(g),Q=q,P=core.participation(g,mem),L2=w_lambda2(g),n=g.vcount())
def w_gate2_z(g,n_null):
    obs,_=w_modularity(g); w=np.array(g.es["weight"]); nl=np.empty(n_null)
    for i in range(n_null):
        h=g.copy(); h.es["weight"]=list(np.random.permutation(w)); nl[i],_=w_modularity(h)
    return obs,(obs-nl.mean())/(nl.std()+1e-12)

# ----------------------------- ordered slices -----------------------------
def _build_graph(M, source_binary, weighted_analysis, density, prune):
    if source_binary or not weighted_analysis:
        return binary_graph(M, density), False
    return weighted_graph(M, prune), True

def ordered_slices(matrices, manifest, mode, cfg):
    source_binary = cfg.get("binary")
    if source_binary is None: source_binary=detect_binary(np.abs(next(iter(matrices.values()))))
    weighted = cfg.get("weighted_analysis", True) and not source_binary
    dens=cfg.get("density",0.15); prune=cfg.get("prune_frac",0.0)
    def build(M): return _build_graph(M, source_binary, weighted, dens, prune)
    if mode=="single":
        lab=list(matrices.keys())[0]; g,isw=build(matrices[lab])
        return [(lab,g)],{lab:np.abs(matrices[lab])},source_binary,isw
    key="stage" if mode=="cross_sectional" else "timepoint"
    col = key if key in manifest.columns else ("stage" if "stage" in manifest.columns else manifest.columns[-1])
    order=cfg.get("stage_order") or sorted(manifest[col].dropna().unique(),key=lambda v:str(v))
    slices=[]; means={}; isw=weighted
    for o in order:
        labs=manifest.loc[manifest[col]==o,"label"].tolist(); mats=[np.abs(matrices[l]) for l in labs if l in matrices]
        if not mats: continue
        Mm=mean_matrix(mats); means[o]=Mm; g,isw=build(Mm); slices.append((o,g))
    return slices,means,source_binary,isw

# ----------------------------- orchestration -----------------------------
def cross_stage_test(series):
    y=np.asarray(series,float)
    if len(y)<2 or np.all(np.isnan(y)): return dict(change=np.nan,direction="n/a")
    return dict(change=float(y[-1]-y[0]), direction=("down" if y[-1]<y[0] else "up"))

def run_matrix_analysis(matrices, manifest, cfg, progress=None):
    c={**core.DEFAULTS,**cfg}; mode=c.get("mode","cross_sectional")
    slices,means,source_binary,weighted=ordered_slices(matrices,manifest,mode,c)
    if mode!="single" and len(slices)<2: raise ValueError("Need >=2 ordered points for this mode.")
    order=[o for o,_ in slices]
    met = (lambda g: {**w_metrics(g),"CrossBloc":np.nan}) if weighted else core.metrics
    g2  = (lambda g,nn: w_gate2_z(g,nn)) if weighted else (lambda g,nn: core.gate2_z(g,nn))

    if progress: progress(0.4,"structure metrics")
    M=[met(g) for _,g in slices]; series={k:[m[k] for m in M] for k in ["E","Q","P","L2"]}
    n=slices[0][1].vcount(); applies={}

    if mode=="single":
        g1={"pass_":None}; applies["gate1"]=False
    else:
        if progress: progress(0.5,"Gate 1")
        g1=core.gate1(series,c); applies["gate1"]=(g1["pass_"] is not None)
    if progress: progress(0.6,f"Gate 2 ({c['g2_n_null']} nulls)")
    z=[g2(g,c["g2_n_null"])[1] for _,g in slices]; g2_pass=bool(np.nanmax(z)>c["g2_z_thresh"])

    if mode=="longitudinal" and c.get("event_index") is not None:
        g3=core.gate3_its(series["E"],int(c["event_index"]))
        g3_pass=(g3["level_change"]<0 or g3["slope_change"]<0) and abs(g3["t_level"])>1.96
        g3_kind="interrupted_time_series"; applies["gate3"]=True
    elif mode=="cross_sectional":
        g3=cross_stage_test(series["Q"]); g3_pass=None
        g3_kind="cross_stage_group_comparison (NOT interventionist causation)"; applies["gate3"]="group_comparison"
    else:
        g3={}; g3_pass=None; g3_kind="not_applicable"; applies["gate3"]=False
    if progress: progress(0.82,"Gate 4")
    g4=core.gate4(slices[-1][1],c); g4_pass=g4["nontrivial"] and g4["plateau_decades"]>=c["g4_min_decades"]

    sweep=None
    if (not source_binary) and (not weighted) and mode!="single":
        sweep=[]
        for dd in c.get("density_sweep",[0.1,0.15,0.2]):
            sl,_,_,_=ordered_slices(matrices,manifest,mode,{**c,"density":dd,"weighted_analysis":False})
            zz=[core.gate2_z(g,max(c["g2_n_null"]//2,80))[1] for _,g in sl]
            sweep.append(dict(density=dd,max_z=float(np.nanmax(zz)),gate2_pass=bool(np.nanmax(zz)>c["g2_z_thresh"])))

    verdict=dict(mode=mode, matrices=("binary" if source_binary else ("weighted" if weighted else "thresholded-binary")),
                 gate1=(g1["pass_"] if applies.get("gate1") else None), gate2=g2_pass,
                 gate3=g3_pass, gate3_kind=g3_kind, gate4=g4_pass)
    core_gates=[v for v in [verdict["gate1"],verdict["gate2"],verdict["gate4"]] if v is not None]
    verdict["real_structure"]=bool(all(core_gates)) if core_gates else None
    if not g2_pass:
        verdict["KILL"]="Modularity within null -> structure is a thresholding/edge-count artifact (claim withdrawn)."

    figs=matrix_figures(order,series,z,means,g4,mode,source_binary,weighted,sweep,c)
    out=dict(study=c.get("study_name","(neuro)"),mode=mode,
             matrices=verdict["matrices"],order=[str(o) for o in order],n_regions=int(n),
             series=series,gate2_z=z,gate3_kind=g3_kind,
             gate4={k:g4[k] for k in ["plateau_decades","modal_comms","nontrivial"]},
             threshold_sweep=sweep,verdict=verdict)
    return out,figs

# ----------------------------- figures -----------------------------
def matrix_figures(order,series,z,means,g4,mode,source_binary,weighted,sweep,cfg):
    NAVY="#1F3A5F"; xs=np.arange(len(order)); xt=[str(o) for o in order]; figs={}
    f1,ax=plt.subplots(2,2,figsize=(11,7)); ax=ax.ravel()
    for a,(k,lab) in zip(ax,[("E","Efficiency (integration)"),("Q","Modularity (segregation)"),
                             ("P","Participation (bridging)"),("L2","Algebraic connectivity \u03bb\u2082")]):
        a.plot(xs,series[k],"o-",color=NAVY,lw=2); a.set_title(lab)
        a.set_xticks(xs); a.set_xticklabels(xt,rotation=20,ha="right",fontsize=8)
    f1.suptitle(f"Structure across {'stages' if mode=='cross_sectional' else 'timepoints' if mode=='longitudinal' else 'matrix'} — {cfg.get('study_name','')}")
    f1.tight_layout(); figs["trajectories"]=f1

    f2,ax=plt.subplots(1,2,figsize=(11,4))
    ax[0].plot(xs,z,"o-",color=NAVY,lw=2); ax[0].axhline(cfg["g2_z_thresh"],color="k",ls=":")
    ax[0].set_title("Gate 2 — null-model divergence"); ax[0].set_xticks(xs); ax[0].set_xticklabels(xt,rotation=20,ha="right",fontsize=8); ax[0].set_ylabel("z vs null")
    ax[1].plot(g4["gammas"],g4["ncom"],"o-",color=NAVY,ms=3); ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_title("Gate 4 — CPM resolution sweep"); ax[1].set_xlabel("\u03b3"); ax[1].set_ylabel("# communities")
    f2.tight_layout(); figs["gates"]=f2

    if len(means)>=2:
        keys=list(means.keys()); first,last=means[keys[0]],means[keys[-1]]
        gl=weighted_graph(last) if (weighted and not source_binary) else binary_graph(last,cfg.get("density",0.15))
        mem=np.array(core.partition(gl)); ordr=np.argsort(mem)
        f3,ax=plt.subplots(1,2,figsize=(11,5)); vmax=np.percentile(np.stack([first,last]),99)
        for a,(Mx,ttl) in zip(ax,[(first,f"{keys[0]}"),(last,f"{keys[-1]}")]):
            im=a.imshow(Mx[np.ix_(ordr,ordr)],cmap="magma",vmin=0,vmax=vmax); a.set_title(f"{ttl} (mean connectome)",fontsize=10)
            a.set_xlabel("region (reordered by community)"); plt.colorbar(im,ax=a,fraction=0.046)
        f3.suptitle("Connectome heatmaps — sharpening block structure = integration\u2192segregation"); f3.tight_layout(); figs["connectomes"]=f3

    if sweep:
        f4,a=plt.subplots(figsize=(6.5,4)); a.plot([s["density"] for s in sweep],[s["max_z"] for s in sweep],"o-",color=NAVY,lw=2)
        a.axhline(cfg["g2_z_thresh"],color="k",ls=":"); a.set_title("Threshold-sweep stability (Gate 2)\nshould clear the line at every density")
        a.set_xlabel("edge density kept"); a.set_ylabel("max z vs null"); f4.tight_layout(); figs["threshold_sweep"]=f4
    return figs
