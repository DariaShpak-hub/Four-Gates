
"""
Canonical M1 graph-rewrite model reconstructed from the conversation.

State: simple undirected graph G plus nonnegative integer bank B.
Invariant: Q = B + 2*N - E.

Rules / microscopic matches
---------------------------
close:
    one match for each non-edge {u,v} at graph distance exactly 2.
    Add {u,v}.  dN=0,dE=+1,dB=+1.

open:
    if B>=1, one match for each edge {u,v}.
    Delete {u,v}. dN=0,dE=-1,dB=-1.

split:
    if B>=1, for each vertex v with degree k>=4, one microscopic
    match for each UNORDERED, NONEMPTY bipartition of N(v).
    There are 2^(k-1)-1 such partitions.
    Replace v by daughters v and w, connect v-w, and assign every
    former neighbour to exactly one daughter.
    dN=+1,dE=+1,dB=-1.

merge:
    one match for each edge {u,v} whose endpoints have zero common
    neighbours. Contract the edge.  Because external neighbourhoods
    are disjoint, dN=-1,dE=-1,dB=+1.

Dynamics:
    enumerate ALL microscopic matches and choose one uniformly.
    Thus rule probability is proportional to microscopic multiplicity.

The event counter is a simulator index only; it is not physical time.
"""
from dataclasses import dataclass
import itertools, math, random, json
import networkx as nx

@dataclass
class State:
    G: nx.Graph
    B: int
    next_id: int

    @classmethod
    def from_graph(cls, G, B):
        H = nx.convert_node_labels_to_integers(nx.Graph(G))
        return cls(H, int(B), H.number_of_nodes())

    @property
    def N(self): return self.G.number_of_nodes()
    @property
    def E(self): return self.G.number_of_edges()
    @property
    def Q(self): return self.B + 2*self.N - self.E

def _split_partitions(neigh):
    """Canonical unordered nonempty bipartitions; count = 2^(k-1)-1."""
    neigh = tuple(sorted(neigh))
    if len(neigh) < 2:
        return
    anchor = neigh[0]                  # breaks A/B symmetry
    rest = neigh[1:]
    for mask in range(1 << len(rest)):
        A = {anchor}
        for i,x in enumerate(rest):
            if mask & (1 << i):
                A.add(x)
        if len(A) == len(neigh):       # other daughter must be nonempty
            continue
        yield frozenset(A)

def matches(st):
    G,B = st.G,st.B
    out=[]

    # close: unique nonedges with a common neighbour = distance exactly 2
    close=set()
    for x in G:
        nbr=set(G[x])
        for z in nbr:
            for y in G[z]:
                if y != x and y not in nbr:
                    close.add(tuple(sorted((x,y))))
    out += [("close", e) for e in sorted(close)]

    if B >= 1:
        out += [("open", tuple(sorted(e))) for e in sorted(G.edges())]
        for v in sorted(G):
            if G.degree(v) >= 4:
                for A in _split_partitions(G.neighbors(v)):
                    out.append(("split",(v,tuple(sorted(A)))))

    for u,v in sorted(tuple(sorted(e)) for e in G.edges()):
        if not (set(G[u])-{v}) & (set(G[v])-{u}):
            out.append(("merge",(u,v)))
    return out

def counts(st):
    c={"close":0,"open":0,"split":0,"merge":0}
    for r,_ in matches(st): c[r]+=1
    return c

def apply(st, event):
    G=st.G.copy()
    B=st.B
    oldQ=st.Q
    rule,data=event

    if rule=="close":
        u,v=data; G.add_edge(u,v); B+=1
    elif rule=="open":
        u,v=data
        if B<1: raise ValueError("open with empty bank")
        G.remove_edge(u,v); B-=1
    elif rule=="split":
        if B<1: raise ValueError("split with empty bank")
        v,A_tuple=data; A=set(A_tuple)
        old=set(G.neighbors(v))
        if G.degree(v)<4 or not A or A==old:
            raise ValueError("illegal split")
        C=old-A
        w=st.next_id
        # Passive provenance tracer: copied to both daughters; it never
        # changes eligibility or transition weights.
        tags=set(G.nodes[v].get("tags", set()))
        G.add_node(w, tags=set(tags))
        G.nodes[v]["tags"]=set(tags)
        for x in C:
            G.remove_edge(v,x)
            G.add_edge(w,x)
        G.add_edge(v,w)
        B-=1
    elif rule=="merge":
        u,v=data
        if (set(G[u])-{v}) & (set(G[v])-{u}):
            raise ValueError("illegal merge")
        # keep u; transfer v's external neighbours. Passive provenance
        # tags are unioned and do not affect dynamics.
        tags=set(G.nodes[u].get("tags", set())) | set(G.nodes[v].get("tags", set()))
        for x in list(G.neighbors(v)):
            if x != u: G.add_edge(u,x)
        G.remove_node(v)
        G.nodes[u]["tags"]=tags
        B+=1
    else:
        raise ValueError(rule)

    ns=State(G,B,max(st.next_id, (max(G.nodes)+1 if G.nodes else 0)))
    if ns.B < 0: raise AssertionError("negative B")
    if nx.number_of_selfloops(ns.G): raise AssertionError("self loop")
    if ns.Q != oldQ:
        raise AssertionError((rule,oldQ,ns.Q,st.N,st.E,st.B,ns.N,ns.E,ns.B))
    return ns

def step(st, rng):
    ms=matches(st)
    if not ms: return st, None
    ev=rng.choice(ms)
    return apply(st,ev), ev

def run(st, steps, seed=0):
    rng=random.Random(seed)
    hist=[]
    for j in range(steps):
        st,ev=step(st,rng)
        if ev is None: break
        hist.append((j,ev[0],st.N,st.E,st.B,st.Q))
    return st,hist

def motif(name):
    if name=="C3": return nx.cycle_graph(3)
    if name=="C4": return nx.cycle_graph(4)
    if name=="C5": return nx.cycle_graph(5)
    if name=="diamond":
        G=nx.complete_graph(4); G.remove_edge(0,1); return G
    if name=="K4": return nx.complete_graph(4)
    if name=="K5": return nx.complete_graph(5)
    raise KeyError(name)

def exact_validation():
    expected = {
      ("C3",0): {"close":0,"open":0,"split":0,"merge":0},
      ("C3",1): {"close":0,"open":3,"split":0,"merge":0},
      ("K4",0): {"close":0,"open":0,"split":0,"merge":0},
      ("K4",1): {"close":0,"open":6,"split":0,"merge":0},
      ("K5",1): {"close":0,"open":10,"split":35,"merge":0},
      ("diamond",0): {"close":1,"open":0,"split":0,"merge":0},
      ("diamond",1): {"close":1,"open":5,"split":0,"merge":0},
    }
    got={}
    for key,want in expected.items():
        name,B=key
        st=State.from_graph(motif(name),B)
        have=counts(st); got[key]=have
        assert have==want,(key,have,want)

    # Exact K4 damage/repair boundary.
    k4=State.from_graph(nx.complete_graph(4),1)
    damaged=apply(k4,("open",(0,1)))
    assert damaged.B==0
    assert counts(damaged)=={"close":1,"open":0,"split":0,"merge":0}
    repaired=apply(damaged,("close",(0,1)))
    assert nx.is_isomorphic(repaired.G,nx.complete_graph(4))
    assert repaired.B==1 and repaired.Q==k4.Q
    return got

if __name__=="__main__":
    print("M1 exact validation:")
    for k,v in exact_validation().items():
        print(k,v)
    print("PASS")
