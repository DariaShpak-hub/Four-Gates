"""
Explicit finite spin-clock model for the timeless-reconstruction programme.

Companion to m1.py.  Where m1.py supplies the CONSTRAINT-LEVEL graph rewrite
(the four gates close/open/split/merge) that generates an *unoriented* causal
geometry, this module supplies the CLOCK + RECORD layer that sits on top of it:

    constraint  ->  unoriented geometry  ->  record orientation  ->  clock comparisons
     (m1.py)          (m1.py cones)          (Section 2 here)        (Section 3 here)

Everything is a finite-dimensional linear-algebra fact, checked to machine
precision by exact_validation() -- there is no fitting and no free story.
Concretely the four claims of the reconstruction essay are made checkable:

  Section 1  SEPARATION
      History state  |Psi> = (1/sqrt(N)) sum_n |n>_C |psi_n>_S |r_n>_R .
      Conditioning on a clock reading n and tracing out clock C and record R
      returns |psi_n><psi_n| REGARDLESS of the record content {r_n}.  The
      clock-conditioned family of the system is independent of what the record
      remembers.  (This is Figure 1 of the essay, computed the honest way: the
      full kinematical vector is built and projected, not short-cut.)

  Section 2  RECORD ORIENTATION IS CLOCK-NEUTRAL
      A *cumulative* record (each reading stores a growing set) induces a strict
      total order on the coincidences by content inclusion alone.  That order is
      an arrow, and it is invariant under reparametrising / relabelling the clock
      (two clocks ticking at different, even non-uniform, rates give the SAME
      orientation).  A *uniform* (uninformative) record induces no order at all:
      orientation comes from records, never from a clock.

  Section 3  CLOCK COMPARISON IS A DIRAC OBSERVABLE
      Two clocks A, B locked at an integer rate ratio p:q.  The constraint
      C_hat = q A_hat - p B_hat annihilates the physical state.  The comparison
      Q_hat = A_hat - B_hat (delta-N) commutes with C_hat and preserves the
      physical subspace, so it is a genuine Dirac observable.  Its expectation is
      frame-independent: computed frame-neutrally, from clock-A conditioning, and
      from clock-B conditioning it agrees to machine precision.  The twin effect
      (differential count) and gravitational-redshift-style count ratio fall out
      as invariant numbers, with no fundamental temporal parameter anywhere.

The "event index" in any loop is a simulator bookkeeping label, not time.
"""
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# ------------------------------------------------------------------ spin algebra
sx = np.array([[0, 1], [1, 0]], complex)
sy = np.array([[0, -1j], [1j, 0]], complex)
sz = np.array([[1, 0], [0, -1]], complex)
I2 = np.eye(2, dtype=complex)


def step_unitary(theta):
    """One clock-step rotation of the spin about a tilted axis (state truly moves)."""
    axis = np.array([0.3, 0.0, 0.95])
    axis = axis / np.linalg.norm(axis)
    n_sigma = axis[0] * sx + axis[1] * sy + axis[2] * sz
    return np.cos(theta / 2) * I2 - 1j * np.sin(theta / 2) * n_sigma


def psi0():
    v = np.array([np.cos(0.4), np.sin(0.4) * np.exp(1j * 0.7)], complex)
    return v / np.linalg.norm(v)


def system_family(M, theta):
    """|psi_k> = U^k |psi_0>, k = 0..M-1."""
    U = step_unitary(theta)
    psis = [psi0()]
    for _ in range(1, M):
        psis.append(U @ psis[-1])
    return psis


def dm(v):
    v = v.reshape(-1, 1)
    return v @ v.conj().T


def trace_distance(rho, sigma):
    ev = np.linalg.eigvalsh(rho - sigma)
    return 0.5 * float(np.sum(np.abs(ev)))


def purity(rho):
    return float(np.real(np.trace(rho @ rho)))


# ============================================================================
# Section 1 -- SEPARATION (Figure 1), computed on the full kinematical vector
# ============================================================================
def history_state(psis, record_states):
    """|Psi> = (1/sqrt(N)) sum_n |n>_C (x) |psi_n>_S (x) |r_n>_R  on C (x) S (x) R.

    record_states[n] is the R-vector r_n; it need not be orthonormal and its
    dimension is arbitrary.  Returned as a flat vector of length N*2*dimR.
    """
    N = len(psis)
    dS = 2
    dR = len(record_states[0])
    Psi = np.zeros(N * dS * dR, complex)
    for n in range(N):
        e_c = np.zeros(N, complex)
        e_c[n] = 1.0
        Psi += np.kron(np.kron(e_c, psis[n]), record_states[n])
    return Psi / np.sqrt(N)


def condition_on_clock(Psi, m, N, dS, dR):
    """Project |Psi> on clock reading m, trace out C and R -> normalised rho_S.

    No short-cut: the projector |m><m|_C (x) I (x) I is applied to the actual
    kinematical vector, the density matrix is formed, and C, R are traced out.
    """
    T = Psi.reshape(N, dS, dR)
    v = np.zeros_like(T)
    v[m] = T[m]                      # keep only clock reading m
    v = v.reshape(-1)
    rho = dm(v).reshape(N, dS, dR, N, dS, dR)
    rho_S = np.einsum("csrctr->st", rho)     # trace clock c and record r
    tr = np.real(np.trace(rho_S))
    return rho_S / tr


def _record_sectors(N):
    dR = N
    eye = np.eye(dR, dtype=complex)
    cumulative = [eye[:, k].copy() for k in range(N)]          # orthonormal
    uniform = [eye[:, 0].copy() for _ in range(N)]             # all identical
    a = 0.6                                                    # partial overlap
    partial = []
    for k in range(N):
        v = np.zeros(dR, complex)
        v[0] = np.cos(a)
        v[k] += np.sin(a)
        partial.append(v / np.linalg.norm(v))
    return {"cumulative": cumulative, "uniform": uniform, "partial": partial}


def section1_separation(N=12, verbose=True):
    theta = 2 * np.pi / N                       # one full precession over N readings
    psis = system_family(N, theta)
    dS, dR = 2, N
    sectors = _record_sectors(N)

    seps, states = {}, {}
    for name, recs in sectors.items():
        Psi = history_state(psis, recs)
        cond = [condition_on_clock(Psi, n, N, dS, dR) for n in range(N)]
        states[name] = cond
        seps[name] = max(trace_distance(cond[n], dm(psis[n])) for n in range(N))

    # cumulative vs uniform conditional states must be identical
    cross = max(trace_distance(states["cumulative"][n], states["uniform"][n])
                for n in range(N))
    if verbose:
        print("[1] SEPARATION")
        print("    max || rho_cond(n) - |psi_n><psi_n| ||  (cum/uni/partial): "
              f"{seps['cumulative']:.2e} {seps['uniform']:.2e} {seps['partial']:.2e}")
        print(f"    max || rho_cond^cum(n) - rho_cond^uni(n) || : {cross:.2e}")
        print("    => clock-conditioned family is identical across record sectors.")
    worst = max(list(seps.values()) + [cross])
    assert worst < 1e-12, ("separation broken", seps, cross)
    return seps, cross


# ============================================================================
# Section 2 -- RECORD ORIENTATION IS CLOCK-NEUTRAL
# ============================================================================
def cumulative_records(N):
    """r_n stores the growing prefix set {0,1,...,n} (represented as a frozenset)."""
    return [frozenset(range(n + 1)) for n in range(N)]


def uniform_records(N):
    return [frozenset({0}) for _ in range(N)]


def record_order(records):
    """Strict order from record content: i < j  iff  records[i] (subset) records[j].

    Returns the set of ordered pairs (i, j).  Uses proper (strict) inclusion, so
    equal / incomparable contents yield no relation -- purely content-defined,
    with no reference to any clock reading.
    """
    pairs = set()
    n = len(records)
    for i in range(n):
        for j in range(n):
            if i != j and records[i] < records[j]:     # proper subset
                pairs.add((i, j))
    return pairs


def is_strict_total_order(pairs, elements):
    els = list(elements)
    irreflexive = all((x, x) not in pairs for x in els)
    antisym = all(not ((x, y) in pairs and (y, x) in pairs)
                  for x in els for y in els)
    transitive = all(((x, z) in pairs)
                     for x in els for y in els for z in els
                     if (x, y) in pairs and (y, z) in pairs)
    total = all((x == y) or ((x, y) in pairs) or ((y, x) in pairs)
                for x in els for y in els)
    return irreflexive and antisym and transitive and total


def reorder_by_clock(records, clock_readings):
    """Relabel the coincidences by a clock: return records sorted by clock reading.

    clock_readings is any injective map coincidence-index -> reading (the clock's
    tick count).  A monotone clock and a wildly non-uniform clock will produce the
    same *content* order because the order is read off the records, not the clock.
    """
    order = sorted(range(len(records)), key=lambda i: clock_readings[i])
    return [records[i] for i in order], order


def section2_orientation(N=8, verbose=True):
    cum = cumulative_records(N)
    uni = uniform_records(N)

    order_cum = record_order(cum)
    order_uni = record_order(uni)

    # (a) cumulative record => strict total order => an arrow
    arrow = is_strict_total_order(order_cum, range(N))
    # (b) uniform record => no orientation at all
    unoriented = (len(order_uni) == 0)

    # (c) clock-neutrality: two clocks over the SAME coincidences.
    clockA = {i: i for i in range(N)}                    # uniform-rate clock
    clockB = {i: (i * i + 3 * i) for i in range(N)}      # strictly-increasing, non-uniform
    recA, permA = reorder_by_clock(cum, clockA)
    recB, permB = reorder_by_clock(cum, clockB)
    # rebuild the induced arrow in each clock's own labelling and translate back
    def induced_arrow(rec_sorted, perm):
        pairs = record_order(rec_sorted)
        return {(perm[i], perm[j]) for (i, j) in pairs}   # back to coincidence ids
    arrowA = induced_arrow(recA, permA)
    arrowB = induced_arrow(recB, permB)
    same_arrow = (arrowA == arrowB == order_cum)

    if verbose:
        print("[2] RECORD ORIENTATION")
        print(f"    cumulative record induces a strict TOTAL order (an arrow): {arrow}")
        print(f"    uniform record induces NO orientation (|order| = {len(order_uni)}): "
              f"{unoriented}")
        print("    two clocks (uniform-rate vs non-uniform-rate) give the SAME arrow: "
              f"{same_arrow}")
        print("    => orientation is carried by records and is clock-neutral.")
    assert arrow, "cumulative record did not yield a strict total order"
    assert unoriented, "uniform record spuriously produced an orientation"
    assert same_arrow, "orientation depended on the clock -- not clock-neutral"
    return order_cum


# ============================================================================
# Section 3 -- CLOCK COMPARISON IS A DIRAC OBSERVABLE (two locked clocks)
# ============================================================================
def diag(vals):
    return np.diag(np.array(vals, complex))


def two_clock_state(p, q, M, theta, amps=None):
    """Physical state of two clocks locked at rate ratio p:q, plus the spin.

        |Psi> = sum_k c_k |p k>_A (x) |q k>_B (x) |psi_k>_S ,   k = 0..M-1

    Hilbert dims: A -> p(M-1)+1, B -> q(M-1)+1, S -> 2.
    Returns (Psi, dA, dB, dS, A_hat, B_hat) with A_hat, B_hat the clock-count
    operators on the full kinematical space.
    """
    dA = p * (M - 1) + 1
    dB = q * (M - 1) + 1
    dS = 2
    psis = system_family(M, theta)
    if amps is None:
        amps = np.ones(M) / np.sqrt(M)
    amps = np.asarray(amps, complex)
    amps = amps / np.linalg.norm(amps)

    Psi = np.zeros(dA * dB * dS, complex)
    for k in range(M):
        eA = np.zeros(dA, complex); eA[p * k] = 1.0
        eB = np.zeros(dB, complex); eB[q * k] = 1.0
        Psi += amps[k] * np.kron(np.kron(eA, eB), psis[k])

    A_hat = np.kron(np.kron(diag(range(dA)), np.eye(dB)), np.eye(dS))
    B_hat = np.kron(np.kron(np.eye(dA), diag(range(dB))), np.eye(dS))
    return Psi, dA, dB, dS, A_hat, B_hat


def section3_comparison(p=3, q=2, M=6, verbose=True):
    theta = 2 * np.pi / M
    Psi, dA, dB, dS, A_hat, B_hat = two_clock_state(p, q, M, theta)

    C_hat = q * A_hat - p * B_hat          # the constraint
    Q_hat = A_hat - B_hat                  # the comparison (delta-N)

    # (a) constraint annihilates the physical state
    resid = np.linalg.norm(C_hat @ Psi)
    # (b) comparison commutes with the constraint
    comm = np.linalg.norm(C_hat @ Q_hat - Q_hat @ C_hat)
    # (c) comparison preserves the physical subspace (C_hat annihilates Q_hat|Psi>)
    preserve = np.linalg.norm(C_hat @ (Q_hat @ Psi))

    # (d) twin effect: definite reunion coincidence k = M-1
    amps = np.zeros(M); amps[M - 1] = 1.0
    Psi1, *_ = two_clock_state(p, q, M, theta, amps=amps)
    NA = float(np.real(Psi1.conj() @ (A_hat @ Psi1)))
    NB = float(np.real(Psi1.conj() @ (B_hat @ Psi1)))

    # (e) frame independence of <Q_hat>: neutral vs A-conditioned vs B-conditioned
    neutral = float(np.real(Psi.conj() @ (Q_hat @ Psi)))
    T = Psi.reshape(dA, dB, dS)
    # weight of each global tick k, read from clock A (reading p k) and clock B (q k)
    wA = np.array([np.linalg.norm(T[p * k, :, :]) ** 2 for k in range(M)])
    wB = np.array([np.linalg.norm(T[:, q * k, :]) ** 2 for k in range(M)])
    viaA = float(np.sum(wA * np.array([p * k - q * k for k in range(M)])))
    viaB = float(np.sum(wB * np.array([p * k - q * k for k in range(M)])))

    # (f) redshift-style invariant: received/emitted cycle ratio = p/q
    ratio = NA / NB if NB else float("inf")

    if verbose:
        print("[3] CLOCK COMPARISON (p:q = %d:%d)" % (p, q))
        print(f"    || C_hat |Psi> ||                         : {resid:.2e}  (physical)")
        print(f"    || [C_hat, Q_hat] ||                      : {comm:.2e}  (Dirac: commutes)")
        print(f"    || C_hat Q_hat |Psi> ||                   : {preserve:.2e}  (preserves H_phys)")
        print(f"    twin counts at reunion  N_A, N_B          : {NA:.0f}, {NB:.0f}   "
              f"(delta-N = {NA - NB:.0f})")
        print(f"    <Q_hat>  neutral / via-A / via-B          : "
              f"{neutral:.6f} / {viaA:.6f} / {viaB:.6f}  (frame-independent)")
        print(f"    count ratio N_A/N_B                       : {ratio:.6f}  (= p/q = {p / q:.6f})")
        print("    => the comparison is a frame-independent Dirac observable; no time used.")
    assert resid < 1e-12, "physical state not annihilated by constraint"
    assert comm < 1e-12, "comparison does not commute with constraint"
    assert preserve < 1e-12, "comparison leaves the physical subspace"
    assert abs(NA - p * (M - 1)) < 1e-12 and abs(NB - q * (M - 1)) < 1e-12
    assert abs(neutral - viaA) < 1e-12 and abs(neutral - viaB) < 1e-12, "frame dependence"
    assert abs(ratio - p / q) < 1e-12, "redshift-style ratio not invariant"
    return dict(resid=resid, comm=comm, NA=NA, NB=NB, neutral=neutral, ratio=ratio)


# ============================================================================
def exact_validation(verbose=True):
    s1 = section1_separation(verbose=verbose)
    if verbose:
        print()
    s2 = section2_orientation(verbose=verbose)
    if verbose:
        print()
    s3 = section3_comparison(verbose=verbose)
    return {"separation": s1, "orientation": s2, "comparison": s3}


if __name__ == "__main__":
    print("Spin-clock model -- exact validation:\n")
    exact_validation()
    print("\nPASS")
